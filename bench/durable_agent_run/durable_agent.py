"""Durable Temporal + Deep Agents runner, OTel tracing, Replay, and sr-bench correlation."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from cli.sr_bench import adapters
from cli.sr_bench.contracts import SESSION_AWARE
from cli.sr_bench.engine import Engine
from cli.sr_bench.report import compare, make_report
from cli.sr_bench.store import TERMINAL, Store
from cli.sr_bench.transport import (
    REPLAY_ID_HEADER,
    REQUEST_ID_HEADER,
    RESPONSE_PATH_HEADER,
    TRACEPARENT_HEADER,
    make_traceparent,
)
from langchain_openai import ChatOpenAI
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from temporalio import activity
from temporalio.contrib.opentelemetry import (
    OpenTelemetryPlugin,
    ReplaySafeTracerProvider,
    create_tracer_provider,
)
from temporalio.deepagents import DeepAgentsPlugin
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker

from bench.durable_agent_run.collector import LocalOTLPTraceCollector
from bench.durable_agent_run.mock_upstream import (
    MockAction,
    MockOpenAIUpstream,
    UpstreamRequestRecord,
)
from bench.durable_agent_run.router_harness import StandaloneRouterProcess
from bench.durable_agent_run.workflow_defs import (
    CorrelatedDurableDeepAgentWorkflow,
    DurableAgentInput,
    build_durable_lookup_tool,
)

_HTTP_ERROR_STATUS_MIN = 400
_MODEL_SPEC_ROUTE_MODE_MIN_PARTS = 3


@dataclasses.dataclass
class ObservedHTTPReceipt:
    """Content-free HTTP receipt captured by the worker's httpx transport."""

    session_id: str
    durable_attempt: int
    trace_id: str
    span_id: str
    status_code: int | None
    replay_id: str | None
    request_id: str | None
    response_path: str | None
    selected_model: str | None
    decision: str | None
    latency_s: float
    usage: dict[str, int] | None = None
    error: str | None = None


class WorkerReceiptJournal:
    """Thread-safe journal of content-free HTTP receipts and tool invocations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._receipts: list[ObservedHTTPReceipt] = []
        self._tool_invocations: int = 0

    def record_receipt(self, receipt: ObservedHTTPReceipt) -> None:
        with self._lock:
            self._receipts.append(receipt)

    def record_tool_invocation(self) -> None:
        with self._lock:
            self._tool_invocations += 1

    def tool_invocations(self) -> int:
        with self._lock:
            return self._tool_invocations

    def receipts_for_session(self, session_id: str) -> list[ObservedHTTPReceipt]:
        with self._lock:
            return [r for r in self._receipts if r.session_id == session_id]

    def clear(self) -> None:
        with self._lock:
            self._receipts.clear()
            self._tool_invocations = 0


def configure_replay_safe_otel(
    otlp_endpoint: str,
    *,
    service_name: str = "temporal-deepagents-worker",
) -> ReplaySafeTracerProvider:
    """Install Temporal's ReplaySafeTracerProvider exporting to our local OTLP collector."""
    exporter = OTLPSpanExporter(endpoint=f"http://{otlp_endpoint}", insecure=True)
    provider = create_tracer_provider(
        resource=Resource.create({"service.name": service_name}),
        shutdown_on_exit=False,
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace._TRACER_PROVIDER_SET_ONCE._done = False
    otel_trace.set_tracer_provider(provider)
    return provider


def _extract_usage_from_body(raw: bytes, content_type: str) -> dict[str, int] | None:
    if not raw:
        return None
    try:
        if "text/event-stream" in content_type:
            for line in reversed(raw.decode("utf-8", errors="replace").splitlines()):
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if not payload or payload == "[DONE]":
                    continue
                parsed = json.loads(payload)
                if isinstance(parsed.get("usage"), dict):
                    u = parsed["usage"]
                    return {
                        "input_tokens": int(u.get("prompt_tokens", 0)),
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": int(u.get("completion_tokens", 0)),
                    }
            return None
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if isinstance(parsed.get("usage"), dict):
            u = parsed["usage"]
            return {
                "input_tokens": int(u.get("prompt_tokens", 0)),
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": int(u.get("completion_tokens", 0)),
            }
    except (ValueError, KeyError, TypeError):
        return None
    return None


class _CorrelatingAsyncTransport(httpx.AsyncBaseTransport):
    """Wraps httpx to inject W3C traceparent + session headers and record content-free receipts."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        session_id: str,
        route_mode: str,
        journal: WorkerReceiptJournal,
    ) -> None:
        self._inner = inner
        self._session_id = session_id
        self._route_mode = route_mode
        self._journal = journal

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        durable_attempt = 1
        try:
            durable_attempt = int(activity.info().attempt)
        except RuntimeError:
            durable_attempt = 1

        content_bytes = request.read()
        if content_bytes:
            try:
                doc = json.loads(content_bytes.decode("utf-8"))
                doc["model"] = "vllm-sr/auto"
                if self._route_mode == "single_candidate":
                    metadata = dict(doc.get("metadata") or {})
                    metadata["route_mode"] = "single_candidate"
                    doc["metadata"] = metadata
                if doc.get("stream"):
                    doc["stream_options"] = {"include_usage": True}
                encoded = json.dumps(doc).encode("utf-8")
                headers = dict(request.headers)
                headers["content-length"] = str(len(encoded))
                request = httpx.Request(
                    method=request.method,
                    url=request.url,
                    headers=headers,
                    content=encoded,
                    extensions=request.extensions,
                )
            except ValueError:
                pass

        tracer = otel_trace.get_tracer("durable-agent-worker")
        started = time.perf_counter()
        with tracer.start_as_current_span(
            "gen_ai.chat",
            kind=otel_trace.SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "vllm-sr/auto",
                "session.id": self._session_id,
                "temporal.activity.attempt": durable_attempt,
            },
        ) as span:
            sc = span.get_span_context()
            trace_id_hex = f"{sc.trace_id:032x}" if sc.is_valid else None
            span_id_hex = f"{sc.span_id:016x}" if sc.is_valid else None
            tp, trace_id, span_id = make_traceparent(trace_id_hex, span_id_hex)
            request.headers[TRACEPARENT_HEADER] = tp
            request.headers["x-vsr-session-id"] = self._session_id

            try:
                response = await self._inner.handle_async_request(request)
                body = await response.aread()
            except asyncio.CancelledError:
                span.set_status(otel_trace.StatusCode.ERROR, "cancelled")
                self._journal.record_receipt(
                    ObservedHTTPReceipt(
                        session_id=self._session_id,
                        durable_attempt=durable_attempt,
                        trace_id=trace_id,
                        span_id=span_id,
                        status_code=None,
                        replay_id=None,
                        request_id=None,
                        response_path=None,
                        selected_model=None,
                        decision=None,
                        latency_s=time.perf_counter() - started,
                        usage=None,
                        error="cancelled_mid_flight",
                    )
                )
                raise
            except Exception as exc:
                span.set_status(otel_trace.StatusCode.ERROR, type(exc).__name__)
                self._journal.record_receipt(
                    ObservedHTTPReceipt(
                        session_id=self._session_id,
                        durable_attempt=durable_attempt,
                        trace_id=trace_id,
                        span_id=span_id,
                        status_code=None,
                        replay_id=None,
                        request_id=None,
                        response_path=None,
                        selected_model=None,
                        decision=None,
                        latency_s=time.perf_counter() - started,
                        usage=None,
                        error=type(exc).__name__,
                    )
                )
                raise

            replay_id = response.headers.get(REPLAY_ID_HEADER)
            request_id = response.headers.get(REQUEST_ID_HEADER)
            response_path = response.headers.get(RESPONSE_PATH_HEADER)
            selected_model = response.headers.get("x-vsr-selected-model")
            decision = response.headers.get("x-vsr-selected-decision")
            content_type = response.headers.get("content-type", "")
            usage = _extract_usage_from_body(body, content_type)
            if replay_id:
                span.set_attribute("vsr.replay.id", replay_id)
            if selected_model:
                span.set_attribute("gen_ai.response.model", selected_model)
            span.set_attribute("http.response.status_code", response.status_code)
            if response.status_code >= _HTTP_ERROR_STATUS_MIN:
                span.set_status(
                    otel_trace.StatusCode.ERROR, f"http_{response.status_code}"
                )

            self._journal.record_receipt(
                ObservedHTTPReceipt(
                    session_id=self._session_id,
                    durable_attempt=durable_attempt,
                    trace_id=trace_id,
                    span_id=span_id,
                    status_code=response.status_code,
                    replay_id=replay_id,
                    request_id=request_id,
                    response_path=response_path,
                    selected_model=selected_model,
                    decision=decision,
                    latency_s=time.perf_counter() - started,
                    usage=(
                        usage if response.status_code < _HTTP_ERROR_STATUS_MIN else None
                    ),
                    error=(
                        f"http_{response.status_code}"
                        if response.status_code >= _HTTP_ERROR_STATUS_MIN
                        else None
                    ),
                )
            )
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                content=body,
                request=request,
            )


def make_router_model_provider(
    *,
    router_base_url: str,
    journal: WorkerReceiptJournal,
    streaming: bool = False,
) -> Callable[[str], ChatOpenAI]:
    """Worker-side model provider routing Deep Agents calls through `bin/router`."""

    def _provider(model_spec: str) -> ChatOpenAI:
        parts = model_spec.split("|")
        model_name = parts[0]
        session_id = parts[1] if len(parts) > 1 else "default-session"
        route_mode = (
            parts[2]
            if len(parts) >= _MODEL_SPEC_ROUTE_MODE_MIN_PARTS
            else "gateway_fallback"
        )
        http_client = httpx.AsyncClient(
            transport=_CorrelatingAsyncTransport(
                httpx.AsyncHTTPTransport(),
                session_id=session_id,
                route_mode=route_mode,
                journal=journal,
            ),
            timeout=httpx.Timeout(15.0),
        )
        return ChatOpenAI(
            model=model_name,
            base_url=router_base_url,
            api_key="sk-local-test-do-not-record",
            max_retries=0,
            streaming=streaming,
            http_async_client=http_client,
        )

    return _provider


async def run_durable_workflow_case(
    *,
    env: WorkflowEnvironment,
    router: StandaloneRouterProcess,
    journal: WorkerReceiptJournal,
    req: DurableAgentInput,
    cancel_after_s: float | None = None,
) -> dict[str, Any]:
    """Execute one Temporal + Deep Agents workflow run and return its history + receipts."""
    build_durable_lookup_tool()

    model_provider = make_router_model_provider(
        router_base_url=router.inference_base_url,
        journal=journal,
        streaming=req.stream_model,
    )
    deep_plugin = DeepAgentsPlugin(model_provider=model_provider)
    otel_plugin = OpenTelemetryPlugin(add_temporal_spans=True)

    base_cfg = env.client.config()
    client = env.client.__class__(
        **{
            **base_cfg,
            "plugins": [otel_plugin, deep_plugin],
        }
    )
    task_queue = f"durable-q-{req.session_id}"
    tracer = otel_trace.get_tracer("durable-agent-harness")
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[CorrelatedDurableDeepAgentWorkflow],
    ):
        with tracer.start_as_current_span(
            "durable_agent.session",
            attributes={"session.id": req.session_id},
        ) as root_span:
            trace_id = f"{root_span.get_span_context().trace_id:032x}"
            handle = await client.start_workflow(
                CorrelatedDurableDeepAgentWorkflow.run,
                req,
                id=f"wf-{req.session_id}",
                task_queue=task_queue,
            )
            status = "completed"
            answer = ""
            if cancel_after_s is not None:
                await asyncio.sleep(cancel_after_s)
                await handle.cancel()
                try:
                    answer = await handle.result()
                except Exception:
                    status = "cancelled"
            else:
                answer = await handle.result()

            history = await handle.fetch_history()

    return {
        "session_id": req.session_id,
        "trace_id": trace_id,
        "status": status,
        "answer": answer,
        "history": history,
        "receipts": journal.receipts_for_session(req.session_id),
    }


async def replay_completed_workflow_history(history: Any) -> None:
    """Deterministically replay a completed Temporal workflow history with zero model calls."""

    def _forbidden_model_provider(model_spec: str) -> Any:
        raise AssertionError(
            f"Replayer must never invoke model_provider during history replay ({model_spec})"
        )

    replayer = Replayer(
        workflows=[CorrelatedDurableDeepAgentWorkflow],
        plugins=[
            OpenTelemetryPlugin(add_temporal_spans=True),
            DeepAgentsPlugin(model_provider=_forbidden_model_provider),
        ],
    )
    await replayer.replay_workflow(history)


async def _run_all_durable_cases(
    *,
    router: StandaloneRouterProcess,
    upstream: MockOpenAIUpstream,
    journal: WorkerReceiptJournal,
) -> tuple[dict[str, Any], int]:
    scenario_outcomes: dict[str, Any] = {}
    async with await WorkflowEnvironment.start_time_skipping() as env:
        # 1. Direct call: primary succeeds on attempt 1.
        upstream.set_scenario(
            lambda _rec, _body: MockAction(
                status_code=200,
                content="direct-ok",
                prompt_tokens=20,
                completion_tokens=6,
            )
        )
        scenario_outcomes["direct_call"] = await run_durable_workflow_case(
            env=env,
            router=router,
            journal=journal,
            req=DurableAgentInput(
                prompt="Explain status of service alpha (token=SECRET_PROMPT_ALPHA).",
                session_id="sess-direct",
                route_mode="gateway_fallback",
            ),
        )

        # 2. Gateway fallback: primary returns 503, Router falls back to secondary within 1 Temporal attempt.
        def _gateway_fallback_scenario(
            rec: UpstreamRequestRecord, _body: dict[str, Any]
        ) -> MockAction:
            if rec.model == "primary":
                return MockAction(status_code=503, error_message="primary overloaded")
            return MockAction(
                status_code=200,
                content="fallback-secondary-ok",
                prompt_tokens=28,
                completion_tokens=10,
            )

        upstream.set_scenario(_gateway_fallback_scenario)
        scenario_outcomes["gateway_fallback"] = await run_durable_workflow_case(
            env=env,
            router=router,
            journal=journal,
            req=DurableAgentInput(
                prompt="Summarize cluster failover posture.",
                session_id="sess-gateway-fallback",
                route_mode="gateway_fallback",
            ),
        )

        # 3. Durable Temporal Activity retry + completed-history replay (0 model calls on replay).
        retry_counter = {"calls": 0}

        def _durable_retry_scenario(
            _rec: UpstreamRequestRecord, _body: dict[str, Any]
        ) -> MockAction:
            retry_counter["calls"] += 1
            if retry_counter["calls"] == 1:
                return MockAction(status_code=503, error_message="transient 503")
            return MockAction(
                status_code=200,
                content="recovered-on-activity-retry",
                prompt_tokens=30,
                completion_tokens=12,
            )

        upstream.set_scenario(_durable_retry_scenario)
        scenario_outcomes["durable_retry"] = await run_durable_workflow_case(
            env=env,
            router=router,
            journal=journal,
            req=DurableAgentInput(
                prompt="Check durable retry recovery.",
                session_id="sess-durable-retry",
                route_mode="single_candidate",
            ),
        )
        before_replay_upstream_count = len(upstream.requests())
        await replay_completed_workflow_history(
            scenario_outcomes["durable_retry"]["history"]
        )
        after_replay_upstream_count = len(upstream.requests())
        replayed_model_calls = (
            after_replay_upstream_count - before_replay_upstream_count
        )

        # 4. Mocked tool call (`tool_as_activity`): turn 1 emits tool_call, tool runs, turn 2 answers.
        def _tool_scenario(
            rec: UpstreamRequestRecord, _body: dict[str, Any]
        ) -> MockAction:
            if not rec.has_tool_result:
                return MockAction(
                    status_code=200,
                    tool_call={
                        "id": "call_runbook_1",
                        "name": "lookup_runbook_ticket",
                        "arguments": {
                            "ticket_id": "INC-4242",
                            "secret_token": "DO_NOT_RECORD_TOOL_SECRET_999",
                        },
                    },
                    prompt_tokens=32,
                    completion_tokens=9,
                )
            return MockAction(
                status_code=200,
                content="runbook-healthy",
                prompt_tokens=44,
                completion_tokens=7,
            )

        upstream.set_scenario(_tool_scenario)
        scenario_outcomes["tool_call"] = await run_durable_workflow_case(
            env=env,
            router=router,
            journal=journal,
            req=DurableAgentInput(
                prompt="Inspect ticket INC-4242.",
                session_id="sess-tool-call",
                route_mode="gateway_fallback",
                use_lookup_tool=True,
            ),
        )

        # 5. Mid-flight workflow cancellation: upstream stalls so cancellation interrupts the active call.
        upstream.set_scenario(
            lambda _rec, _body: MockAction(
                status_code=200,
                content="partial",
                delay_s=2.5,
            )
        )
        scenario_outcomes["cancelled_run"] = await run_durable_workflow_case(
            env=env,
            router=router,
            journal=journal,
            req=DurableAgentInput(
                prompt="Long-running request that will be cancelled.",
                session_id="sess-cancelled",
                route_mode="single_candidate",
            ),
            cancel_after_s=0.25,
        )

    return scenario_outcomes, replayed_model_calls


def build_correlated_example_bundle(work_dir: Path) -> dict[str, Any]:
    """Run direct call, gateway fallback, durable retry, replay, tool call & cancellation end-to-end."""
    work_dir.mkdir(parents=True, exist_ok=True)
    collector = LocalOTLPTraceCollector()
    collector.start()
    upstream = MockOpenAIUpstream()
    upstream.start()
    router = StandaloneRouterProcess(
        work_dir=work_dir / "router",
        upstream_endpoint=upstream.endpoint,
        otlp_endpoint=collector.endpoint,
    )
    provider = configure_replay_safe_otel(collector.endpoint)
    journal = WorkerReceiptJournal()

    try:
        router.start()
        scenario_outcomes, replayed_model_calls = asyncio.run(
            _run_all_durable_cases(
                router=router,
                upstream=upstream,
                journal=journal,
            )
        )

        replay_runs: dict[str, Any] = {}
        for key, item in scenario_outcomes.items():
            replay_runs[key] = router.get_replay_run(item["session_id"])

        sr_bench_export = _export_sr_bench_comparison(
            work_dir=work_dir / "sr_bench",
            router_base_url=router.inference_base_url,
            scenario_outcomes=scenario_outcomes,
            replay_runs=replay_runs,
        )

        provider.force_flush(5000)
        router.stop()

        expected_trace_ids = {
            scenario_outcomes["direct_call"]["trace_id"],
            scenario_outcomes["gateway_fallback"]["trace_id"],
            scenario_outcomes["durable_retry"]["trace_id"],
            scenario_outcomes["tool_call"]["trace_id"],
        }
        collector.wait_for_spans(
            lambda spans: expected_trace_ids.issubset(
                {
                    s.trace_id
                    for s in spans
                    if s.service_name == "semantic-router-durable-test"
                }
            ),
            timeout_s=5.0,
        )

        traces_by_scenario: dict[str, list[dict[str, Any]]] = {}
        for key, item in scenario_outcomes.items():
            tid = item["trace_id"]
            traces_by_scenario[key] = [
                s.to_dict() for s in collector.spans(trace_id=tid)
            ]

        tool_activity_spans = [
            s
            for s in traces_by_scenario.get("tool_call", [])
            if s["name"] == "RunActivity:deepagents.invoke_tool"
        ]

        return {
            "replayed_history_model_calls": replayed_model_calls,
            "tool_activity_invocations": len(tool_activity_spans),
            "replay_runs": replay_runs,
            "otel_traces": traces_by_scenario,
            "sr_bench": sr_bench_export,
        }
    finally:
        router.stop()
        provider.shutdown()
        upstream.stop()
        collector.stop()


def _flatten_replay_calls(
    replay_run: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    if not replay_run:
        return {}
    by_id: dict[str, dict[str, Any]] = {}
    for call in replay_run.get("calls") or []:
        rec_id = call.get("record_id")
        if rec_id:
            by_id[str(rec_id)] = call
    return by_id


def _export_sr_bench_comparison(
    *,
    work_dir: Path,
    router_base_url: str,
    scenario_outcomes: dict[str, Any],
    replay_runs: dict[str, Any],
) -> dict[str, Any]:
    prices = {
        "primary": {
            "input": 1.0,
            "cached_input": 1.0,
            "cache_write": 1.0,
            "output": 4.0,
        },
        "secondary": {
            "input": 0.5,
            "cached_input": 0.5,
            "cache_write": 0.5,
            "output": 2.0,
        },
    }

    def _adapter_execute(case: dict[str, Any], context: Any) -> dict[str, Any]:
        scenario_key = case["scenario_key"]
        if scenario_key == "replayed_history":
            return {
                "answer": "recovered-on-activity-retry",
                "correct": True,
                "score": 1.0,
            }

        outcome = scenario_outcomes[scenario_key]
        replay_by_id = _flatten_replay_calls(replay_runs.get(scenario_key))
        for receipt in outcome["receipts"]:
            replay_call = (
                replay_by_id.get(receipt.replay_id) if receipt.replay_id else None
            )
            cost_usd: float | None = None
            if replay_call and replay_call.get("cost") is not None:
                cost_usd = float(replay_call["cost"])
            elif receipt.usage and receipt.selected_model in prices:
                p = prices[receipt.selected_model]
                cost_usd = (
                    receipt.usage["input_tokens"] * p["input"]
                    + receipt.usage["output_tokens"] * p["output"]
                ) / 1_000_000

            call_status = "completed"
            if receipt.status_code is None and receipt.error == "cancelled_mid_flight":
                call_status = "cancelled"
            elif (
                receipt.status_code is None
                or receipt.status_code >= _HTTP_ERROR_STATUS_MIN
            ):
                call_status = "failed"

            attempts = replay_call.get("attempts") if replay_call else None
            inference_calls = (
                len(attempts)
                if attempts
                else (1 if receipt.status_code is not None else None)
            )
            context.record_external_call(
                {
                    "model": "vllm-sr/auto",
                    "selected_model": receipt.selected_model,
                    "decision": receipt.decision,
                    "response_status": receipt.status_code,
                    "session_id": receipt.session_id,
                    "trace_id": receipt.trace_id,
                    "span_id": receipt.span_id,
                    "replay_id": receipt.replay_id,
                    "request_id": receipt.request_id,
                    "response_path": receipt.response_path,
                    "usage": receipt.usage,
                    "cost_usd": cost_usd if call_status == "completed" else None,
                    "latency_s": receipt.latency_s,
                    "finish_reason": "stop" if call_status == "completed" else None,
                    "durable_attempt": receipt.durable_attempt,
                    "attempts": attempts,
                    "inference_call_count": inference_calls,
                    "error": receipt.error,
                },
                status=call_status,
            )

        is_ok = outcome["status"] == "completed"
        return {
            "answer": "redacted",
            "correct": is_ok,
            "score": 1.0 if is_ok else 0.0,
        }

    adapter_id = "temporal-deepagents-durable-correlation"
    adapters.register_adapter(
        adapters.BenchmarkAdapter(
            id=adapter_id,
            title="Temporal Deep Agents Durable Correlation",
            kind="agent",
            source_url="https://github.com/vllm-project/semantic-router/issues/9854",
            version="v1",
            execute=_adapter_execute,
        )
    )

    cases = [
        {
            "id": "case-direct",
            "benchmark": adapter_id,
            "scenario_key": "direct_call",
            "messages": [{"role": "user", "content": "redacted"}],
        },
        {
            "id": "case-gateway-fallback",
            "benchmark": adapter_id,
            "scenario_key": "gateway_fallback",
            "messages": [{"role": "user", "content": "redacted"}],
        },
        {
            "id": "case-durable-retry",
            "benchmark": adapter_id,
            "scenario_key": "durable_retry",
            "messages": [{"role": "user", "content": "redacted"}],
        },
        {
            "id": "case-replayed-history",
            "benchmark": adapter_id,
            "scenario_key": "replayed_history",
            "messages": [{"role": "user", "content": "redacted"}],
        },
        {
            "id": "case-tool-call",
            "benchmark": adapter_id,
            "scenario_key": "tool_call",
            "messages": [{"role": "user", "content": "redacted"}],
        },
        {
            "id": "case-cancelled",
            "benchmark": adapter_id,
            "scenario_key": "cancelled_run",
            "messages": [{"role": "user", "content": "redacted"}],
        },
    ]

    store = Store(work_dir)
    engine = Engine(store)
    base_manifest = {
        "version": "sr-bench-1.0",
        "cost_policy": "capability_only",
        "targets": [
            {
                "id": "primary-single",
                "kind": "single",
                "model": "primary",
                "base_url": router_base_url,
                "session_mode": SESSION_AWARE,
                "prices": prices,
            }
        ],
        "cases": cases,
        "limits": {
            "max_calls_per_case": 8,
            "total_timeout_s": 10,
            "idle_timeout_s": 5,
            "max_run_seconds": 30,
        },
    }
    cand_manifest = copy.deepcopy(base_manifest)
    cand_manifest["targets"] = [
        {
            "id": "semantic-router",
            "kind": "mom",
            "model": "vllm-sr/auto",
            "base_url": router_base_url,
            "session_mode": SESSION_AWARE,
            "config_hash": "durable-agent-router-v0.5",
            "max_inference_calls": 2,
            "prices": prices,
        }
    ]

    base_run_id = engine.start(base_manifest)["id"]
    cand_run_id = engine.start(cand_manifest)["id"]
    for rid in (base_run_id, cand_run_id):
        deadline = time.monotonic() + 10.0
        while store.get(rid)["status"] not in TERMINAL:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"sr-bench run {rid} timed out")
            time.sleep(0.02)

    return {
        "candidate_report": make_report(store, cand_run_id),
        "comparison": compare(store, base_run_id, cand_run_id),
    }
