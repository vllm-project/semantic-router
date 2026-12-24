"""Run ownership and sequentially durable bounded execution."""

from __future__ import annotations

import concurrent.futures
import json
import os
import socket
import threading
import time
from contextlib import contextmanager, suppress
from http import HTTPStatus
from typing import Any

import requests

from cli.routing_preview import build_preview_request, case_request_fields

from .activity import CallActivity
from .adapters import get_adapter
from .contracts import SESSION_AWARE, digest, plan, planned_cells
from .failures import failure_reason, failure_summary
from .fault_contract import fault_matches_schedule
from .grading import BINARY_RESULT, frozen_result_kind, validate_result
from .native_output import capacity as native_capacity
from .native_output import validate_recipes as validate_native_recipes
from .provenance import capture_runner
from .report import BUCKETS, make_report
from .store import TERMINAL, now
from .transport import (
    CallFailure,
    chat,
    cost_for,
    effective_request,
    make_traceparent,
    request_phase,
)


class ReviewedPlanChangedError(ValueError):
    """A new submission differs from its reviewed hash before any dispatch."""


class EngineClosedError(RuntimeError):
    """Shutdown rejected a new attempt before persistence or dispatch."""


class Context:
    def __init__(self, engine, run_id, manifest, case, target, cancel, deadline):
        self.engine = engine
        self.store = engine.store
        self.run_id = run_id
        self.manifest = manifest
        self.case = case
        self.target = target
        self.limits = manifest["limits"]
        self.config = manifest.get("benchmark_options", {}).get(case["benchmark"], {})
        self._cancel = cancel
        self.deadline = min(deadline, time.monotonic() + self.limits["case_timeout_s"])
        self.calls = []
        self.call_slots = 0
        self.subject_call_slots = 0
        self.quality_failure = None
        self.artifact_dir = (
            self.store.root / "runs" / run_id / case["id"] / target["id"]
        )
        # IDs must not be used as paths without normalization.
        self.artifact_dir = (
            self.store.root / "runs" / run_id / digest([case["id"], target["id"]])[:24]
        )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.session_id: str | None = (
            f"{run_id}-{digest([case['id'], target['id']])[:24]}"
            if target.get("session_mode") == SESSION_AWARE
            else None
        )
        # Conversation-scoped Router protection binds to a second identity
        # header; session-aware evaluation sends both, one pair per task.
        self.conversation_id = self.session_id
        _, self.trace_id, _ = make_traceparent()

    def cancelled(self):
        return self._cancel.is_set() or time.monotonic() > self.deadline

    def call(self, messages, role="subject", target=None, extra_body=None):
        if self.cancelled():
            raise CallFailure("Run cancelled or wall-time budget exhausted")
        if self.quality_failure:
            raise CallFailure(
                "Case ended at the frozen output limit; no further calls are permitted"
            )
        selected = target or self.target
        if isinstance(selected, str):
            selected = next(
                (t for t in self.manifest["targets"] if t["id"] == selected),
                self.manifest.get("auxiliary_targets", {}).get(selected),
            )
            if selected is None:
                raise ValueError("Unknown auxiliary target reference")
        if role not in {"subject", "judge", "simulator"}:
            raise ValueError("Unknown call role")
        session_id: str | None = self.session_id if role == "subject" else None
        conversation_id: str | None = (
            self.conversation_id if role == "subject" else None
        )
        if role == "subject" and not any(
            call["role"] == "subject" for call in self.calls
        ):
            extra_body = {**case_request_fields(self.case), **(extra_body or {})}
        request_body = effective_request(
            selected, messages, self.manifest["sampling"], extra_body
        )
        reservation = 0
        if self.manifest["cost_policy"] == "require_priced":
            prices = list(selected.get("prices", {}).values())
            if not prices:
                raise CallFailure("Call has no frozen prices")
            count = (
                selected.get("max_inference_calls", 1)
                if selected["kind"] == "mom"
                else 1
            )
            input_bound = (
                len(json.dumps(request_body, ensure_ascii=False).encode())
                + 64 * len(messages)
                + 256
            )
            input_bound += (count - 1) * self.limits["max_output_chars"] * 4
            reservation = (
                count
                * (
                    input_bound
                    * max(
                        max(p["input"], p["cached_input"], p["cache_write"])
                        for p in prices
                    )
                    + (
                        native_capacity(selected)
                        if self.manifest["output_policy"] == "native"
                        else request_body["max_tokens"]
                    )
                    * max(p["output"] for p in prices)
                )
                / 1_000_000
            )
        with self.engine.lock:
            if self.call_slots >= self.limits["max_calls_per_case"]:
                raise CallFailure("Per-case call budget exhausted")
            committed = self.engine.spent.get(
                self.run_id, 0
            ) + self.engine.reserved.get(self.run_id, 0)
            if self.manifest["cost_policy"] == "require_priced" and (
                committed + reservation > self.limits["max_cost_usd"]
                or committed >= self.limits["max_cost_usd"]
            ):
                raise CallFailure(
                    "Insufficient cost budget for a bounded call reservation"
                )
            self.engine.reserved[self.run_id] = (
                self.engine.reserved.get(self.run_id, 0) + reservation
            )
            self.call_slots += 1
            call_index = self.subject_call_slots
            if role == "subject":
                self.subject_call_slots += 1
        limits = {
            **self.limits,
            "total_timeout_s": min(
                self.limits["total_timeout_s"],
                max(0.1, self.deadline - time.monotonic()),
            ),
        }
        activity = CallActivity(
            lambda value: self.store.update_call_activity(call_id, value)
        )
        _, call_trace_id, call_span_id = make_traceparent(self.trace_id)
        call_data = {
            "model": selected["model"],
            "trace_id": call_trace_id,
            "span_id": call_span_id,
            "activity": activity.snapshot(),
            "request": {
                "messages": messages,
                "sampling": self.manifest["sampling"],
                "request_params": selected.get("request_params", {}),
                "effective_body": request_body,
                "extra_body": extra_body,
            },
        }
        if session_id is not None:
            call_data["session_id"] = session_id
        if conversation_id is not None:
            call_data["conversation_id"] = conversation_id
        if role == "subject":
            call_data["phase"] = request_phase(messages)
            call_data["phase_source"] = "request"
        call_id = self.store.start_call(
            self.run_id,
            self.case["id"],
            self.target["id"],
            role,
            call_data,
        )
        call_record = {"id": call_id, "role": role}
        self.calls.append(call_record)
        task_schedules = (
            self.manifest.get("fault_schedules")
            or self.manifest.get("fault_schedule")
            or {}
        )
        case_schedule = (
            self.case.get("fault_schedule") or task_schedules.get(self.case["id"]) or []
        )
        scheduled_fault = None
        fault_schedule_id = None
        fault_session_id = None
        if role == "subject" and case_schedule:
            fault_schedule_id = self.case["id"]
            fault_session_id = f"{self.run_id}:{self.target['id']}:{self.case['id']}"
            for item in case_schedule:
                if isinstance(item, dict) and item.get("call_index") == call_index:
                    scheduled_fault = item
                    break
        try:
            result = chat(
                selected,
                messages,
                self.manifest["sampling"],
                limits,
                self.cancelled,
                extra_body,
                self.artifact_dir / (call_id + ".sse"),
                activity=activity,
                session_id=session_id,
                conversation_id=conversation_id,
                trace_id=call_trace_id,
                span_id=call_span_id,
                fault_schedule_id=fault_schedule_id,
                fault_session_id=fault_session_id,
                fault_call_index=call_index if fault_schedule_id is not None else None,
                **(
                    {"output_policy": "native"}
                    if self.manifest["output_policy"] == "native"
                    else {}
                ),
            )
            if result.get("fault_injected") is True and not fault_matches_schedule(
                observed=result.get("injected_fault"), scheduled=scheduled_fault
            ):
                raise CallFailure(
                    "Provider fault receipt differs from the schedule", result
                )
            if (
                self.manifest["cost_policy"] == "require_priced"
                and result.get("cost_usd") is None
            ):
                raise CallFailure(
                    "Priced call returned incomplete usage or unknown model pricing",
                    result,
                )
            if selected.get("max_inference_calls") is not None:
                if result.get("inference_call_count") is None:
                    raise CallFailure(
                        message="Inference call count is unknown; frozen bound cannot be verified",
                        partial=result,
                    )
                if result["inference_call_count"] > selected["max_inference_calls"]:
                    raise CallFailure(
                        message="Inference call count exceeded frozen bound",
                        partial=result,
                    )
            if not result.get("output_complete", True) and role != "subject":
                raise CallFailure(
                    "Auxiliary model output was truncated; grading is incomplete",
                    result,
                )
            if scheduled_fault is not None:
                result["scheduled_fault"] = scheduled_fault
                result["call_index"] = call_index
            self.store.finish_call(call_id, "completed", result)
            call_record.update(result)
            with self.engine.lock:
                self.engine.spent[self.run_id] = self.engine.spent.get(
                    self.run_id, 0
                ) + (result.get("cost_usd") or 0)
                self.engine.reserved[self.run_id] -= reservation
            if not result.get("output_complete", True):
                self.quality_failure = "output_limit"
            return result
        except CallFailure as exc:
            if scheduled_fault is not None:
                exc.partial["scheduled_fault"] = scheduled_fault
                exc.partial["call_index"] = call_index
            exc.partial.setdefault("error", str(exc))
            self.store.finish_call(
                call_id,
                "cancelled" if self.cancelled() else "failed",
                exc.partial,
            )
            call_record.update(exc.partial)
            with self.engine.lock:
                self.engine.spent[self.run_id] = self.engine.spent.get(
                    self.run_id, 0
                ) + (exc.partial.get("cost_usd") or 0)
                # Unknown incurred cost keeps its reservation and stops the run.
                if exc.partial.get("cost_usd") is not None:
                    self.engine.reserved[self.run_id] -= reservation
            raise

    def record_external_call(
        self,
        receipt: dict[str, Any],
        *,
        role: str = "subject",
        status: str = "completed",
    ) -> dict[str, Any]:
        """Record a bounded content-free call receipt observed by an external durable runner."""
        if role not in {"subject", "judge", "simulator"}:
            raise ValueError("Unknown call role")
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError("Unsupported external call status")
        with self.engine.lock:
            if self.call_slots >= self.limits["max_calls_per_case"]:
                raise CallFailure("Per-case call budget exhausted")
            self.call_slots += 1
            call_index = self.subject_call_slots
            if role == "subject":
                self.subject_call_slots += 1
        selected_model = receipt.get("selected_model")
        model = receipt.get("model") or selected_model or self.target["model"]
        usage = receipt.get("usage")
        cost = receipt.get("cost_usd")
        if cost is None and self.target["kind"] == "single" and usage is not None:
            cost = cost_for(
                usage, selected_model or model, self.target.get("prices", {})
            )
        if (
            status == "completed"
            and self.manifest["cost_policy"] == "require_priced"
            and cost is None
        ):
            raise CallFailure(
                "Priced call returned incomplete usage or unknown model pricing"
            )
        _, trace_id, span_id = make_traceparent(
            receipt.get("trace_id") or self.trace_id,
            receipt.get("span_id"),
        )
        session_id = receipt.get("session_id")
        if session_id is None and role == "subject":
            session_id = self.session_id
        conversation_id = receipt.get("conversation_id")
        if conversation_id is None and role == "subject":
            conversation_id = self.conversation_id
        payload: dict[str, Any] = {
            "model": model,
            "selected_model": selected_model,
            "decision": receipt.get("decision"),
            "response_status": receipt.get("response_status"),
            "trace_id": trace_id,
            "span_id": span_id,
            "replay_id": receipt.get("replay_id"),
            "request_id": receipt.get("request_id"),
            "response_path": receipt.get("response_path"),
            "usage": usage,
            "cost_usd": cost,
            "cost_complete": cost is not None,
            "inference_call_count": receipt.get(
                "inference_call_count", 1 if status == "completed" else None
            ),
            "latency_s": float(receipt.get("latency_s") or 0.0),
            "ttft_s": receipt.get("ttft_s"),
            "finish_reason": receipt.get("finish_reason"),
            "phase": receipt.get("phase")
            or ("user_turn" if role == "subject" else None),
            "phase_source": receipt.get("phase_source") or "external",
            "fault_injected": bool(receipt.get("fault_injected")),
            "injected_fault": receipt.get("injected_fault"),
            "call_index": receipt.get("call_index", call_index),
        }
        if session_id is not None:
            payload["session_id"] = session_id
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        if receipt.get("config_hash") is not None:
            payload["config_hash"] = receipt["config_hash"]
        if receipt.get("error") is not None:
            payload["error"] = str(receipt["error"])
        if receipt.get("durable_attempt") is not None:
            payload["durable_attempt"] = int(receipt["durable_attempt"])
        if receipt.get("attempts") is not None:
            payload["attempts"] = list(receipt["attempts"])
        call_id = self.store.start_call(
            self.run_id,
            self.case["id"],
            self.target["id"],
            role,
            {"model": model, "trace_id": trace_id, "span_id": span_id},
        )
        self.store.finish_call(call_id, status, payload)
        record = {"id": call_id, "role": role, "status": status, **payload}
        self.calls.append(record)
        with self.engine.lock:
            self.engine.spent[self.run_id] = self.engine.spent.get(self.run_id, 0) + (
                cost or 0
            )
            if (
                self.manifest["cost_policy"] == "require_priced"
                and self.engine.spent[self.run_id] > self.limits["max_cost_usd"]
            ):
                raise CallFailure("Measured external call spend exceeded max_cost_usd")
        return record


class Engine:
    def __init__(self, store):
        self.store = store
        self.lock = threading.RLock()
        self._admission = threading.Lock()
        self._closed = False
        self.cancels = {}
        self.threads = {}
        self.spent = {}
        self.reserved = {}
        self.user_cancelled = set()
        self.first_failures = {}
        self.store.recover()

    def close(self):
        """Close admission and cancel every admitted worker without joining it."""
        with self._admission:
            self._closed = True
            with self.lock:
                for cancel in self.cancels.values():
                    cancel.set()

    @contextmanager
    def admit_replay(self, owner, request_key):
        """Hold shutdown admission and the store lock while materializing a replay.

        An existing idempotency key can be reconciled after shutdown. New keys
        and requests without a key cannot create a run once admission closes.
        """
        with self._admission, self.store.lock:
            if not (request_key and self.store.request(owner, request_key)):
                self._reject_when_closing()
            yield

    def _reject_when_closing(self):
        """A new run is not admitted once shutdown closed admission."""
        if self._closed:
            raise EngineClosedError("Evaluation service is shutting down")

    def _admit(self, frozen, owner, request_key):
        """Under the admission lock, reconcile an existing run or allow creation."""
        if request_key and (existing := self.store.request(owner, request_key)):
            if existing["manifest"]["plan_sha256"] != frozen["plan_sha256"]:
                raise ValueError("idempotency key is already bound to a different plan")
            return existing
        self._reject_when_closing()
        return None

    def start(
        self,
        manifest,
        owner="local",
        request_key=None,
        recovery=False,
        *,
        actor_role="local",
        manifest_policy=None,
    ):
        if not isinstance(manifest, dict):
            raise ValueError("manifest must be an object")
        if manifest.get("recovery") and not recovery:
            raise ValueError("Recovery lineage requires the explicit recovery endpoint")
        frozen = plan(manifest, policy=manifest_policy)
        with self._admission:
            if existing := self._admit(frozen, owner, request_key):
                return existing
        if (
            "plan_sha256" in manifest
            and manifest["plan_sha256"] != frozen["plan_sha256"]
        ):
            raise ReviewedPlanChangedError(
                "Reviewed plan changed; review a new frozen plan before starting"
            )
        provenance = capture_runner(frozen)
        validate_native_recipes(frozen, provenance)
        # Shutdown cannot miss a persisted run awaiting worker registration.
        # Store.create releases its lock before we take the accounting lock.
        with self._admission:
            if existing := self._admit(frozen, owner, request_key):
                return existing
            run, created = self.store.create(
                frozen,
                owner,
                request_key,
                provenance=provenance,
                actor_role=actor_role,
            )
            if created:
                cancel = threading.Event()
                worker = threading.Thread(
                    target=self._run, args=(run["id"], frozen, cancel), daemon=True
                )
                with self.lock:
                    self.cancels[run["id"]] = cancel
                    self.threads[run["id"]] = worker
                worker.start()
        return self.store.get(run["id"])

    def cancel(self, run_id):
        run = self.store.get(run_id)
        if run["status"] in TERMINAL:
            return run
        with self.lock:
            cancel = self.cancels.get(run_id)
            if cancel:
                self.user_cancelled.add(run_id)
                cancel.set()
        self.store.event(run_id, "cancellation_requested", {})
        return self.store.get(run_id)

    def _case(self, run_id, manifest, case, target, cancel, deadline, enqueued_at):
        if cancel.is_set() or time.monotonic() > deadline:
            return
        queue_wait_s = max(0, time.monotonic() - enqueued_at)
        case_started_at = now()
        self.store.result(
            run_id,
            case["id"],
            target["id"],
            "running",
            {
                "benchmark": case["benchmark"],
                "queue_wait_s": queue_wait_s,
                "started_at": case_started_at,
            },
        )
        ctx = Context(self, run_id, manifest, case, target, cancel, deadline)
        ctx.queue_wait_s, ctx.started_at = queue_wait_s, case_started_at
        started = time.monotonic()
        try:
            if manifest["mode"] == "preview":
                headers = {"Content-Type": "application/json"}
                if target.get("preview_api_key_env") or target.get("api_key_env"):
                    key = os.environ.get(
                        target.get("preview_api_key_env") or target["api_key_env"]
                    )
                    if not key:
                        raise ValueError(
                            "Target credential environment variable is not set"
                        )
                    headers["Authorization"] = "Bearer " + key
                url = target["preview_url"]
                if target.get("config_hash"):
                    headers["X-VSR-Bench-Expected-Config-Hash"] = target["config_hash"]
                payload = build_preview_request(
                    {
                        "messages": case["messages"],
                        **case_request_fields(case),
                        "model": target["model"],
                        **(
                            {
                                "max_tokens": target.get("request_params", {}).get(
                                    "max_tokens", manifest["sampling"]["max_tokens"]
                                )
                            }
                            if manifest["output_policy"] == "bounded"
                            else {}
                        ),
                        "options": {"trace": True},
                        "preview_context": manifest["preview_context"],
                    }
                )
                if ctx.cancelled():
                    raise CallFailure("Run cancelled or wall-time budget exhausted")
                response = requests.post(
                    url,
                    json=payload,
                    headers=headers,
                    stream=True,
                    timeout=min(
                        manifest["limits"]["total_timeout_s"],
                        manifest["limits"]["idle_timeout_s"],
                        max(0.1, ctx.deadline - time.monotonic()),
                    ),
                )
                stop = threading.Event()

                def watch():
                    while not stop.wait(0.1):
                        if ctx.cancelled():
                            with suppress(AttributeError, OSError):
                                response.raw._fp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                            return

                watcher = threading.Thread(target=watch, daemon=True)
                watcher.start()
                try:
                    if response.status_code >= HTTPStatus.BAD_REQUEST:
                        raise ValueError(f"Preview HTTP {response.status_code}")
                    routing = response.json()
                    if ctx.cancelled():
                        raise CallFailure("Run cancelled or wall-time budget exhausted")
                finally:
                    stop.set()
                    response.close()
                    watcher.join()
                if (
                    target.get("config_hash")
                    and routing.get("config_hash") != target["config_hash"]
                ):
                    raise ValueError(
                        "Preview runtime identity acknowledgement missing or mismatched"
                    )
                result = {
                    "answer": None,
                    "correct": None,
                    "score": None,
                    "details": {"routing": routing},
                }
            else:
                result = get_adapter(case["benchmark"]).execute(case, ctx)
                validate_result(
                    kind=frozen_result_kind(
                        manifest=manifest, benchmark=case["benchmark"]
                    ),
                    result=result,
                )
            self._completed_case(ctx, result, started)
        except Exception as exc:
            if (
                ctx.quality_failure
                and frozen_result_kind(manifest=manifest, benchmark=case["benchmark"])
                == BINARY_RESULT
            ):
                self._completed_case(ctx, {}, started)
                return
            # Exception strings from subprocesses/HTTP can contain secrets; only controlled errors escape.
            message = (
                str(exc)
                if isinstance(exc, (CallFailure, ValueError))
                else type(exc).__name__
            )
            self.store.result(
                run_id,
                case["id"],
                target["id"],
                "cancelled" if ctx.cancelled() else "failed",
                {
                    "benchmark": case["benchmark"],
                    "error": message,
                    "queue_wait_s": queue_wait_s,
                    "started_at": case_started_at,
                    "finished_at": now(),
                    "latency_s": time.monotonic() - started,
                    "partial": getattr(exc, "partial", {}),
                    **(
                        {
                            "details": {
                                "quality_failure": ctx.quality_failure,
                                "output_complete": False,
                            }
                        }
                        if ctx.quality_failure
                        else {}
                    ),
                },
            )
            with self.lock:
                if run_id not in self.first_failures:
                    failure = {
                        "case_id": case["id"],
                        "target_id": target["id"],
                        "reason": failure_reason(message),
                        "inferred_from_saved_results": False,
                    }
                    self.first_failures[run_id] = failure
                    self.store.event(run_id, "failure_observed", failure)
            # An injection receipt alone does not explain why the call failed.
            failing_call: dict[str, Any] = (
                exc.partial if isinstance(exc, CallFailure) else {}
            )
            injected_fault = failing_call.get("injected_fault")
            scheduled_fault = failing_call.get("scheduled_fault")
            response_status = failing_call.get("response_status")
            is_expected_fault = (
                failing_call.get("fault_injected") is True
                and fault_matches_schedule(
                    observed=injected_fault, scheduled=scheduled_fault
                )
                and isinstance(response_status, int)
                and (
                    injected_fault.get("status") == response_status
                    or (
                        injected_fault.get("stream_cut_short") is True
                        and HTTPStatus.OK
                        <= response_status
                        < HTTPStatus.MULTIPLE_CHOICES
                    )
                )
            )
            if not is_expected_fault:
                cancel.set()

    def _completed_case(self, ctx, result, started):
        if ctx.quality_failure:
            if (
                frozen_result_kind(
                    manifest=ctx.manifest, benchmark=ctx.case["benchmark"]
                )
                != BINARY_RESULT
            ):
                raise CallFailure(
                    "Subject output limit reached; non-binary grading is incomplete"
                )
            result = {
                "answer": None,
                "correct": False,
                "score": 0.0,
                "details": {
                    "quality_failure": ctx.quality_failure,
                    "output_complete": False,
                },
            }
        subject = [c for c in ctx.calls if c["role"] == "subject"]
        usage = (
            {k: sum(c["usage"][k] for c in subject) for k in BUCKETS}
            if subject and all(c.get("usage") is not None for c in subject)
            else None
        )
        cost = (
            sum(c["cost_usd"] for c in subject)
            if subject and all(c.get("cost_usd") is not None for c in subject)
            else None
        )
        data = {
            **result,
            "benchmark": ctx.case["benchmark"],
            "usage": usage,
            "cost_usd": cost,
            "latency_s": time.monotonic() - started,
            "subject_latency_s": sum(c.get("latency_s", 0) for c in subject),
            "ttft_s": subject[0].get("ttft_s") if subject else None,
            "call_count": len(ctx.calls),
            "queue_wait_s": ctx.queue_wait_s,
            "started_at": ctx.started_at,
            "finished_at": now(),
        }
        self.store.result(
            ctx.run_id, ctx.case["id"], ctx.target["id"], "completed", data
        )

    def _run(self, run_id, manifest, cancel):
        self.store.status(run_id, "running")
        enqueued_at = time.monotonic()
        deadline = enqueued_at + manifest["limits"]["max_run_seconds"]
        cases = {case["id"]: case for case in manifest["cases"]}
        targets = {target["id"]: target for target in manifest["targets"]}
        pending = iter(
            (cases[cell["case_id"]], targets[cell["target_id"]])
            for cell in planned_cells(manifest)
        )
        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=manifest["limits"]["concurrency"]
            ) as pool:
                active = set()

                def fill():
                    while (
                        not cancel.is_set()
                        and time.monotonic() < deadline
                        and len(active) < manifest["limits"]["concurrency"]
                    ):
                        pair = next(pending, None)
                        if pair is None:
                            break
                        active.add(
                            pool.submit(
                                self._case,
                                run_id,
                                manifest,
                                *pair,
                                cancel,
                                deadline,
                                enqueued_at,
                            )
                        )

                fill()
                while active:
                    done, active = concurrent.futures.wait(
                        active,
                        timeout=0.2,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for future in done:
                        future.result()
                    if time.monotonic() >= deadline:
                        cancel.set()
                    fill()
            run = self.store.get(run_id)
            if run_id in self.user_cancelled:
                status = "cancelled"
            elif run["progress"]["failed"]:
                status = "failed"
            elif cancel.is_set():
                status = "cancelled"
            elif run["progress"]["completed"] == run["progress"]["total"]:
                status = "completed"
            else:
                status = "failed"
            failure = self.first_failures.get(run_id)
            self.store.status(
                run_id, status, failure_summary(failure) if failure else None
            )
            report = make_report(self.store, run_id)
            path = self.store.root / "runs" / run_id / "report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.store.status(run_id, "failed", type(exc).__name__)
        finally:
            with self.lock:
                self.cancels.pop(run_id, None)
