from __future__ import annotations

import copy
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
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
    parse_traceparent,
)


class _CorrelatedEndpoint(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        traceparent = self.headers.get(TRACEPARENT_HEADER)
        idx = len(self.server.seen) + 1
        self.server.seen.append(
            {
                "model": body["model"],
                "traceparent": traceparent,
                "session_id": self.headers.get("x-vsr-session-id"),
            }
        )
        if body["model"] == "fail-once" and idx == 1:
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header(REPLAY_ID_HEADER, f"replay-err-{idx}")
            self.send_header(REQUEST_ID_HEADER, f"req-err-{idx}")
            self.send_header(RESPONSE_PATH_HEADER, "ERROR_PASSTHROUGH")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"overloaded"}}')
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("x-vsr-selected-model", "served-model")
        self.send_header("x-vsr-selected-decision", "agent_decision")
        self.send_header(REPLAY_ID_HEADER, f"replay-ok-{idx}")
        self.send_header(REQUEST_ID_HEADER, f"req-ok-{idx}")
        self.send_header(RESPONSE_PATH_HEADER, "ROUTED")
        self.end_headers()
        for event in (
            {
                "model": "served-model",
                "choices": [
                    {"index": 0, "delta": {"content": "A"}, "finish_reason": "stop"}
                ],
            },
            {
                "model": "served-model",
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        ):
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def endpoint() -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CorrelatedEndpoint)
    server.seen = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def register_correlation_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    def run_two_calls(case: dict[str, Any], context: Any) -> dict[str, Any]:
        context.call(case["messages"])
        context.call(case["messages"])
        return {"answer": "A", "correct": True, "score": 1}

    def run_external_or_replayed(case: dict[str, Any], context: Any) -> dict[str, Any]:
        if case["id"] == "replayed-history":
            return {"answer": "A", "correct": True, "score": 1}
        context.record_external_call(
            {
                "model": "auto",
                "selected_model": "served-model",
                "decision": "agent_decision",
                "response_status": 200,
                "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
                "span_id": "00f067aa0ba902b7",
                "replay_id": "replay-ext-1",
                "request_id": "req-ext-1",
                "response_path": "FALLBACK",
                "usage": {
                    "input_tokens": 10,
                    "cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 5,
                },
                "cost_usd": 0.000015,
                "finish_reason": "stop",
                "durable_attempt": 2,
                "attempts": [
                    {"ordinal": 1, "model": "primary", "status_code": 503},
                    {"ordinal": 2, "model": "served-model", "status_code": 200},
                ],
            }
        )
        return {"answer": "A", "correct": True, "score": 1}

    adapters.list_adapters()
    monkeypatch.setattr(adapters, "_adapters", dict(adapters._adapters))
    for adapter_id, fn in (
        ("corr-two-calls", run_two_calls),
        ("corr-external", run_external_or_replayed),
    ):
        adapters.register_adapter(
            adapters.BenchmarkAdapter(
                id=adapter_id,
                title=adapter_id,
                kind="agent",
                source_url=f"https://example.test/{adapter_id}",
                version="v1",
                execute=fn,
            )
        )


def _wait_terminal(engine: Engine, run_id: str) -> str:
    deadline = time.monotonic() + 5
    while (status := engine.store.get(run_id)["status"]) not in TERMINAL:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return status


def test_transport_injects_traceparent_and_records_replay_receipts(
    tmp_path: Path, endpoint: ThreadingHTTPServer
) -> None:
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    engine = Engine(Store(tmp_path))
    run_id = engine.start(
        {
            "version": "sr-bench-1.0",
            "cost_policy": "capability_only",
            "targets": [
                {
                    "id": "subject",
                    "kind": "single",
                    "model": "subject",
                    "base_url": url,
                    "session_mode": SESSION_AWARE,
                }
            ],
            "cases": [
                {
                    "id": "task-1",
                    "benchmark": "corr-two-calls",
                    "messages": [{"role": "user", "content": "ping"}],
                }
            ],
            "limits": {
                "total_timeout_s": 2,
                "idle_timeout_s": 1,
                "max_run_seconds": 10,
            },
        }
    )["id"]
    assert _wait_terminal(engine, run_id) == "completed"

    assert len(endpoint.seen) == 2
    parsed = [parse_traceparent(item["traceparent"]) for item in endpoint.seen]
    assert parsed[0] is not None and parsed[1] is not None
    assert parsed[0][0] == parsed[1][0], "calls in the same case share one trace_id"
    assert parsed[0][1] != parsed[1][1], "each call gets a distinct client span_id"

    report = make_report(engine.store, run_id)
    corr = report["summary"]["targets"][0]["correlation"]
    assert corr["observed_subject_calls"] == 2
    assert corr["trace_correlated_calls"] == 2
    assert corr["replay_correlated_calls"] == 2
    assert [c["replay_id"] for c in corr["calls"]] == ["replay-ok-1", "replay-ok-2"]
    assert [c["request_id"] for c in corr["calls"]] == ["req-ok-1", "req-ok-2"]
    assert [c["response_path"] for c in corr["calls"]] == ["ROUTED", "ROUTED"]
    assert corr["unobserved"]["cases_without_subject_calls"] == []


def test_failed_call_preserves_replay_and_trace_receipts_with_unobserved_usage(
    tmp_path: Path, endpoint: ThreadingHTTPServer
) -> None:
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    engine = Engine(Store(tmp_path))
    run_id = engine.start(
        {
            "version": "sr-bench-1.0",
            "cost_policy": "capability_only",
            "targets": [
                {
                    "id": "subject",
                    "kind": "single",
                    "model": "fail-once",
                    "base_url": url,
                }
            ],
            "cases": [
                {
                    "id": "task-err",
                    "benchmark": "corr-two-calls",
                    "messages": [{"role": "user", "content": "ping"}],
                }
            ],
            "limits": {
                "total_timeout_s": 2,
                "idle_timeout_s": 1,
                "max_run_seconds": 10,
            },
        }
    )["id"]
    assert _wait_terminal(engine, run_id) == "failed"

    corr = make_report(engine.store, run_id)["summary"]["targets"][0]["correlation"]
    assert corr["observed_subject_calls"] == 1
    call = corr["calls"][0]
    assert call["status"] == "failed"
    assert call["replay_id"] == "replay-err-1"
    assert call["request_id"] == "req-err-1"
    assert call["response_path"] == "ERROR_PASSTHROUGH"
    assert "usage" in call["unobserved_fields"]


def test_compare_surfaces_external_durable_receipts_and_zero_call_replay(
    tmp_path: Path, endpoint: ThreadingHTTPServer
) -> None:
    url = f"http://127.0.0.1:{endpoint.server_port}/v1"
    engine = Engine(Store(tmp_path))
    prices = {
        "served-model": {"input": 1, "cached_input": 1, "cache_write": 1, "output": 1}
    }
    baseline_doc = {
        "version": "sr-bench-1.0",
        "cost_policy": "capability_only",
        "targets": [
            {
                "id": "single",
                "kind": "single",
                "model": "served-model",
                "base_url": url,
                "prices": prices,
            }
        ],
        "cases": [
            {
                "id": "active-run",
                "benchmark": "corr-external",
                "messages": [{"role": "user", "content": "ping"}],
            },
            {
                "id": "replayed-history",
                "benchmark": "corr-external",
                "messages": [{"role": "user", "content": "ping"}],
            },
        ],
        "limits": {"total_timeout_s": 2, "idle_timeout_s": 1, "max_run_seconds": 10},
    }
    candidate_doc = copy.deepcopy(baseline_doc)
    candidate_doc["targets"] = [
        {
            "id": "router",
            "kind": "mom",
            "model": "auto",
            "base_url": url,
            "config_hash": "frozen-router-cfg",
            "max_inference_calls": 1,
            "prices": prices,
        }
    ]
    base_id = engine.start(baseline_doc)["id"]
    cand_id = engine.start(candidate_doc)["id"]
    assert _wait_terminal(engine, base_id) == "completed"
    assert _wait_terminal(engine, cand_id) == "completed"

    comp = compare(engine.store, base_id, cand_id)
    cand_corr = comp["comparisons"][0]["candidate_correlation"]
    assert cand_corr["observed_subject_calls"] == 1
    assert cand_corr["unobserved"]["cases_without_subject_calls"] == [
        "replayed-history"
    ]
    assert cand_corr["calls"][0]["replay_id"] == "replay-ext-1"
    assert cand_corr["calls"][0]["durable_attempt"] == 2
    assert len(cand_corr["calls"][0]["attempts"]) == 2
