"""Integration assertions for durable work ownership and real HTTP transport."""

from __future__ import annotations

import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import requests
from cli.sr_bench import adapters
from cli.sr_bench.contracts import SESSION_AWARE, STATELESS, catalog, digest, plan
from cli.sr_bench.engine import Engine
from cli.sr_bench.failures import failure_reason
from cli.sr_bench.grading import basic_grade
from cli.sr_bench.legacy_mmlu import normalize_records
from cli.sr_bench.offline import export_training, regrade, replay
from cli.sr_bench.report import compare, make_report
from cli.sr_bench.service import PREFIX, Server
from cli.sr_bench.store import TERMINAL, Store
from cli.sr_bench.transport import (
    RECEIPTS_WITHHELD,
    CallFailure,
    chat,
    final_content,
    mom_usage,
    normalize_usage,
    request_phase,
    session_phase,
    usage_presence,
)


class Target(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        headers = {key.lower(): value for key, value in self.headers.items()}
        self.server.request_headers.append(headers)
        self.server.observations.append((body, headers))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        phase = self.server.session_phase
        if phase is None and self.headers.get("X-VSR-Session-Id"):
            latest = body.get("messages", [])[-1:]
            phase = (
                "tool_loop"
                if latest and latest[0].get("role") in {"tool", "function"}
                else "user_turn"
            )
        trace = []
        if phase:
            trace.append(f'session_phase="{phase}"')
        if self.server.ack:
            trace.append(f'config_hash="{self.server.ack}"')
        if self.server.inference_call_count is not None:
            trace.append(f"inference_calls={self.server.inference_call_count}")
            self.send_header("X-VSR-Selected-Model", "model")
        if trace:
            self.send_header("X-VSR-Trace", ", ".join(trace))
        self.end_headers()
        usage_events = self.server.usage_events
        if usage_events is None:
            usage_events = [
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {
                        "cached_tokens": 2,
                        self.server.cache_write_field: 1,
                    },
                }
            ]
        events = [
            {
                "model": "model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": "The answer might be B."},
                    }
                ],
            },
            {
                "model": "model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": self.server.answer},
                        "finish_reason": "length" if self.server.truncated else "stop",
                    }
                ],
            },
            *[
                {"model": "model", "choices": [], "usage": usage}
                for usage in usage_events
            ],
        ]
        try:
            for event in events:
                if self.server.delay:
                    time.sleep(self.server.delay)
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def target():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Target)
    server.requests = []
    server.request_headers = []
    server.observations = []
    server.answer = "A"
    server.truncated = False
    server.delay = 0
    server.ack = None
    server.inference_call_count = None
    server.session_phase = None
    server.usage_events = None
    server.cache_write_field = "cache_creation_tokens"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def manifest(target, **updates):
    payload = {
        "version": "sr-bench-1.0",
        "name": "integration",
        "targets": [
            {
                "id": "single",
                "kind": "single",
                "model": "model",
                "base_url": f"http://127.0.0.1:{target.server_port}/v1",
                "prices": {
                    "model": {
                        "input": 1,
                        "cached_input": 0.1,
                        "cache_write": 2,
                        "output": 3,
                    }
                },
            }
        ],
        "cases": [
            {
                "id": "q1",
                "benchmark": "mmlu-pro",
                "messages": [{"role": "user", "content": "Return A"}],
                "answer": "A",
            }
        ],
        "limits": {"total_timeout_s": 2, "idle_timeout_s": 1, "max_run_seconds": 10},
    }
    payload.update(updates)
    return payload


def wait_run(store, run_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = store.get(run_id)
        if run["status"] in TERMINAL:
            return run
        time.sleep(0.01)
    raise AssertionError("run did not terminate")


@pytest.mark.parametrize(
    "cache_write_field", ["cache_creation_tokens", "cache_write_tokens"]
)
def test_live_http_usage_final_channel_and_idempotency(
    tmp_path, target, cache_write_field
):
    target.session_phase = "tool_loop"
    target.cache_write_field = cache_write_field
    store = Store(tmp_path)
    engine = Engine(store)
    run = engine.start(manifest(target), request_key="once")
    assert wait_run(store, run["id"])["status"] == "completed"
    again = engine.start(manifest(target), request_key="once")
    assert again["id"] == run["id"] and len(target.requests) == 1
    result = store.results(run["id"])[0]
    assert result["answer"] == "A" and result["correct"] is True
    report = make_report(store, run["id"])
    score = report["summary"]["targets"][0]
    assert score["tokens"] == {
        "input_tokens": 7,
        "cached_input_tokens": 2,
        "cache_write_tokens": 1,
        "output_tokens": 3,
    }
    assert score["continuity"]["model_switches_by_phase"] == {}
    assert score["cache_read_call_count"] == 1
    assert score["cache_read_tokens"] == 2
    assert score["cache_read_prompt_tokens"] == 10
    assert score["cache_read_ratio"] == 0.2
    assert store.calls(run["id"], summary=True)[0]["phase"] == "tool_loop"
    assert store.calls(run["id"], summary=True)[0]["phase_source"] == "router"
    assert score["cost_usd"] == pytest.approx(18.2 / 1_000_000)
    assert score["accuracy"] == 1 and score["total"] == 1
    assert list((tmp_path / "runs" / run["id"]).glob("*/*.sse"))
    assert store.calls(run["id"])[0]["reasoning"] == "The answer might be B."


def test_streaming_cache_presence_accumulates_across_usage_events(tmp_path, target):
    target.usage_events = [
        {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "prompt_tokens_details": {
                "cached_tokens": 2,
                "cache_creation_tokens": 1,
            },
        },
        {"prompt_tokens": 10, "completion_tokens": 3},
    ]
    store = Store(tmp_path)
    run = Engine(store).start(manifest(target))

    assert wait_run(store, run["id"])["status"] == "completed"
    call = store.calls(run["id"])[0]
    assert call["cache_read_reported"] is True
    assert call["cache_write_reported"] is True
    assert call["cache_read_usage"] == {
        "input_tokens": 7,
        "cached_input_tokens": 2,
        "cache_write_tokens": 1,
        "output_tokens": 3,
    }
    assert call["usage"] == {
        "input_tokens": 10,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 3,
    }
    assert call["cost_usd"] == pytest.approx(19 / 1_000_000)
    report = make_report(store, run["id"])["summary"]["targets"][0]
    assert report["cache_read_call_count"] == 1
    assert report["cache_read_tokens"] == 2
    assert report["cache_read_prompt_tokens"] == 10
    assert report["cache_read_ratio"] == 0.2
    assert report["cost_usd"] == pytest.approx(19 / 1_000_000)


def test_derived_tool_loop_phase_is_saved_in_call_summary(tmp_path, target):
    store = Store(tmp_path)
    document = manifest(target)
    document["cases"][0]["messages"] = [
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "done"},
    ]
    run = Engine(store).start(document)

    assert wait_run(store, run["id"])["status"] == "completed"
    call = store.calls(run["id"], summary=True)[0]
    assert call["phase"] == "tool_loop"
    assert call["phase_source"] == "request"


def test_session_aware_target_sends_case_stable_session_ids(
    tmp_path, target, monkeypatch
):
    target.ack = "fixed"
    target.inference_call_count = 1
    document = manifest(target)
    document["cost_policy"] = "capability_only"
    document["targets"][0].update(
        kind="mom",
        config_hash="fixed",
        max_inference_calls=1,
        session_mode=SESSION_AWARE,
    )
    document["cases"].append({**document["cases"][0], "id": "q2"})

    class AgentAdapter:
        def execute(self, case, context):
            context.call([{"role": "user", "content": case["id"]}])
            context.call(
                [
                    {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
                    {"role": "tool", "tool_call_id": "call-1", "content": "done"},
                ]
            )
            return {"answer": "A", "correct": True, "score": 1}

    monkeypatch.setattr("cli.sr_bench.engine.get_adapter", lambda _: AgentAdapter())
    store = Store(tmp_path)
    run = Engine(store).start(document)

    assert wait_run(store, run["id"])["status"] == "completed"
    session_ids = [
        headers.get("x-vsr-session-id") for headers in target.request_headers
    ]
    assert len(session_ids) == 4
    assert all(session_ids)
    assert all(
        headers.get("x-vsr-debug") == "true" for headers in target.request_headers
    )
    assert session_ids[0] == session_ids[1]
    assert session_ids[2] == session_ids[3]
    assert session_ids[0] != session_ids[2]
    calls = store.calls(run["id"], summary=True)
    assert all(call.get("session_id") for call in calls)
    assert [call["phase_source"] for call in calls] == ["router"] * 4
    assert [call["phase"] for call in calls] == [
        "user_turn",
        "tool_loop",
        "user_turn",
        "tool_loop",
    ]
    assert run["manifest"]["targets"][0]["session_mode"] == "session_aware"
    assert {call["session_id"] for call in calls} == set(session_ids)
    assert (
        make_report(store, run["id"])["summary"]["targets"][0]["continuity"][
            "session_mode"
        ]
        == SESSION_AWARE
    )


def test_run_compares_session_modes_without_leaking_to_auxiliary_calls(
    tmp_path, target, monkeypatch
):
    target.ack = "fixed"
    target.inference_call_count = 1
    document = manifest(target)
    document["cost_policy"] = "capability_only"
    document["targets"] = [
        {
            **document["targets"][0],
            "id": "aware",
            "kind": "mom",
            "model": "aware-model",
            "config_hash": "fixed",
            "max_inference_calls": 1,
            "session_mode": SESSION_AWARE,
        },
        {
            **document["targets"][0],
            "id": "plain",
            "kind": "mom",
            "model": "plain-model",
            "config_hash": "fixed",
            "max_inference_calls": 1,
        },
    ]
    url = f"http://127.0.0.1:{target.server_port}/v1"
    document["auxiliary_targets"] = {
        role: {"id": role, "kind": "single", "model": role, "base_url": url}
        for role in ("judge", "simulator")
    }
    document["cases"].append({**document["cases"][0], "id": "q2"})

    class AgentAdapter:
        def execute(self, case, context):
            context.call([{"role": "user", "content": case["id"]}])
            context.call([{"role": "user", "content": case["id"]}])
            context.call(
                [{"role": "user", "content": case["id"]}], role="judge", target="judge"
            )
            context.call(
                [{"role": "user", "content": case["id"]}],
                role="simulator",
                target="simulator",
            )
            return {"answer": "A", "correct": True, "score": 1}

    monkeypatch.setattr("cli.sr_bench.engine.get_adapter", lambda _: AgentAdapter())
    store = Store(tmp_path)
    run = Engine(store).start(document)
    assert wait_run(store, run["id"])["status"] == "completed"

    sent = target.observations
    aware = [
        (body, headers) for body, headers in sent if body["model"] == "aware-model"
    ]
    plain = [
        (body, headers) for body, headers in sent if body["model"] == "plain-model"
    ]
    auxiliary = [
        headers for body, headers in sent if body["model"] in {"judge", "simulator"}
    ]
    assert len(aware) == len(plain) == 4
    assert len(auxiliary) == 8
    assert all("x-vsr-session-id" not in headers for _, headers in plain)
    assert all("x-vsr-session-id" not in headers for headers in auxiliary)
    aware_ids_by_case = {}
    for body, headers in aware:
        case_id = body["messages"][0]["content"]
        aware_ids_by_case.setdefault(case_id, set()).add(headers["x-vsr-session-id"])
    assert set(aware_ids_by_case) == {"q1", "q2"}
    assert all(len(session_ids) == 1 for session_ids in aware_ids_by_case.values())
    assert len({next(iter(ids)) for ids in aware_ids_by_case.values()}) == 2

    calls = store.calls(run["id"], summary=True)
    assert all(
        "session_id" not in call
        for call in calls
        if call["role"] != "subject" or call["target_id"] == "plain"
    )
    report = make_report(store, run["id"])
    modes = {
        item["id"]: item["continuity"]["session_mode"]
        for item in report["summary"]["targets"]
    }
    assert modes == {"aware": SESSION_AWARE, "plain": STATELESS}
    benchmark_modes = {
        item["target_id"]: item["continuity"]["session_mode"]
        for item in report["benchmarks"]
    }
    assert benchmark_modes == modes


@pytest.mark.parametrize("session_mode", [7, None, [], {}, "per_request"])
def test_target_rejects_unsupported_session_mode(target, session_mode):
    document = manifest(target)
    document["targets"][0]["session_mode"] = session_mode

    with pytest.raises(ValueError, match="session_mode must be"):
        plan(document)


def test_session_mode_defaults_to_stateless_requests(tmp_path, target, monkeypatch):
    target.ack = "fixed"
    target.inference_call_count = 1
    document = manifest(target)
    document["cost_policy"] = "capability_only"
    document["targets"][0].update(
        kind="mom", config_hash="fixed", max_inference_calls=1
    )

    class AgentAdapter:
        def execute(self, case, context):
            context.call([{"role": "user", "content": case["id"]}])
            return {"answer": "A", "correct": True, "score": 1}

    monkeypatch.setattr("cli.sr_bench.engine.get_adapter", lambda _: AgentAdapter())
    store = Store(tmp_path)
    run = Engine(store).start(document)

    assert wait_run(store, run["id"])["status"] == "completed"
    assert "x-vsr-session-id" not in target.request_headers[0]
    assert target.request_headers[0]["x-vsr-debug"] == "true"
    call = store.calls(run["id"], summary=True)[0]
    assert call["phase_source"] == "request"
    assert (
        make_report(store, run["id"])["summary"]["targets"][0]["continuity"][
            "session_mode"
        ]
        == STATELESS
    )


@pytest.mark.parametrize("field", ["sampling", "benchmark_options", "plan_sha256"])
def test_reviewed_plan_drift_rejects_before_capture_or_dispatch(
    tmp_path, target, monkeypatch, field
):
    store = Store(tmp_path)
    engine = Engine(store)
    frozen = plan(manifest(target))
    changed = copy.deepcopy(frozen)
    if field == "sampling":
        changed[field]["temperature"] = 0.7
    elif field == "benchmark_options":
        changed[field] = {"mmlu-pro": {"protocol_note": "changed after review"}}
    else:
        changed[field] = "0" * 64
    changes = store.db.total_changes
    with monkeypatch.context() as patch:
        patch.setattr(
            "cli.sr_bench.engine.capture_runner",
            lambda *_: pytest.fail("Rejected plan must not capture live configuration"),
        )
        with pytest.raises(ValueError, match="Reviewed plan changed"):
            engine.start(changed, request_key="reviewed")
    assert store.db.total_changes == changes
    assert store.list() == [] and target.requests == []
    run = engine.start(frozen, request_key="reviewed")
    assert wait_run(store, run["id"])["status"] == "completed"
    assert len(target.requests) == 1


def test_truncated_final_counts_incorrect_and_continues(tmp_path, target):
    target.truncated = True
    m = manifest(target)
    m["cases"] *= 1
    m["cases"].append({**m["cases"][0], "id": "q2"})
    store = Store(tmp_path)
    run = Engine(store).start(m)
    assert wait_run(store, run["id"])["status"] == "completed"
    assert len(target.requests) == 2
    result = store.results(run["id"])[0]
    assert result["status"] == "completed" and result["correct"] is False
    assert result["details"]["quality_failure"] == "output_limit"
    assert store.calls(run["id"])[0]["final"] == "A"
    assert make_report(store, run["id"])["summary"]["targets"][0]["accuracy"] == 0


def test_http_reviewed_plan_rejects_new_operator_options_without_dispatch(
    tmp_path, target, monkeypatch
):
    registered = manifest(target)["targets"]
    registered[0]["session_mode"] = SESSION_AWARE
    (tmp_path / "targets.json").write_text(json.dumps(registered))
    service = Server(("127.0.0.1", 0), Store(tmp_path), "fixture-token")
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{service.server_port}" + PREFIX
    headers = {
        "Authorization": "Bearer fixture-token",
        "X-SR-Bench-Actor-ID": "alice",
        "X-SR-Bench-Actor-Role": "write",
    }
    try:
        review = requests.post(
            url + "/plans",
            headers=headers,
            json={"manifest": manifest(target)},
            timeout=2,
        )
        assert review.status_code == 200
        frozen = review.json()["manifest"]
        assert frozen["targets"][0]["session_mode"] == SESSION_AWARE
        (tmp_path / "benchmark-options.json").write_text(
            json.dumps({"mmlu-pro": {"protocol_note": "changed after review"}})
        )
        monkeypatch.setattr(
            "cli.sr_bench.engine.capture_runner",
            lambda *_: pytest.fail("Rejected plan must not capture live configuration"),
        )
        changes = service.store.db.total_changes
        response = requests.post(
            url + "/runs",
            headers=headers,
            json={"manifest": frozen, "idempotency_key": "reviewed"},
            timeout=2,
        )
        assert response.status_code == 400
        assert response.json()["code"] == "reviewed_plan_changed"
        assert response.json()["dispatch_started"] is False
        assert response.json()["model_requests"] == 0
        assert service.store.db.total_changes == changes
        assert service.store.list() == [] and target.requests == []
    finally:
        service.shutdown()
        service.server_close()
        thread.join(timeout=1)


def test_wall_deadline_stops_even_with_stream_progress(target):
    target.delay = 0.2
    m = plan(manifest(target))
    limits = {**m["limits"], "total_timeout_s": 0.25, "idle_timeout_s": 1}
    started = time.monotonic()
    with pytest.raises(CallFailure, match="deadline"):
        chat(
            m["targets"][0],
            m["cases"][0]["messages"],
            m["sampling"],
            limits,
            lambda: False,
        )
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("channel", ["content", "reasoning_content"])
def test_continuous_repetition_stops_and_retains_partial_without_retry(
    tmp_path, channel
):
    stop = threading.Event()
    requests_seen = []
    piece = "abc123!?"

    class RepeatingTarget(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests_seen.append(
                json.loads(self.rfile.read(int(self.headers["content-length"])))
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            event = {
                "model": "model",
                "choices": [{"index": 0, "delta": {channel: piece}}],
            }
            wire = ("data: " + json.dumps(event) + "\n\n").encode()
            try:
                # The stream keeps progressing and never emits a finish or usage.
                while not stop.wait(0.02):
                    self.wfile.write(wire)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), RepeatingTarget)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        m = manifest(server)
        m["limits"].update(
            total_timeout_s=3,
            idle_timeout_s=1,
            repetition_window=len(piece),
            repetition_limit=3,
        )
        store = Store(tmp_path)
        engine = Engine(store)
        run = engine.start(m, request_key="continuous-repetition-once")
        terminal = wait_run(store, run["id"])
        assert terminal["status"] == "failed"
        calls = store.calls(run["id"])
        assert len(calls) == len(requests_seen) == 1
        call = calls[0]
        assert call["status"] == "failed"
        assert call["error"] == "Repeated output guard triggered"
        assert call["latency_s"] < m["limits"]["total_timeout_s"]
        assert call["final"] == (piece * 3 if channel == "content" else "")
        assert call["reasoning"] == (
            piece * 3 if channel == "reasoning_content" else ""
        )
        assert call["usage"] is None and call["cost_usd"] is None
        streams = list((tmp_path / "runs" / run["id"]).glob("*/*.sse"))
        assert len(streams) == 1
        retained = streams[0].read_text()
        assert retained.count('"delta"') == 3 and piece in retained
        assert "[DONE]" not in retained
        assert (
            make_report(store, run["id"])["summary"]["targets"][0]["cost_usd"] is None
        )
        again = engine.start(m, request_key="continuous-repetition-once")
        assert again["id"] == run["id"] and len(requests_seen) == 1
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def test_mom_runtime_identity_is_mandatory(tmp_path, target):
    m = manifest(target)
    m["targets"][0].update(kind="mom", config_hash="fixed")
    m["cost_policy"] = "capability_only"
    store = Store(tmp_path)
    run = Engine(store).start(m)
    assert wait_run(store, run["id"])["status"] == "failed"
    # No x-vsr-trace at all: the Router withheld its receipts from a caller
    # its debug-header policy does not allow.
    error = store.results(run["id"])[0]["error"]
    assert error == RECEIPTS_WITHHELD
    assert "global.router.headers.debug" in failure_reason(error)
    target.ack = "other"
    run = Engine(store).start(m)
    assert wait_run(store, run["id"])["status"] == "failed"
    error = store.results(run["id"])[0]["error"]
    assert "identity" in error
    assert failure_reason(error) == "Frozen runtime identity verification failed"
    target.ack = "fixed"
    run = Engine(store).start(m)
    assert wait_run(store, run["id"])["status"] == "completed"
    assert make_report(store, run["id"])["summary"]["targets"][0]["cost_usd"] is None


def test_recovery_never_reissues_sent_call(tmp_path, target):
    store = Store(tmp_path)
    frozen = plan(manifest(target))
    run, _ = store.create(frozen)
    store.status(run["id"], "running")
    store.result(run["id"], "q1", "single", "running", {})
    store.start_call(run["id"], "q1", "single", "subject", {})
    Engine(store)
    assert store.get(run["id"])["status"] == "interrupted"
    assert store.calls(run["id"])[0]["status"] == "sent_unknown"
    assert not target.requests


def test_comparison_requires_identical_frozen_cases(tmp_path, target):
    store = Store(tmp_path)
    engine = Engine(store)
    base = engine.start(manifest(target))
    wait_run(store, base["id"])
    target.answer = "B"
    candidate = engine.start(manifest(target))
    wait_run(store, candidate["id"])
    difference = compare(store, base["id"], candidate["id"])["comparisons"][0]
    assert difference["quality_delta"] == -1 and difference["paired_cases"] == 1
    m = manifest(target)
    m["cases"][0]["answer"] = "B"
    other = engine.start(m)
    wait_run(store, other["id"])
    with pytest.raises(ValueError, match="case_sha256"):
        compare(store, base["id"], other["id"])


def test_shared_api_enforces_actor_scope(tmp_path, target):
    (tmp_path / "targets.json").write_text(json.dumps(manifest(target)["targets"]))
    service = Server(("127.0.0.1", 0), Store(tmp_path), "test-service-token")
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{service.server_port}" + PREFIX
    headers = {
        "Authorization": "Bearer test-service-token",
        "X-SR-Bench-Actor-ID": "alice",
        "X-SR-Bench-Actor-Role": "write",
    }
    try:
        run = requests.post(
            url + "/runs",
            headers=headers,
            json={"manifest": manifest(target), "idempotency_key": "submit"},
            timeout=2,
        ).json()
        assert "id" in run
        wait_run(service.store, run["id"])
        bob = {**headers, "X-SR-Bench-Actor-ID": "bob"}
        assert (
            requests.get(url + "/runs/" + run["id"], headers=bob, timeout=2).status_code
            == 404
        )
        assert requests.get(url + "/runs", headers=bob, timeout=2).json() == {
            "runs": []
        }
        admin = {**bob, "X-SR-Bench-Actor-Role": "admin"}
        assert (
            len(requests.get(url + "/runs", headers=admin, timeout=2).json()["runs"])
            == 1
        )
        assert requests.get(url + "/runs", timeout=2).status_code == 403
        registered = manifest(target)["targets"]
        registered[0]["request_params"] = {
            "reasoning_effort": "xhigh",
            "max_tokens": 64,
        }
        registered[0]["capture_recipe"] = False
        (tmp_path / "targets.json").write_text(json.dumps(registered))
        frozen = requests.post(
            url + "/plans",
            headers=headers,
            json={"manifest": manifest(target)},
            timeout=2,
        )
        assert frozen.status_code == 200
        assert frozen.json()["manifest"]["targets"][0]["capture_recipe"] is False
        assert (
            frozen.json()["manifest"]["targets"][0]["request_params"]
            == registered[0]["request_params"]
        )
        override = manifest(target)
        override["targets"][0]["request_params"] = {"reasoning_effort": "low"}
        assert (
            requests.post(
                url + "/plans", headers=headers, json={"manifest": override}, timeout=2
            ).status_code
            == 403
        )
        override = manifest(target)
        override["targets"][0]["capture_recipe"] = True
        assert (
            requests.post(
                url + "/plans", headers=headers, json={"manifest": override}, timeout=2
            ).status_code
            == 403
        )
        registered[0]["request_params"] = {"max_tokens": 1000000}
        (tmp_path / "targets.json").write_text(json.dumps(registered))
        assert (
            requests.post(
                url + "/plans",
                headers=headers,
                json={"manifest": manifest(target)},
                timeout=2,
            ).status_code
            == 400
        )
        call_id = service.store.calls(run["id"])[0]["id"]
        page = requests.get(
            url + "/runs/" + run["id"] + "/calls?limit=1", headers=headers, timeout=2
        ).json()
        assert page["total"] == 1 and "request" not in page["calls"][0]
        assert (
            requests.get(
                url + "/runs/" + run["id"] + "/calls/" + call_id,
                headers=headers,
                timeout=2,
            ).json()["final"]
            == "A"
        )
        assert (
            requests.get(
                url + "/runs/" + run["id"] + "/calls/" + call_id, headers=bob, timeout=2
            ).status_code
            == 404
        )
    finally:
        service.shutdown()
        service.server_close()


def test_final_only_and_bucket_validation():
    assert final_content("<think>A") == ""
    assert final_content("<think>B</think>A") == "A"
    case = {"benchmark": "mmlu-pro", "answer": "A"}
    assert basic_grade(case, "A is probably the answer")["correct"] is False
    with pytest.raises(CallFailure):
        normalize_usage(
            {"prompt_tokens": 2, "completion_tokens": 1, "cache_read_input_tokens": 3}
        )


def test_cache_usage_presence_distinguishes_missing_and_explicit_zero():
    missing = {
        "prompt_tokens": 4,
        "completion_tokens": 1,
    }
    reported = {
        "prompt_tokens": 4,
        "completion_tokens": 1,
        "prompt_tokens_details": {
            "cached_tokens": 0,
            "cache_creation_tokens": 0,
        },
    }
    assert usage_presence(missing) == (False, False)
    assert usage_presence(reported) == (True, True)
    assert normalize_usage(missing) == {
        "input_tokens": 4,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 1,
    }
    aliased = {
        "prompt_tokens": 4,
        "completion_tokens": 1,
        "input_tokens_details": {"cached_tokens": 0, "created_cache_tokens": 0},
    }
    assert usage_presence(aliased) == (True, True)
    assert normalize_usage(aliased) == normalize_usage(reported)
    provider_alias = {
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "prompt_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 3},
    }
    assert usage_presence(provider_alias) == (True, True)
    assert normalize_usage(provider_alias) == {
        "input_tokens": 5,
        "cached_input_tokens": 2,
        "cache_write_tokens": 3,
        "output_tokens": 1,
    }
    conflicting_writes = {
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "prompt_tokens_details": {
            "cache_creation_tokens": 1,
            "created_cache_tokens": 2,
        },
        "cache_creation_input_tokens": 3,
    }
    assert usage_presence(conflicting_writes) == (False, True)
    with pytest.raises(CallFailure, match="Conflicting cache-write token usage"):
        normalize_usage(conflicting_writes)


def test_session_phase_prefers_router_header_and_derives_router_phase_names():
    turn = [{"role": "user", "content": "hello"}]
    tool_result = [
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "done"},
    ]
    adjacent_user_after_tool = [
        *tool_result,
        {"role": "user", "content": "continue"},
    ]
    non_adjacent_user_after_tool = [
        *tool_result,
        {"role": "assistant", "content": "Here is the result."},
        {"role": "user", "content": "continue"},
    ]
    structured_tool_result = [
        {
            "role": "assistant",
            "content": [{"type": "tool_result", "tool_call_id": "call-1"}],
        }
    ]
    user_after_structured_tool_result = [
        *structured_tool_result,
        {"role": "user", "content": "continue"},
    ]
    assert request_phase(turn) == "user_turn"
    assert request_phase(tool_result) == "tool_loop"
    assert request_phase(adjacent_user_after_tool) == "tool_loop"
    assert request_phase(non_adjacent_user_after_tool) == "user_turn"
    assert request_phase(structured_tool_result) == "tool_loop"
    assert request_phase(user_after_structured_tool_result) == "tool_loop"
    assert session_phase(turn, {"x-vsr-trace": "session_phase=provider_state"}) == (
        "provider_state",
        "router",
    )
    assert session_phase(turn, {"x-vsr-trace": "session_phase=tool_loop"}) == (
        "tool_loop",
        "router",
    )
    assert session_phase(turn, {"x-vsr-trace": 'session_phase=" future_phase "'}) == (
        "unknown",
        "router",
    )
    assert session_phase(turn, {"x-vsr-trace": 'session_phase="  "'}) == (
        "user_turn",
        "request",
    )
    assert session_phase(turn) == ("user_turn", "request")


def test_cancellation_retains_evidence_and_does_not_dispatch_rest(tmp_path, target):
    target.delay = 0.2
    store = Store(tmp_path)
    engine = Engine(store)
    m = manifest(target)
    m["cases"].append({**m["cases"][0], "id": "q2"})
    run = engine.start(m)
    deadline = time.monotonic() + 2
    while not target.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    engine.cancel(run["id"])
    assert wait_run(store, run["id"])["status"] == "cancelled"
    assert len(target.requests) == 1
    assert len(store.calls(run["id"])) == 1


def test_cost_reservation_rejects_before_generation(tmp_path, target):
    store = Store(tmp_path)
    engine = Engine(store)
    m = manifest(target)
    m["limits"]["max_cost_usd"] = 0.000001
    run = engine.start(m)
    assert wait_run(store, run["id"])["status"] == "failed"
    assert not target.requests
    assert "reservation" in store.results(run["id"])[0]["error"]


def test_multimodel_four_bucket_cost_receipt():

    prices = {
        "a": {"input": 1, "cached_input": 0.1, "cache_write": 2, "output": 3},
        "b": {"input": 2, "cached_input": 0.2, "cache_write": 4, "output": 6},
    }
    receipt = {
        "version": 1,
        "complete": True,
        "calls": [
            {
                "model": m,
                "role": "subject",
                "stage": "selection",
                "status": "completed",
                "usage": {
                    "prompt_tokens": 10,
                    "cached_input_tokens": 2,
                    "cache_write_tokens": 1,
                    "completion_tokens": 3,
                },
            }
            for m in ("a", "b")
        ],
    }
    result = mom_usage({"x-vsr-trace": usage_trace(receipt)}, None, prices)
    assert result["cost_usd"] == pytest.approx(54.6 / 1_000_000)
    assert result["usage"]["input_tokens"] == 14
    assert result["inference_call_count"] == 2
    assert result["cache_read_reported"] is None
    assert result["cache_write_reported"] is None
    assert all(call["cache_read_reported"] is None for call in result["model_usage"])
    assert all(call["cache_write_reported"] is None for call in result["model_usage"])
    receipt["complete"] = False
    assert (
        mom_usage({"x-vsr-trace": usage_trace(receipt)}, None, prices)["cost_usd"]
        is None
    )


def test_arc_multiple_test_grids_are_atomic():

    case = {
        "benchmark": "arc-agi-2",
        "answer": [[[1, 2]], [[3]]],
        "metadata": {"output_format": "grids"},
    }
    assert basic_grade(case, "[[[1,2]],[[3]]]")["correct"] is True
    assert basic_grade(case, "[[1,2]]")["correct"] is False


def test_offline_replay_regrade_and_export_never_infer(tmp_path, target):

    store = Store(tmp_path)
    engine = Engine(store)
    m = manifest(target)
    m["cases"][0]["metadata"] = {"split": "dev"}
    baseline = engine.start(m)
    wait_run(store, baseline["id"])
    pm = plan(manifest(target))
    pm.update(
        {
            "mode": "preview",
            "cases": m["cases"],
            "case_sha256": digest(m["cases"]),
            "targets": [
                {
                    "id": "balance",
                    "kind": "mom",
                    "model": "balance",
                    "base_url": m["targets"][0]["base_url"],
                }
            ],
        }
    )
    pm["plan_sha256"] = digest({k: v for k, v in pm.items() if k != "plan_sha256"})
    preview, _ = store.create(pm)
    store.result(
        preview["id"],
        "q1",
        "balance",
        "completed",
        {
            "benchmark": "mmlu-pro",
            "details": {
                "routing": {
                    "selection_status": "selected",
                    "selection_method": "static",
                    "selected_model": "model",
                    "decision_result": {"plugins": [], "decision_name": "direct"},
                }
            },
        },
    )
    store.status(preview["id"], "completed")
    cached = replay(store, baseline["id"], preview["id"])
    report = make_report(store, cached["id"])
    assert report["summary"]["total_spend_usd"] == 0
    assert report["summary"]["targets"][0]["accuracy"] is None
    assert report["summary"]["targets"][0]["estimated_accuracy"] == 1
    assert report["summary"]["targets"][0]["selected_models"] == {"model": 1}
    assert report["summary"]["targets"][0]["decisions"] == {"direct": 1}
    preview_metric = make_report(store, preview["id"])["summary"]["targets"][0]
    assert preview_metric["selected_models"] == {"model": 1}
    assert preview_metric["decisions"] == {"direct": 1}
    assert preview_metric["fault_summary"]["unfaulted_tasks"]["accuracy"] is None
    assert report["summary"]["targets"][0]["sr_bench_score"] is None
    assert regrade(store, baseline["id"])["changed_count"] == 0
    exported = export_training(store, baseline["id"])
    assert (
        exported["split"] == "dev"
        and exported["cases"][0]["targets"][0]["final"] == "A"
    )
    assert len(target.requests) == 1
    with pytest.raises(ValueError, match="live"):
        regrade(store, cached["id"])


def test_training_export_refuses_unknown_split(tmp_path, target):

    store = Store(tmp_path)
    run = Engine(store).start(manifest(target))
    wait_run(store, run["id"])
    with pytest.raises(ValueError, match="holdout and unknown"):
        export_training(store, run["id"])


def test_require_priced_rejects_unpriced_target_in_plain_words(target):
    document = manifest(target)
    document["targets"][0].pop("prices")
    with pytest.raises(ValueError) as raised:
        plan(document)
    message = str(raised.value)
    assert message.startswith("Target single has no prices")
    assert "Run quality only" in message
    assert "add prices to the target" in message
    document["cost_policy"] = "capability_only"
    assert plan(document)["cost_policy"] == "capability_only"


def test_capability_only_ignores_usd_cap_but_retains_measured_cost(tmp_path, target):
    store = Store(tmp_path)
    document = manifest(target)
    document["cost_policy"] = "capability_only"
    document["limits"]["max_cost_usd"] = 0.000000001
    document["cases"].append({**document["cases"][0], "id": "q2"})
    run = Engine(store).start(document)
    wait_run(store, run["id"])
    assert store.get(run["id"])["status"] == "completed"
    assert len(target.requests) == 2
    assert (
        make_report(store, run["id"])["summary"]["total_spend_usd"]
        > document["limits"]["max_cost_usd"]
    )
    document["cost_policy"] = "require_priced"
    priced = Engine(store).start(document)
    wait_run(store, priced["id"])
    assert store.get(priced["id"])["status"] == "failed"
    assert store.calls(priced["id"]) == []
    assert len(target.requests) == 2


def test_native_target_params_are_frozen_sent_and_journaled(tmp_path, target):
    m = manifest(target)
    params = {
        "n": 1,
        "reasoning_effort": "xhigh",
        "chat_template_kwargs": {"enable_thinking": True},
        "temperature": 0.7,
        "max_tokens": 64,
    }
    m["targets"][0]["request_params"] = params
    m["sampling"] = {"temperature": 0, "max_tokens": 128}
    store = Store(tmp_path)
    run = Engine(store).start(m)
    assert wait_run(store, run["id"])["status"] == "completed"
    body = target.requests[0]
    assert all(body[key] == value for key, value in params.items())
    assert body["model"] == "model" and body["stream"] is True
    call = store.calls(run["id"])[0]
    assert call["request"]["effective_body"] == body
    assert call["request"]["request_params"] == params
    assert (
        make_report(store, run["id"])["provenance"]["target_profiles"][0][
            "request_params"
        ]
        == params
    )
    before = len(target.requests)
    for invalid in (
        {"model": "other"},
        {"max_tokens": 1000000},
        {"n": 3},
        {"temperature": float("nan")},
        {"chat_template_kwargs": "bad"},
    ):
        m["targets"][0]["request_params"] = invalid
        with pytest.raises(ValueError):
            Engine(Store(tmp_path / str(before))).start(m)
    assert len(target.requests) == before


def test_registered_adapter_preflights_all_cases_and_executes_shared_client(
    tmp_path, target, monkeypatch
):

    adapters.list_adapters()
    monkeypatch.setattr(adapters, "_adapters", dict(adapters._adapters))
    seen = []

    def preflight(case, manifest, cache):
        cache.setdefault("seen", []).append(case["id"])
        seen.append(list(cache["seen"]))

    def execute(case, context):
        response = context.call(case["messages"])
        correct = response["final"] == "A"
        return {"answer": response["final"], "correct": correct, "score": int(correct)}

    adapters.register_adapter(
        adapters.BenchmarkAdapter(
            "extension-check",
            "Extension check",
            "exact",
            "https://example.test/source",
            "immutable-test-v1",
            execute,
            preflight=preflight,
        )
    )
    m = manifest(target)
    first = {**m["cases"][0], "benchmark": "extension-check"}
    m["cases"] = [first, {**first, "id": "q2"}]
    target.delay = 0.015
    store = Store(tmp_path)
    run = Engine(store).start(m)
    assert wait_run(store, run["id"])["status"] == "completed"
    assert seen == [["q1"], ["q1", "q2"]]
    assert len(target.requests) == 2
    assert "extension-check" in {item["id"] for item in catalog()["benchmarks"]}
    metric = make_report(store, run["id"])["summary"]["targets"][0]
    assert metric["sr_bench_score"] is None
    assert "extension diagnostic" in metric["score_scope"]
    assert metric["macro_accuracy"] == 1
    rows = store.results(run["id"])
    assert rows[1]["queue_wait_s"] > rows[0]["queue_wait_s"]
    assert rows[0]["started_at"] <= rows[0]["finished_at"]
    assert metric["selected_models"] == {"model": 2}


@pytest.mark.parametrize(
    "scenario", ["complete", "truncated", "reasoning_only", "unknown_usage", "budget"]
)
def test_legacy_mmlu_uses_shared_execution_and_diagnostic_reporting(
    tmp_path: Path, target: ThreadingHTTPServer, scenario: str
) -> None:
    payload: dict[str, Any] = manifest(target)
    payload["cases"] = normalize_records(
        [
            {
                "question_id": 17,
                "question": "Choose the second option.",
                "options": ["First", "Second", "Third"],
                "answer": "B",
                "category": "science",
            }
        ]
    )
    target.answer = "Answer: B\nAnswer: A"
    target.truncated = scenario == "truncated"
    if scenario == "reasoning_only":
        target.answer = ""
    elif scenario == "unknown_usage":
        target.usage_events = []
        payload["cost_policy"] = "capability_only"
    elif scenario == "budget":
        payload["limits"]["max_cost_usd"] = 1e-12
    store = Store(tmp_path)
    run = Engine(store).start(payload)
    assert wait_run(store=store, run_id=run["id"])["status"] == (
        "failed" if scenario == "budget" else "completed"
    )
    result = store.results(run["id"])[0]
    metric = make_report(store=store, run_id=run["id"])["summary"]["targets"][0]
    assert metric["sr_bench_score"] is None
    assert "extension diagnostic" in metric["score_scope"]
    assert metric["total"] == 1
    if scenario == "budget":
        assert target.requests == []
        assert store.calls(run["id"]) == []
        assert "budget" in result["error"]
        return
    assert len(target.requests) == len(store.calls(run["id"])) == 1
    assert target.requests[0]["messages"] == payload["cases"][0]["messages"]
    assert result["correct"] is (scenario in {"complete", "unknown_usage"})
    if scenario == "truncated":
        assert result["details"]["quality_failure"] == "output_limit"
    elif scenario == "reasoning_only":
        assert result["answer"] is None
    else:
        assert result["answer"] == "B"
        assert result["details"]["grader_version"] == "bench-mmlu-pro-plain-v1"
    if scenario == "unknown_usage":
        assert metric["cost_usd"] is None
        assert metric["total_spend_usd"] is None
    else:
        assert metric["tokens"]["output_tokens"] == 3
        assert metric["total_spend_usd"] == pytest.approx(18.2 / 1_000_000)


def test_evidence_pages_are_bounded_and_call_detail_is_run_scoped(tmp_path, target):
    store = Store(tmp_path)
    run, _ = store.create(plan(manifest(target)))
    other, _ = store.create(plan(manifest(target)))
    ids = []
    for index in range(205):
        ids.append(
            store.start_call(
                run["id"],
                str(index),
                "single",
                "subject",
                {
                    "request": {"messages": ["secret-large-prompt"]},
                    "final": "saved answer",
                    "reasoning": "saved reasoning",
                    "selected_model": "model",
                    "usage": {"input_tokens": 1},
                },
            )
        )
        store.result(
            run["id"], str(index), "single", "completed", {"correct": True, "score": 1}
        )
    cursor, seen = 0, []
    while True:
        page = store.page(run["id"], "calls", cursor, 100)
        assert page["total"] == 205 and len(page["calls"]) <= 100
        assert all(
            "request" not in row and "reasoning" not in row and "final" not in row
            for row in page["calls"]
        )
        seen.extend(row["id"] for row in page["calls"])
        if page["next_cursor"] is None:
            break
        cursor = page["next_cursor"]
    assert seen == ids
    assert store.call(run["id"], ids[0])["final"] == "saved answer"
    with pytest.raises(KeyError):
        store.call(other["id"], ids[0])
    assert len(store.page(run["id"], "results", limit=5)["results"]) == 5
    with pytest.raises(ValueError):
        store.page(run["id"], "calls", limit=501)


def usage_trace(receipt: object) -> str:
    """The x-vsr-trace of a config-bound request with a usage receipt."""
    encoded = json.dumps(receipt).replace("\\", "\\\\").replace('"', '\\"')
    return f'config_hash="{"a" * 64}", model_usage="{encoded}"'
