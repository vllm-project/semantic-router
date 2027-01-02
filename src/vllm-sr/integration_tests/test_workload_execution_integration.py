"""Local HTTP/Postgres acceptance of frozen paired replay and queue recovery."""

import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from cli.sr_bench.service import PREFIX, Server
from cli.sr_bench.store import Store
from cli.sr_bench.workload_execution import WorkloadExecution
from cli.sr_bench.workload_store import WorkloadStore


class RoutedProvider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = "cheap" if body["model"] == "router" else body["model"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if body["model"] == "router":
            self.send_header("x-vsr-selected-model", model)
            self.send_header(
                "x-vsr-trace", 'config_hash="local-config-v1", inference_calls=1'
            )
            self.send_header("x-vsr-selected-decision", "local-test-route")
        self.end_headers()
        content = (
            '{"winner":"tie","reason":"Both correct"}' if model == "judge" else "4"
        )
        data = {
            "model": model,
            "choices": [
                {"index": 0, "delta": {"content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        }
        self.wfile.write(
            ("data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n").encode()
        )
        self.wfile.flush()


def test_paired_run_report_and_restart_ledger(tmp_path):
    dsn = os.environ.get("SR_WORKLOAD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("requires disposable Postgres")
    database = WorkloadStore(dsn)
    owner = "worker-" + uuid.uuid4().hex
    project = database.create_project(owner, "Replay")
    provider = ThreadingHTTPServer(("127.0.0.1", 0), RoutedProvider)

    def price(n):
        return dict.fromkeys(("input", "cached_input", "cache_write", "output"), n)

    targets = [
        {
            "id": "fixed",
            "kind": "single",
            "base_url": f"http://127.0.0.1:{provider.server_port}/v1",
            "model": "expensive",
            "prices": {"expensive": price(10)},
        },
        {
            "id": "routed",
            "kind": "mom",
            "base_url": f"http://127.0.0.1:{provider.server_port}/v1",
            "model": "router",
            "prices": {"cheap": price(1)},
            "config_hash": "local-config-v1",
        },
        {
            "id": "judge",
            "kind": "single",
            "base_url": f"http://127.0.0.1:{provider.server_port}/v1",
            "model": "judge",
            "prices": {"judge": price(1)},
        },
    ]
    (tmp_path / "targets.json").write_text(json.dumps(targets))
    service = Server(
        ("127.0.0.1", 0), Store(tmp_path), "local-service-token", workload_dsn=dsn
    )
    threads = [
        threading.Thread(target=s.serve_forever, daemon=True)
        for s in (service, provider)
    ]
    for thread in threads:
        thread.start()
    origin = f"http://127.0.0.1:{service.server_port}{PREFIX}/workloads/projects/{project['id']}"
    headers = {
        "Authorization": "Bearer local-service-token",
        "X-SR-Bench-Actor-ID": owner,
        "X-SR-Bench-Actor-Role": "write",
    }

    def api(method, path, body=None):
        response = requests.request(
            method, origin + path, json=body, headers=headers, timeout=10
        )
        assert response.status_code < HTTPStatus.MULTIPLE_CHOICES, response.text
        return response.json()

    def await_run(identity):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            run = api("GET", "/runs/" + identity)
            if run["status"] not in {"queued", "running"}:
                return run
            time.sleep(0.1)
        pytest.fail("worker did not finish within 30 seconds")

    try:
        events = [
            {
                "schema_version": "sr-workload-v1",
                "event_id": f"e-{i}",
                "trace_id": f"t-{i}",
                "span_id": f"s-{i}",
                "timestamp": "2026-11-19T00:00:00Z",
                "model": "expensive",
                "status": "completed",
                "capture_content": True,
                "request": {
                    "messages": [
                        {"role": "user", "content": f"Case {i}: what is 2 + 2?"}
                    ]
                },
                "response": {"content": "4"},
            }
            for i in range(40)
        ]
        database.ingest(project["ingest_token"], {"events": events})
        dataset = database.create_dataset(
            owner, project["id"], "Pilot", [e["event_id"] for e in events], split=True
        )
        body = {
            "dataset_id": dataset["id"],
            "baseline": "fixed",
            "router": "routed",
            "scorer": "exact_match",
            "split": "holdout",
            "references": {e["event_id"]: "4" for e in events},
            "thresholds": {"min_cases": 2},
            "limits": {"max_output_tokens": 64},
        }
        plan = api("POST", "/plans", body)
        assert plan["preflight"]["ready"] is True
        run = api("POST", "/runs", {"plan_id": plan["id"], "request_key": "first"})
        assert (
            api("POST", "/runs", {"plan_id": plan["id"], "request_key": "first"})["id"]
            == run["id"]
        )
        finished = await_run(run["id"])
        assert finished["status"] == "completed", finished
        result = api("GET", "/runs/" + run["id"] + "/report")
        assert result["verdict"] == "pass", result
        assert result["summary"]["savings_fraction"] == pytest.approx(0.9)
        assert result["summary"]["quality"]["delta_ci95"] == [0, 0]
        assert result["spend"]["calls"] == plan["preflight"]["case_count"] * 2
        assert all(
            j["arms"]["router"]["decision"] == "local-test-route"
            for j in finished["cases"]
        )
        judge_plan = api(
            "POST", "/plans", {**body, "scorer": "pairwise_judge", "judge": "judge"}
        )
        judged = api(
            "POST", "/runs", {"plan_id": judge_plan["id"], "request_key": "judge"}
        )
        assert await_run(judged["id"])["status"] == "completed"
        judged_report = api("GET", "/runs/" + judged["id"] + "/report")
        judged_overview = api("GET", "/runs/" + judged["id"] + "/overview")
        assert judged_report["verdict"] == judged_overview["verdict"]
        assert judged_report["verdict"] == "insufficient_evidence"
        assert judged_report["gates"] == judged_overview["gates"]
        assert judged_report["cases"][0]["arms"]["router"]["final"]
        assert judged_report["human_review"] == judged_overview["human_review"]
        assert judged_report["spend"]["judge_known_usd"] > 0
        # Stop the worker, then simulate an expired in-flight lease. Recovery must
        # preserve the uncertain dispatched call, fail the exhausted job, and
        # allow untouched queued cases to be claimed on restart.
        service.workload_worker.close()
        queue = WorkloadExecution(database)
        shutdown = queue.start(
            owner, project["id"], plan["id"], "shutdown-before-dispatch"
        )
        untouched = queue.claim()
        assert untouched["run_id"] == shutdown["id"]
        service.workload_worker._execute(untouched)
        assert queue.run(owner, project["id"], shutdown["id"])["attempts"] == []
        retried = WorkloadExecution(database).claim()
        assert retried["id"] == untouched["id"]
        queue.cancel(owner, project["id"], shutdown["id"])
        queue.finish(retried, "cancelled", {"error": "user_cancelled"})

        recovery = queue.start(owner, project["id"], plan["id"], "recovery")
        job = queue.claim()
        assert job["run_id"] == recovery["id"]
        call_id = queue.before_call(job, "baseline", 0.001)
        with database.connection() as db:
            db.execute(
                "UPDATE workload_jobs SET lease_until=now()-interval '1 second' WHERE id=%s",
                (job["id"],),
            )
        assert queue.claim() is None
        retained = queue.run(owner, project["id"], recovery["id"])
        assert retained["attempts"][0]["id"] == call_id
        assert retained["attempts"][0]["status"] == "interrupted"
        assert retained["jobs"][0]["status"] == "failed"
        resumed = queue.claim()
        assert resumed["ordinal"] == 1
        queue.cancel(owner, project["id"], recovery["id"])
        assert not queue.alive(resumed)
        queue.finish(resumed, "cancelled", {"error": "user_cancelled"})
        assert queue.run(owner, project["id"], recovery["id"])["status"] == "cancelled"
    finally:
        service.shutdown()
        provider.shutdown()
        service.server_close()
        provider.server_close()
        for thread in threads:
            thread.join(timeout=5)
        with database.connection() as db:
            db.execute("DELETE FROM workload_projects WHERE owner=%s", (owner,))
