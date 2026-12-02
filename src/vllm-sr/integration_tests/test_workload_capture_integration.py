"""Real Postgres + HTTP acceptance for the workload capture boundary.

Run with SR_WORKLOAD_TEST_DATABASE_URL pointing at a disposable local database.
"""

import os
import threading
import uuid
from http import HTTPStatus

import pytest
import requests
from cli.sr_bench.service import PREFIX, Server
from cli.sr_bench.store import Store
from cli.sr_bench.workload_store import WorkloadStore


def test_capture_freeze_and_project_isolation(tmp_path):
    dsn = os.environ.get("SR_WORKLOAD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("requires a disposable Postgres database")
    database = WorkloadStore(dsn)
    token = uuid.uuid4().hex
    owner = "test-" + uuid.uuid4().hex
    server = Server(("127.0.0.1", 0), Store(tmp_path), token, workloads=database)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}{PREFIX}"
    admin = {
        "Authorization": f"Bearer {token}",
        "X-SR-Bench-Actor-ID": owner,
        "X-SR-Bench-Actor-Role": "write",
    }

    def call(method, path, body=None, headers=None):
        return requests.request(
            method, origin + path, json=body, headers=headers or admin, timeout=5
        )

    try:
        response = call("POST", "/workloads/projects", {"name": "Support"})
        assert response.status_code == HTTPStatus.CREATED, response.text
        project = response.json()
        path = "/workloads/projects/" + project["id"]
        ingest = {"Authorization": "Bearer " + project["ingest_token"]}
        event = {
            "schema_version": "sr-workload-v1",
            "event_id": "event-1",
            "trace_id": "trace-1",
            "span_id": "span-1",
            "timestamp": "2026-11-18T00:00:00Z",
            "model": "fixed-model",
            "status": "completed",
            "capture_content": True,
            "request": {"messages": [{"role": "user", "content": "What is 2 + 2?"}]},
            "response": {"content": "4"},
            "duration_ms": 12,
        }
        for expected in (1, 0):
            response = call("POST", "/capture/traces", {"events": [event]}, ingest)
            assert response.status_code == HTTPStatus.OK, response.text
            assert response.json()["inserted"] == expected
        # An ID conflict must roll back earlier inserts in the same batch.
        response = call(
            "POST",
            "/capture/traces",
            {
                "events": [
                    {**event, "event_id": "rolled-back"},
                    {**event, "model": "changed"},
                ]
            },
            ingest,
        )
        assert response.status_code == HTTPStatus.CONFLICT
        traces = call("GET", path + "/traces").json()["traces"]
        assert [r["event_id"] for r in traces] == ["event-1"]
        assert traces[0]["replayable"] is True
        response = call(
            "POST", path + "/datasets", {"name": "Pilot", "event_ids": ["event-1"]}
        )
        assert response.status_code == HTTPStatus.CREATED, response.text
        dataset = response.json()
        loaded = call("GET", path + "/datasets/" + dataset["id"]).json()
        assert loaded["cases"] == [event]
        assert loaded["sha256"] == dataset["sha256"]
        metadata = {k: v for k, v in event.items() if k not in {"request", "response"}}
        metadata.update(event_id="metadata", capture_content=False)
        assert (
            call("POST", "/capture/traces", {"events": [metadata]}, ingest).status_code
            == HTTPStatus.OK
        )
        assert (
            call(
                "POST",
                path + "/datasets",
                {"name": "Invalid", "event_ids": ["metadata"]},
            ).status_code
            == HTTPStatus.BAD_REQUEST
        )
        # A capture key cannot read projects or create evaluation resources.
        assert (
            call("GET", "/workloads/projects", headers=ingest).status_code
            == HTTPStatus.FORBIDDEN
        )
        stranger = {**admin, "X-SR-Bench-Actor-ID": owner + "-other"}
        assert (
            call("GET", path + "/traces", headers=stranger).status_code
            == HTTPStatus.NOT_FOUND
        )
        assert (
            call(
                "GET", path + "/datasets/" + dataset["id"], headers=stranger
            ).status_code
            == HTTPStatus.NOT_FOUND
        )
        reader = {**admin, "X-SR-Bench-Actor-Role": "read"}
        assert (
            call(
                "POST",
                path + "/datasets",
                {"name": "Forbidden", "event_ids": ["event-1"]},
                reader,
            ).status_code
            == HTTPStatus.FORBIDDEN
        )
        page = call("GET", path + "/traces?limit=1").json()
        assert len(page["traces"]) == 1 and page["next_cursor"]
        assert (
            len(
                call("GET", path + f"/traces?before={page['next_cursor']}").json()[
                    "traces"
                ]
            )
            == 1
        )
        invalid = {
            **event,
            "event_id": "bad",
            "request": {"messages": [], "api_key": "must-not-store"},
        }
        assert (
            call("POST", "/capture/traces", {"events": [invalid]}, ingest).status_code
            == HTTPStatus.BAD_REQUEST
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        with database.connection() as db:
            db.execute("DELETE FROM workload_projects WHERE owner=%s", (owner,))
