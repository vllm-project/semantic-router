"""Exercise the workload project API and optional Postgres startup."""

import os
import threading
import uuid
from contextlib import contextmanager

import pytest
import requests
from cli.sr_bench import workload_store
from cli.sr_bench.service import PREFIX, Server
from cli.sr_bench.store import Store


@contextmanager
def service(path, **kwargs):
    server = Server(("127.0.0.1", 0), Store(path), "test-service-token", **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(method, route, *, actor="alice", role="write", body=None):
        return requests.request(
            method,
            f"http://127.0.0.1:{server.server_port}{PREFIX}{route}",
            json=body,
            headers={
                "Authorization": "Bearer test-service-token",
                "X-SR-Bench-Actor-ID": actor,
                "X-SR-Bench-Actor-Role": role,
            },
            timeout=5,
        )

    try:
        yield request
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_unconfigured_workloads_do_not_disable_bench(tmp_path):
    with service(tmp_path) as request:
        assert request("GET", "/health").json()["status"] == "ready"
        status = request("GET", "/workloads/status").json()
        assert status["enabled"] is False
        assert status["storage_issue"]["code"] == "workload_storage_unconfigured"
        assert status["storage_issue"]["retryable"] is False


def test_setup_failure_is_reported_and_retried_in_same_service(tmp_path, monkeypatch):
    attempts = []
    clock = [100.0]
    monkeypatch.setattr(
        workload_store, "time", type("Clock", (), {"monotonic": lambda: clock[0]})
    )

    def connect(dsn):
        attempts.append(dsn)
        if len(attempts) == 1:
            raise workload_store.WorkloadSetupError(
                "workload_storage_migration_failed",
                "Workload database migration failed.",
            )
        return object()

    monkeypatch.setattr(workload_store, "WorkloadStore", connect)
    with service(
        tmp_path, workload_dsn="postgresql://workload:local-secret@localhost/db"
    ) as request:
        assert request("GET", "/health").json()["status"] == "ready"
        assert not attempts
        status = request("GET", "/workloads/status").json()
        assert status["enabled"] is False
        assert status["storage_issue"] == {
            "code": "workload_storage_migration_failed",
            "error": "Workload database migration failed.",
            "retryable": True,
        }
        response = request("GET", "/workloads/projects")
        assert response.status_code == 503
        assert response.json() == status["storage_issue"]
        assert "local-secret" not in response.text
        assert len(attempts) == 1
        clock[0] += 6
        status = request("GET", "/workloads/status").json()
        assert status["enabled"] is True
        assert status["storage_issue"] is None
        assert len(attempts) == 2


def test_invalid_dsn_does_not_leak_connection_details(tmp_path):
    pytest.importorskip("psycopg")
    with service(tmp_path, workload_dsn="invalid-dsn secret-value") as request:
        response = request("GET", "/workloads/status")
        assert response.status_code == 200
        assert (
            response.json()["storage_issue"]["code"]
            == "workload_storage_connection_failed"
        )
        assert "secret-value" not in response.text


def test_postgres_project_lifecycle_and_admin_owner_isolation(tmp_path):
    dsn = os.environ.get("SR_WORKLOAD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set SR_WORKLOAD_TEST_DATABASE_URL to a disposable database")
    owner = "alice-" + uuid.uuid4().hex
    store = workload_store.WorkloadStore(dsn)
    try:
        with service(tmp_path, workload_dsn=dsn) as request:
            projects = "/workloads/projects"
            assert (
                request(
                    "POST", projects, actor=owner, role="read", body={"name": "Pilot"}
                ).status_code
                == 403
            )
            created = request("POST", projects, actor=owner, body={"name": "Pilot"})
            assert created.status_code == 201
            project = created.json()
            assert project["ingest_token"].startswith("srw_")
            path = f"{projects}/{project['id']}"
            listed = request("GET", projects, actor=owner, role="read").json()[
                "projects"
            ]
            assert [row["id"] for row in listed] == [project["id"]]
            assert "token_hash" not in listed[0] and "ingest_token" not in listed[0]
            assert request("GET", projects, role="admin").json() == {"projects": []}
            assert (
                request(
                    "POST", path + "/delete", role="admin", body={"name": "Pilot"}
                ).status_code
                == 404
            )
            assert (
                request(
                    "POST", path + "/delete", actor=owner, body={"name": "pilot"}
                ).status_code
                == 400
            )
            assert (
                request(
                    "POST", path + "/retention", actor=owner, body={"days": 7}
                ).json()["retention_days"]
                == 7
            )
            assert request(
                "POST", path + "/delete", actor=owner, body={"name": "Pilot"}
            ).json() == {"deleted": True}
        assert store.projects(owner) == []
    finally:
        with store.connection() as db:
            db.execute("DELETE FROM workload_projects WHERE owner=%s", (owner,))
