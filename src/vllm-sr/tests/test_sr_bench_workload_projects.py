"""Exercise workload setup without a Postgres dependency."""

import threading
from contextlib import contextmanager

import requests
from cli.sr_bench import workload_store
from cli.sr_bench.service import PREFIX, Server
from cli.sr_bench.store import Store


@contextmanager
def service(path, **kwargs):
    server = Server(
        ("127.0.0.1", 0),
        Store(path),
        "test-service-token",
        enable_workload_execution=False,
        **kwargs,
    )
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
