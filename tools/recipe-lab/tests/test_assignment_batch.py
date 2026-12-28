"""Use real worker threads and a deterministic completion barrier."""

import threading
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from recipe_lab.evidence.batch import run_batch


def slot(key, config="candidate"):
    return {"config_sha256": config, "role": "candidate", "assignment_id": key}


def snapshot(*keys):
    return {
        "status": "run",
        "max_concurrency": 2,
        "reused_parent": {"measurement": "parent"},
        "assignments": [slot(k) for k in keys],
    }


def test_batch_lifetime_completion_order_and_refill():
    writer = threading.get_ident()
    events = []
    both = threading.Barrier(2, timeout=10)
    release = threading.Event()

    @contextmanager
    def prepare(config, width):
        events.append((config, width))
        yield release
        events.append("closed")

    def execute(resource, row):
        assert resource is release and threading.get_ident() != writer
        key = row["assignment_id"]
        if key in ("a", "b"):
            both.wait()
        if key == "a":
            assert release.wait(10)
        return key

    def submit(row, key):
        assert threading.get_ident() == writer
        assert row == slot(key)
        events.append(key)
        if key == "b":
            return snapshot("a", "retry")
        if key == "retry":
            release.set()
            return dict(snapshot("a"), draining=True)
        return {"status": "drop"}

    result = run_batch(
        snapshot("a", "b"), prepare=prepare, execute=execute, submit=submit
    )
    assert result == {"status": "drop"}
    assert events == [("candidate", 2), "b", "retry", "a", "closed"]


def test_batch_rejects_mixed_policies_before_setup():
    prepare = Mock()
    args = {"prepare": prepare, "execute": Mock(), "submit": Mock()}
    assert run_batch({"status": "defer"}, **args)["status"] == "defer"
    with pytest.raises(ValueError, match="verified parent"):
        run_batch({"status": "run", "next": slot("a")}, **args)
    for plan in (
        snapshot("a", "a"),
        snapshot("a", "b", "c"),
        dict(snapshot(), assignments=[slot("a"), slot("b", "other")]),
    ):
        with pytest.raises(ValueError, match="inconsistent"):
            run_batch(plan, **args)
    prepare.assert_not_called()


def test_serial_batch_stops_on_worker_error_and_releases_resource():
    events = []

    @contextmanager
    def prepare(config, width):
        events.append((config, width))
        try:
            yield None
        finally:
            events.append("closed")

    submit = Mock()
    with pytest.raises(RuntimeError, match="no receipt"):
        run_batch(
            {"status": "run", "next": slot("a"), "reused_parent": {"tasks": 1}},
            prepare=prepare,
            execute=Mock(side_effect=RuntimeError("no receipt")),
            submit=submit,
        )
    submit.assert_not_called()
    assert events == [("candidate", 1), "closed"]
