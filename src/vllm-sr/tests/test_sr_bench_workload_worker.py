"""Worker shutdown must not consume a lease before the first dispatch."""

from cli.sr_bench.workload_execution import DispatchStoppedError
from cli.sr_bench.workload_worker import WorkloadWorker


def test_closed_worker_releases_undispatched_job():
    calls = []

    class Execution:
        def alive(self, job, heartbeat=False):
            return True

        def release_undispatched(self, job):
            calls.append("release")
            return True

        def finish(self, job, status, result):
            calls.append("finish")

    worker = WorkloadWorker(None)
    worker.execution = Execution()
    worker.stopping.set()

    def before_dispatch(job, role, request, cancelled):
        assert cancelled()
        raise DispatchStoppedError("worker closed")

    worker._call = before_dispatch
    worker._execute(
        {
            "id": "job-1",
            "ordinal": 0,
            "plan": {
                "cases": [{"event_id": "case-1", "request": {"messages": []}}],
                "scorer": "diagnostic",
            },
        }
    )
    assert calls == ["release"]
