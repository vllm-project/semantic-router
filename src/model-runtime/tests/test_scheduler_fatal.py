"""A monitor may lose its executor even when no request is running."""

import threading
from types import SimpleNamespace

import pytest
from vllm_srun.config import EngineArgs
from vllm_srun.errors import RuntimeServiceError
from vllm_srun.plugins.execution import BatchRejectedError
from vllm_srun.scheduler.batching import Batcher
from vllm_srun.scheduler.scheduler import Scheduler, SchedulerLimits


def _scheduler(run, **kwargs):
    return Scheduler(
        SimpleNamespace(device_thread=True, forward_token_budget=lambda: None),
        Batcher(EngineArgs(max_num_seqs=2)),
        SchedulerLimits(batch_window_ms=0),
        executor=SimpleNamespace(run=run),
        **kwargs,
    )


def _row(value):
    return SimpleNamespace(ids=[value])


@pytest.mark.parametrize(
    ("jobs", "hard", "status"), [(1, True, 413), (2, True, 429), (1, False, 429)]
)
def test_clean_refusal_is_a_request_error_and_keeps_the_executor(jobs, hard, status):
    def run(batch, control):
        if batch.items[0].ids[0] != 3:
            raise BatchRejectedError("capacity", exceeds_limit=hard)
        return [3]

    scheduler = _scheduler(run)
    futures = scheduler.submit_group(
        [[_row(i)] for i in range(jobs)], deadlines=[None] * jobs
    )
    scheduler.start()
    try:
        for future in futures:
            error = future.exception(timeout=5)
            assert isinstance(error, RuntimeServiceError) and error.status == status
        assert scheduler.submit([_row(3)], deadline=None).result(timeout=5) == [3]
        assert scheduler.failure is None
    finally:
        assert scheduler.stop()


def test_idle_failure_wakes_the_worker_and_reports_only_once():
    reported = []
    error = RuntimeError("lost worker")
    scheduler = _scheduler(None, on_failure=reported.append)
    scheduler.start()
    try:
        scheduler.notify_fatal(error)
        scheduler.notify_fatal(RuntimeError("late failure"))
        scheduler._thread.join(timeout=5)
        assert not scheduler._thread.is_alive()
        assert reported == [error]
        with pytest.raises(RuntimeServiceError, match="worker failed"):
            scheduler.submit([_row(1)], deadline=None)
    finally:
        assert scheduler.stop()


def test_monitor_notification_after_clean_shutdown_is_ignored():
    scheduler = _scheduler(None)
    scheduler.start()
    assert scheduler.stop()
    scheduler.notify_fatal(RuntimeError("late failure"))
    assert scheduler.failure is None


def test_failure_interrupts_a_batching_window_before_planning():
    window = threading.Event()
    planned = []

    class WaitingBatcher(Batcher):
        @property
        def coalesces(self):
            window.set()
            return True

    scheduler = _scheduler(None)
    scheduler.batcher = WaitingBatcher(EngineArgs())
    scheduler.limits.batch_window_ms = 60_000
    scheduler.model.forward_token_budget = lambda: planned.append(True)
    future = scheduler.submit([_row(1)], deadline=None)
    scheduler.start()
    try:
        assert window.wait(timeout=5)
        error = RuntimeError("lost worker")
        scheduler.notify_fatal(error)
        assert future.exception(timeout=5) is error
        assert not planned
    finally:
        assert scheduler.stop()


@pytest.mark.parametrize("point", ["taken", "queue", "running", "error", "forward"])
def test_fatal_failure_during_stop_settles_every_admitted_job(point):
    entered, release = threading.Event(), threading.Event()
    error = RuntimeError("lost worker")
    reported = []
    calls = []

    def pause(at):
        if point == at:
            entered.set()
            assert release.wait(timeout=5)

    def run(batch, control):
        calls.append(batch)
        pause("running")
        if point == "error":
            pause("error")
            raise RuntimeError("channel closed")
        return [item.ids[0] for item in batch.items]

    def report(exc):
        reported.append((exc, threading.current_thread(), queued.done()))

    scheduler = _scheduler(
        run,
        observe=lambda event, values: pause(event),
        on_failure=report,
    )
    scheduler.model.forward_token_budget = lambda: pause("taken")
    futures = scheduler.submit_group(
        [[_row(1), _row(2), _row(3)], [_row(4)]], deadlines=[None, None]
    )
    scheduler.start()
    try:
        assert entered.wait(timeout=5)
        queued = scheduler.submit([_row(5)], deadline=None)
        cancelled = scheduler.submit([_row(6)], deadline=None)
        assert cancelled.cancel()
        assert not scheduler.stop(timeout=0)
        scheduler.notify_fatal(error)
        scheduler.notify_fatal(RuntimeError("second error"))
        assert scheduler.failure is error
        assert not queued.done()
        with pytest.raises(RuntimeServiceError, match="worker failed"):
            scheduler.submit([_row(7)], deadline=None)
        release.set()
        for future in [*futures, queued]:
            assert future.exception(timeout=5) is error
        assert scheduler.stop()
        assert reported == [(error, scheduler._thread, False)]
        assert cancelled.cancelled()
        assert scheduler.depth() == scheduler._pending_jobs == 0
        assert scheduler._pending_tokens == 0
        assert len(calls) == (0 if point in ("taken", "queue") else 1)
    finally:
        release.set()
        assert scheduler.stop()


@pytest.mark.parametrize("split", [False, True])
def test_delivery_is_decided_once_per_batch_and_partial_jobs_fail(split):
    error = RuntimeError("lost worker")
    scheduler = _scheduler(lambda batch, control: [i.ids[0] for i in batch.items])
    rest = [_row(2), _row(3)] if split else [_row(2)]
    first, second = scheduler.submit_group([[_row(1)], rest], deadlines=[None, None])
    first.add_done_callback(lambda done: scheduler.notify_fatal(error))
    scheduler.start()
    try:
        assert first.result(timeout=5) == [1]
        if split:
            assert second.exception(timeout=5) is error
        else:
            assert second.result(timeout=5) == [2]
    finally:
        assert scheduler.stop()
