"""Exercise the same two-step reference with local, simulated and CPU workers."""

import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from vllm_srun.execution.coordinator import Work
from vllm_srun.execution.multiproc import WorkerGroupExecutor
from vllm_srun.execution.protocol import Access, RankStep
from vllm_srun.execution.steps import Step, StepResult, execute_steps
from vllm_srun.execution.worker import Completion
from vllm_srun.plugins.execution import BatchInput

from .test_runtime_group_binding import call_pair, group_runtime


def pair_plan(batch):
    assert [item.ids[0] for item in batch.items] == [1, 2]
    seed = tuple(RankStep(1, ((9, n),), 1, Access.SAVE, 7, 1) for n in (2, 3))
    value = yield Step(Work(seed), ())
    assert value == 5
    ranked = tuple(
        RankStep(2, ((22, 2 * n), (11, n)), 9, Access.RELEASE, 7, 1) for n in (10, 1)
    )
    yield Step(Work(ranked), (1, 0))


class SumRunner:
    def __init__(self, replica, rank, group):
        self.rank = rank
        self.output = rank == replica.output_rank
        self.capacity = 64 - rank * 32
        self.group = group

    def prepare(self, step):
        return step

    def run(self, step, slots, state):
        data = torch.tensor([v for _, v in step.inputs], dtype=torch.int64)
        dist.all_reduce(data, group=self.group)
        if step.operation == 1:
            value = data.item()
            return Completion(feedback=value if self.output else None, state=value)
        assert state == 5
        rows = tuple(zip(slots, data.tolist(), strict=True))
        return Completion(rows if self.output else ())


def pair_batch():
    return BatchInput(
        [SimpleNamespace(ids=[i]) for i in (1, 2)], True, 0, "text", False
    )


def test_local_pair():
    def local(work):
        left, right = work.ranks
        result = [a[1] + b[1] for a, b in zip(left.inputs, right.inputs, strict=True)]
        if left.operation == 1:
            return StepResult([], result[0])
        return StepResult([(1, result[0]), (0, result[1])], None)

    assert execute_steps(2, pair_plan(pair_batch()), local) == [11, 22]


def group(runner=SumRunner, **opts):
    return WorkerGroupExecutor(
        pair_plan, runner, replica_id=4, size=2, output_rank=1, **opts
    )


requires_gloo = pytest.mark.skipif(
    not dist.is_gloo_available(), reason="requires CPU Gloo"
)


@requires_gloo
def test_runtime_recovers_idle_death_with_fresh_workers(monkeypatch):
    owners = []

    def create():
        owners.append(group())
        return owners[-1]

    runtime = group_runtime(create)
    served = runtime.lookup(None)
    try:
        runtime.load()
        original = owners[0]
        assert original.capacity == 32
        # Cancel only the first request after both members have run the seed.
        entered, release = threading.Event(), threading.Event()
        commit = original._control._commit

        def pause():
            entered.set()
            assert release.wait(timeout=10)
            commit()

        with monkeypatch.context() as patch:
            patch.setattr(original._control, "_commit", pause)
            left, right = served.scheduler.submit_group(
                [[SimpleNamespace(ids=[i], lane="text")] for i in (1, 2)],
                deadlines=[None, None],
            )
            try:
                assert entered.wait(timeout=10)
                assert left.cancel()
            finally:
                release.set()
            assert right.result(timeout=10) == [22]
            assert left.cancelled()
        assert call_pair(runtime) == (200, [11, 22])
        assert len(original._group.pids) == 2
        os.kill(original._group.pids[0], signal.SIGTERM)
        served.scheduler._thread.join(timeout=10)
        assert served.scheduler.failure is not None
        assert not served.health.ready
        runtime._recover_group("pair")
        assert len(owners) == 2
        assert owners[1].replica.epoch != original.replica.epoch
        original.publish_cache(lambda: pytest.fail("stale cache write"))
        assert call_pair(runtime) == (200, [11, 22])
    finally:
        assert not runtime.stop()
    assert all(not owner._group._children for owner in owners)


class StalledRunner(SumRunner):
    def run(self, step, slots, state):
        if self.rank == 1:
            time.sleep(60)
        return super().run(step, slots, state)


def fail_during_start(replica, rank, group):
    if rank:
        raise RuntimeError("rank one could not initialize")
    return SumRunner(replica, rank, group)


@requires_gloo
def test_missing_startup_ack_never_publishes_or_leaks():
    owner = group(fail_during_start)
    runtime = group_runtime(lambda: owner)
    served = runtime.lookup(None)
    try:
        with pytest.raises((EOFError, OSError, RuntimeError)):
            runtime.load()
        assert not served.health.ready and served.binding is None
        assert not owner._group._children and owner._directory is None
    finally:
        assert not runtime.stop()


@requires_gloo
def test_blocked_collective_cannot_publish_or_hang():
    owner = group(StalledRunner, step_timeout=1.0)
    failure = threading.Event()
    owner.set_failure_handler(lambda error: failure.set())
    try:
        owner.start(
            engine="fixture",
            accelerator="cpu",
            device_label="group",
            accelerator_validated=False,
            precision="int64",
        )
        owner.begin_traffic()
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            owner.run(pair_batch(), SimpleNamespace(nested=False, wrap=lambda fn: fn))
        assert failure.wait(timeout=5)
        assert time.monotonic() - started < 10
        with pytest.raises(RuntimeError, match="failed"):
            owner.check_alive()
    finally:
        owner.close(time.monotonic() + 10)
    assert not owner._group._children
