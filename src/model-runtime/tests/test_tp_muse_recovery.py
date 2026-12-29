"""Exercise a sharded CPU Muse through the service's real binding lifecycle."""

import asyncio
import threading
from dataclasses import replace

import pytest
import torch
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.engines.native.parallel.muse_cpu import (
    CPULimits,
    MuseQuestion,
    cpu_muse_executor,
)
from vllm_srun.engines.native.parallel.muse_steps import MuseInput
from vllm_srun.execution.protocol import Access, Frame, Phase, ProtocolError
from vllm_srun.plugins.base import SurfacePlan
from vllm_srun.plugins.binding import ExecutionReport, GroupBinding
from vllm_srun.runtime import Runtime
from vllm_srun.supervision.readiness import GoldenResult

from .test_runtime_group_binding import PAIR, PairFrontend, PairPolicy, call_pair
from .test_tp_muse import CONFIG, _checkpoint
from .test_worker_group_gloo import requires_gloo

PREFIX = (5, 6, 7)


class _Question(MuseQuestion):
    @property
    def cache_key(self):
        # This fixture always uses the same prefix and one token per block.
        return str(self.block[0])


class _Frontend(PairFrontend):
    info = replace(PairFrontend.info, dtype="float32")

    def plan_surface(self, surface, request):
        items = [_Question(PREFIX, (i,)) for i in request.body["input"]]
        return SurfacePlan(surface, items, sum(len(item.ids) for item in items))


def _cancel_during_commit(monkeypatch, served, owner, expected):
    entered, resume = threading.Event(), threading.Event()
    commit = owner._control._commit

    def pause():
        entered.set()
        assert resume.wait(timeout=10)
        commit()

    with monkeypatch.context() as patch:
        patch.setattr(owner._control, "_commit", pause)
        left, right = served.scheduler.submit_group(
            [[_Question(PREFIX, (i,))] for i in PAIR["input"]],
            deadlines=[None, None],
        )
        try:
            assert entered.wait(timeout=10)
            assert left.cancel()
        finally:
            resume.set()
        torch.testing.assert_close(
            torch.tensor(right.result(timeout=10)), expected[1:], atol=1e-5, rtol=1e-5
        )
        assert left.cancelled()
    owner.check_alive()


@requires_gloo
def test_muse_lost_commit_fences_cache_and_reverifies_fresh_group(
    tmp_path, monkeypatch
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        native, _, index, _, _ = _checkpoint(tmp_path, False)
    expected, _ = MuseInput(PREFIX, ((1,), (2,))).forward(
        native, context=None, save=False
    )
    owners, verified = [], []

    def check(rows):
        torch.testing.assert_close(torch.tensor(rows), expected, atol=1e-5, rtol=1e-5)

    def build():
        owner = cpu_muse_executor(
            CONFIG,
            index,
            replica_id=4,
            size=2,
            output_rank=1,
            limits=CPULimits(4, 64 << 20, 1 << 20, max_batch_tokens=64),
        )
        owners.append(owner)

        def verify(reference):
            assert not owner._traffic
            # Both questions arrive in one request. Restrict physical forwards
            # to prefix + one block to force a real SAVE then RELEASE.
            access = []
            reserve = owner._control._reserve

            def inspect(step):
                access.append(step.payload.ranks[0].access)
                reserve(step)

            with monkeypatch.context() as patch:
                patch.setattr(owner._control, "_reserve", inspect)
                check(reference("classify", PAIR)["results"])
            assert access == [Access.SAVE, Access.RELEASE]
            verified.append(owner.replica.epoch)
            return GoldenResult("matched", 2, 2, "unsharded-muse")

        return GroupBinding(
            _Frontend(),
            PairPolicy(),
            owner,
            ExecutionReport("native", "cpu", "group", False, "float32", False),
            verify,
        )

    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model="no-local-package", name="pair"),),
            offline=True,
            exit_on_device_error=False,
            result_cache_entries=8,
        ),
        group_bindings={"pair": build},
    )
    served = runtime.lookup(None)
    try:
        runtime.load()
        first = owners[0]
        assert verified == [first.replica.epoch] and first._traffic
        assert served.model is None and served.health.ready
        _cancel_during_commit(monkeypatch, served, first, expected)
        cache = served.cache
        assert not cache.get("1")[0]
        status, rows = call_pair(runtime)
        assert status == 200
        check(rows)
        assert cache.get("1")[0] and cache.get("2")[0]

        # Both workers have already computed AND committed when the host loses
        # an acknowledgement. This request must not publish any of its rows.
        exchange = first._group.exchange

        def drop_ack(messages, deadline, *, discard):
            replies = exchange(messages, deadline, discard=discard)
            phase = Frame.decode(messages[0], first.replica, 0).phase
            return replies[:-1] if phase == Phase.COMMIT else replies

        with monkeypatch.context() as patch:
            patch.setattr(first._group, "exchange", drop_ack)
            status, body = asyncio.run(runtime.call("classify", {"input": [3, 4]}))
        assert status == 500 and "results" not in body
        assert isinstance(served.scheduler.failure, ProtocolError)
        assert not served.health.ready and call_pair(runtime)[0] == 503
        assert not cache.get("3")[0] and not cache.get("4")[0]
        first.publish_cache(lambda: pytest.fail("failed group published results"))

        runtime._recover_group("pair")
        first, replacement = owners
        assert not first._group._children and first._directory is None
        assert first.replica.epoch != replacement.replica.epoch
        assert verified == [first.replica.epoch, replacement.replica.epoch]
        assert served.health.ready and replacement._traffic
        assert served.cache is not cache and not served.cache.get("1")[0]
        first.publish_cache(lambda: pytest.fail("retired group published results"))
        status, rows = call_pair(runtime)
        assert status == 200
        check(rows)
        assert served.cache.get("1")[0]
    finally:
        assert not runtime.stop()
    assert all(not o._group._children and o._directory is None for o in owners)
