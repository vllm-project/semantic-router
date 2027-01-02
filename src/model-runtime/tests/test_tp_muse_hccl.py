"""Opt-in HCCL checks against the same unsharded CPU Muse as Gloo and NCCL."""

import logging
import os
import signal
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

import pytest
import torch
from vllm_srun.distributed.npu import NPUDevices
from vllm_srun.engines.native.parallel.muse_workers import MuseLimits, muse_executor
from vllm_srun.engines.native.parallel.npu import NPUBackend
from vllm_srun.execution.coordinator import ReservationError
from vllm_srun.execution.protocol import Access, Frame, Phase
from vllm_srun.supervision import group as transport

from .test_tp_muse import CONFIG, _checkpoint
from .test_tp_muse_gloo import QUESTIONS, reference, run
from .test_tp_muse_nccl import DEVICES, PAIR, _check, _check_memory

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(
        os.environ.get("SR_TEST_NPU") != "1",
        reason="set SR_TEST_NPU=1 with two assigned NPUs for HCCL",
    ),
]
LOG = logging.getLogger(__name__)


@pytest.fixture
def checkpoint(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(135)
        model, route, index, _, adapters = _checkpoint(tmp_path, True)
    return model, route, index, tuple(adapters)


@contextmanager
def _running(index, adapters, tokens=7, *, backend=NPUBackend):
    # Reversed device order exercises the distinction between rank and ordinal.
    owner = muse_executor(
        CONFIG,
        index,
        replica_id=7,
        size=2,
        output_rank=1,
        limits=MuseLimits(
            tokens,
            12 << 30,
            256 << 20,
            max_batch_tokens=max(64, tokens),
            startup_timeout=120,
        ),
        adapters=adapters,
        backend=backend(NPUDevices(DEVICES)),
    )
    try:
        owner.start(
            engine="native",
            accelerator="npu",
            device_label="npu",
            accelerator_validated=False,
            precision="float32",
        )
        owner.begin_traffic()
        assert len(set(owner._group.pids)) == 2
        yield owner
    finally:
        owner.close(time.monotonic() + 20)
        assert not owner._group._children and owner._directory is None


def test_hccl_rejection_before_run_keeps_both_workers(checkpoint, monkeypatch):
    model, _, index, adapters = checkpoint
    # Fits the host payload. The score table alone exceeds the device budget.
    too_large = replace(PAIR[0], prefix=(1,) * 32760)
    with _running(index, adapters, tokens=32768) as owner:
        pids = owner._group.pids
        frames = owner._control._frames
        phases = []

        def guard(phase, *args, **kwargs):
            assert phase != Phase.RUN
            phases.append(phase)
            return frames(phase, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(owner._control, "_frames", guard)
            with pytest.raises(ReservationError) as error:
                run(owner, [too_large])
        assert error.value.exceeds_limit
        assert phases == [Phase.PREPARE, Phase.ABORT, Phase.CLEAR]
        steps, probes = _check(owner, model, PAIR, monkeypatch)
        assert steps == [(Access.NONE, 10, 0)] and not probes
        assert owner._group.pids == pids
        _check_memory(owner, model, 0)


def test_hccl_routed_resume_and_partial_kv_replay(checkpoint, monkeypatch):
    model, route, index, adapters = checkpoint
    first, second = PAIR
    plain = reference(model, PAIR)
    # The independent full-prefix reference routes only the second block.
    with route.on({"a": torch.arange(4, 7)}, 7):
        routed = reference(model, [second])
    assert not torch.allclose(routed, plain[1:])
    expected = torch.cat((plain[:1], routed))
    with _running(index, adapters) as owner:
        steps, probes = _check(owner, model, PAIR, monkeypatch)
        assert steps == [(Access.SAVE, 7, 1), (Access.RELEASE, 3, 1)]
        assert probes == [((1, 1), [(1,), (1,)])]
        actual = run(owner, [first, replace(second, adapter="a")])
        LOG.info("HCCL routed max_abs=%g", (actual - expected).abs().max().item())
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        steps, probes = _check(owner, model, QUESTIONS, monkeypatch, evict=True)
        assert probes == [((1, 1), [(0,), (1,)]), ((1, 2), [(1,), (1,)])]
        assert steps == [
            (Access.SAVE, 7, 1),
            (Access.SAVE, 7, 2),
            (Access.RELEASE, 3, 2),
            (Access.NONE, 6, 0),
        ]
        # K and V on two layers, four prefix rows, one local FP32 head.
        _check_memory(owner, model, 2 * 2 * 4 * 16 * 4)


@dataclass(frozen=True)
class _FailBeforeSum:
    rank: int
    size: int

    def all_reduce_sum(self, value, *, tag):
        # Leave the peer waiting for its matching collective, without
        # exhausting actual device memory to trigger the allocator error.
        time.sleep(0.4)
        raise torch.OutOfMemoryError("injected allocation failure")


class _FailingBackend(NPUBackend):
    def bind(self, replica, rank, group, weights, limit):
        device = super().bind(replica, rank, group, weights, limit)
        if rank == replica.output_rank:
            return replace(device, tp=_FailBeforeSum(rank, replica.size))
        return device


def test_hccl_allocator_error_surfaces_while_peer_waits(checkpoint):
    _, _, index, adapters = checkpoint
    with _running(index, adapters, backend=_FailingBackend) as owner:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match=r"RUN on rank 1 \(memory\)"):
            run(owner, PAIR)
        elapsed = time.monotonic() - start
        LOG.info("HCCL allocation failure observed in %.3fs", elapsed)
        assert elapsed < owner._step_timeout
        owner.publish_cache(lambda: pytest.fail("failed group published results"))


@pytest.mark.parametrize("fault", ["exit", "stall"])
def test_hccl_resume_failure_and_reload(checkpoint, monkeypatch, fault):
    model, _, index, adapters = checkpoint
    with _running(index, adapters) as owner:
        output = owner._group._channels[1]
        send = transport.send_frame
        dispatched = []

        def interrupt(channel, data):
            if (
                channel is output
                and Frame.decode(data, owner.replica, 1).phase == Phase.RUN
            ):
                dispatched.append(time.monotonic())
                if len(dispatched) == 1:
                    # Use a short deadline only for the subsequent cached step.
                    owner._control.timeout = 3.0
                else:
                    # Rank 0 received RUN. Simulate either a dead peer or one
                    # still waiting for the command, unable to join the sum.
                    if fault == "exit":
                        os.kill(owner._group.pids[1], signal.SIGKILL)
                    return
            send(channel, data)

        with monkeypatch.context() as patch:
            patch.setattr(transport, "send_frame", interrupt)
            with pytest.raises((OSError, EOFError, RuntimeError)) as failure:
                run(owner, PAIR)
        assert len(dispatched) == 2
        elapsed = time.monotonic() - dispatched[1]
        LOG.info("HCCL peer %s observed in %.3fs", fault, elapsed)
        assert isinstance(failure.value, TimeoutError) == (fault == "stall")
        assert elapsed < owner._step_timeout
        with pytest.raises(RuntimeError):
            owner.check_alive()
        owner.publish_cache(lambda: pytest.fail("failed group published results"))

    with _running(index, adapters) as fresh:
        assert fresh.replica.epoch != owner.replica.epoch
        _check_memory(fresh, model, 0)
        steps, _ = _check(fresh, model, QUESTIONS, monkeypatch)
        assert [s[0] for s in steps] == [
            Access.SAVE,
            Access.READ,
            Access.RELEASE,
            Access.NONE,
        ]
