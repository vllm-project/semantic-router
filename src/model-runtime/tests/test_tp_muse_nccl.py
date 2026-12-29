"""Dense Muse on two CUDA workers against independent full-prefix CPU forwards."""

import logging
import os
import signal
import time
from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from vllm_srun.engines.native.parallel.muse_cuda import MuseLimits, cuda_muse_executor
from vllm_srun.execution.coordinator import ReservationError
from vllm_srun.execution.protocol import Access, Frame, Phase, RankStep
from vllm_srun.supervision import group as transport

from .test_tp_muse import CONFIG, _checkpoint
from .test_tp_muse_gloo import QUESTIONS, reference, run

pytestmark = pytest.mark.gpu
LOG = logging.getLogger(__name__)
# A rank number is not a device ordinal. The output rank uses device zero.
DEVICES = (1, 0)
PAIR = [QUESTIONS[0], QUESTIONS[2]]


@pytest.fixture
def checkpoint(tmp_path):
    if (
        torch.version.hip is not None
        or not dist.is_nccl_available()
        or torch.cuda.device_count() < 2
    ):
        pytest.skip("requires two CUDA devices and NCCL")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(135)
        model, _, index, _, _ = _checkpoint(tmp_path, False)
    return model, index


@contextmanager
def _running(index, tokens=7, limit_bytes=4 << 30):
    owner = cuda_muse_executor(
        CONFIG,
        index,
        replica_id=7,
        size=2,
        output_rank=1,
        devices=DEVICES,
        limits=MuseLimits(
            tokens, limit_bytes, 256 << 20, max_batch_tokens=max(64, tokens)
        ),
    )
    try:
        owner.start(
            engine="native",
            accelerator="cuda",
            device_label="cuda",
            accelerator_validated=False,
            precision="float32",
        )
        owner.begin_traffic()
        assert len(set(owner._group.pids)) == 2
        yield owner
    finally:
        owner.close(time.monotonic() + 15)
        assert not owner._group._children and owner._directory is None


def _check(owner, model, items, monkeypatch, *, evict=False):
    control = owner._control
    exchange = control._exchange
    steps, probes = [], []

    def capture(phase, controls=None, payload=b""):
        if phase == Phase.PROBE and evict and not probes:
            # Drop the actual KV on rank 0 only. Both ranks consume this command.
            exchange(Phase.DROP, [controls[0], (999, 1)])
            control.seq += 1
        replies = exchange(phase, controls, payload)
        if phase == Phase.PROBE:
            probes.append((controls[0], replies))
        if phase == Phase.PREPARE:
            step, _ = RankStep.unpack(controls[0], payload)
            steps.append((step.access, step.units, step.version))
        return replies

    expected = reference(model, items)
    with monkeypatch.context() as patch:
        patch.setattr(control, "_exchange", capture)
        actual = run(owner, items)
    LOG.info("steps=%s max_abs=%g", steps, (actual - expected).abs().max().item())
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    return steps, probes


def _check_memory(owner, model, kv_bytes):
    full = sum(p.nbytes for p in model.parameters())
    stats = owner.memory_stats()
    LOG.info("full_weight_bytes=%d workers=%s", full, stats)
    assert [(s.rank, s.device) for s in stats] == list(enumerate(DEVICES))
    assert owner.memory_bytes() == sum(s.weight_bytes for s in stats)
    for s in stats:
        # Embeddings and norms are replicated. Attention and MLP are split.
        assert full // 2 < s.weight_bytes < full
        assert s.weight_bytes <= s.loaded_bytes <= s.peak_allocated <= s.peak_reserved
        assert s.peak_kv_bytes == kv_bytes and s.live_kv_bytes == 0


def test_same_questions_packed_or_split_and_one_missing_shard(checkpoint, monkeypatch):
    model, index = checkpoint
    # The exact same two questions fit in one call at 4 + 3 + 3 tokens.
    with _running(index, tokens=10) as owner:
        steps, probes = _check(owner, model, PAIR, monkeypatch)
        assert steps == [(Access.NONE, 10, 0)] and not probes
        _check_memory(owner, model, 0)
        with pytest.raises(RuntimeError, match="already held"), _running(index):
            pytest.fail("second replica claimed the same GPUs")
        owner.check_alive()

    with _running(index, tokens=7) as owner:
        steps, probes = _check(owner, model, PAIR, monkeypatch)
        assert steps == [(Access.SAVE, 7, 1), (Access.RELEASE, 3, 1)]
        assert probes == [((1, 1), [(1,), (1,)])]
        # K and V, two layers, four tokens, one local head of 16 FP32 values.
        local_kv = 2 * 2 * 4 * 1 * 16 * 4
        _check_memory(owner, model, local_kv)
        # Three questions need this prefix. A partial miss rebuilds version 2
        # for both ranks. The other prefix still fits two questions together.
        steps, probes = _check(owner, model, QUESTIONS, monkeypatch, evict=True)
        assert probes == [((1, 1), [(0,), (1,)]), ((1, 2), [(1,), (1,)])]
        assert steps == [
            (Access.SAVE, 7, 1),
            (Access.SAVE, 7, 2),
            (Access.RELEASE, 3, 2),
            (Access.NONE, 6, 0),
        ]
        _check_memory(owner, model, local_kv)


def test_output_worker_loss_during_cached_dispatch_and_reload(checkpoint, monkeypatch):
    model, index = checkpoint
    with _running(index) as owner:
        output_channel = owner._group._channels[1]
        send = transport.send_frame
        dispatched = []

        def lose_output(channel, data):
            if channel is output_channel:
                frame = Frame.decode(data, owner.replica, 1)
                if frame.phase == Phase.RUN:
                    dispatched.append(frame.seq)
                    if len(dispatched) == 2:
                        # Rank 0 has been sent RUN. Its peer disappears before
                        # joining the collective, with the prefix already pinned.
                        os.kill(owner._group.pids[1], signal.SIGKILL)
                        return
            send(channel, data)

        with monkeypatch.context() as patch:
            patch.setattr(transport, "send_frame", lose_output)
            with pytest.raises((OSError, EOFError, RuntimeError)) as failure:
                run(owner, PAIR)
        assert len(dispatched) == 2
        assert not isinstance(failure.value, TimeoutError)
        with pytest.raises(RuntimeError):
            owner.check_alive()
        owner.publish_cache(lambda: pytest.fail("failed replica published results"))

    with _running(index) as fresh:
        assert fresh.replica.epoch != owner.replica.epoch
        _check_memory(fresh, model, 0)
        steps, _ = _check(fresh, model, QUESTIONS, monkeypatch)
        assert [s[0] for s in steps] == [
            Access.SAVE,
            Access.READ,
            Access.RELEASE,
            Access.NONE,
        ]


def test_over_budget_forward_does_not_poison_cuda_workers(checkpoint, monkeypatch):
    model, index = checkpoint
    # A legal frame and token count, but the score table alone exceeds 4 GiB.
    too_large = replace(PAIR[0], prefix=(1,) * 24576)
    with _running(index, tokens=32768) as owner:
        frames = owner._control._frames
        phases = []

        def guard(phase, *args, **kwargs):
            assert phase != Phase.RUN
            phases.append(phase)
            return frames(phase, *args, **kwargs)

        pids = owner._group.pids
        with monkeypatch.context() as patch:
            patch.setattr(owner._control, "_frames", guard)
            with pytest.raises(ReservationError) as error:
                run(owner, [too_large])
        assert error.value.exceeds_limit
        assert phases == [Phase.PREPARE, Phase.ABORT, Phase.CLEAR]
        _check(owner, model, PAIR, monkeypatch)
        assert pids == owner._group.pids
        _check_memory(owner, model, 0)


def test_insufficient_worker_memory_prevents_traffic(checkpoint):
    _, index = checkpoint
    startup_error = (OSError, EOFError, RuntimeError)
    with pytest.raises(startup_error), _running(index, limit_bytes=1):
        pytest.fail("workers entered traffic with a one-byte memory limit")
