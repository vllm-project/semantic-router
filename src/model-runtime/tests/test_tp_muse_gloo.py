"""Real private Gloo groups, checkpoint slices, cross-step KV and fault boundaries."""

import os
import signal
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from vllm_srun.engines.native.models.branch import Branches
from vllm_srun.engines.native.parallel.muse_cpu import (
    CPULimits,
    MuseQuestion,
    cpu_muse_executor,
)
from vllm_srun.execution.coordinator import ReservationError
from vllm_srun.execution.protocol import Access, Phase, ProtocolError, Refusal
from vllm_srun.plugins.execution import BatchInput

from .test_tp_muse import CONFIG, CPU, _checkpoint

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
PREFIX = (1, 2, 3, 4)
OTHER = (10, 11)
QUESTIONS = [
    MuseQuestion(PREFIX, (5, 6, 7)),
    MuseQuestion(OTHER, (12, 13)),
    MuseQuestion(PREFIX, (7, 8, 9)),
    MuseQuestion(PREFIX, (3, 8, 1)),
    MuseQuestion(OTHER, (11, 14)),
]
CONTROL = SimpleNamespace(nested=False, wrap=lambda fn: fn)


@pytest.fixture
def checkpoint(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(135)
        model, _, index, _, _ = _checkpoint(tmp_path, False)
    return model, index


@torch.no_grad()
def reference(model, items):
    # Separate full-prefix calls, no TP codecs, no shared cache or row remapping.
    outputs = []
    for item in items:
        packed = Branches([len(item.prefix)], [len(item.block)], [0], model.layout, CPU)
        hidden = model.forward_branches(
            model.embed(torch.tensor([item.prefix + item.block])),
            torch.arange(len(item.ids))[None],
            packed,
        )
        outputs.append(hidden[0, -1])
    return torch.stack(outputs)


def executor(
    index, size=2, output_rank=1, limit_bytes=64 << 20, *, max_tokens=7, **options
):
    return cpu_muse_executor(
        CONFIG,
        index,
        replica_id=7,
        size=size,
        output_rank=output_rank,
        limits=CPULimits(max_tokens, limit_bytes, 1 << 20, **options),
    )


@contextmanager
def running(owner):
    try:
        owner.start(
            engine="native",
            accelerator="cpu",
            device_label="cpu",
            accelerator_validated=False,
            precision="float32",
        )
        owner.begin_traffic()
        yield owner
    finally:
        owner.close(time.monotonic() + 15)
        assert not owner._group._children


def run(owner, items=QUESTIONS):
    return torch.tensor(owner.run(BatchInput(items, True, 0, "text", False), CONTROL))


def test_muse_step_deadline_is_independent_of_startup(checkpoint):
    _, index = checkpoint
    owner = executor(index, startup_timeout=60, step_timeout=120)
    assert owner._control.timeout == 120
    assert owner._step_timeout == 120
    assert owner._startup_timeout == 60
    with pytest.raises(ValueError, match="deadlines"):
        executor(index, step_timeout=float("inf"))


@pytest.mark.parametrize(("size", "output"), [(2, 1), (4, 0)])
def test_real_shards_reuse_and_recompute(checkpoint, size, output, monkeypatch):
    model, index = checkpoint
    expected = reference(model, QUESTIONS)
    with running(executor(index, size, output)) as owner:
        assert len(set(owner._group.pids)) == size
        for block in ((64,), (1, 2, 3, 4)):
            with pytest.raises(ReservationError) as rejected:
                run(owner, [MuseQuestion(PREFIX, block)])
            assert rejected.value.exceeds_limit
            owner.check_alive()
        control = owner._control
        exchange = control._exchange
        commands = []
        probes = []
        versions = []
        evict = False

        def capture(phase, controls=None, payload=b""):
            nonlocal evict
            if phase == Phase.PROBE and evict:
                # Drop only the first rank's copy via its real worker state table.
                # Its peers drop a nonexistent key so all consume one sequence.
                exchange(Phase.DROP, [controls[0]] + [(999, 1)] * (size - 1))
                control.seq += 1
                evict = False
            if phase == Phase.PREPARE:
                commands.append(Access(controls[0][2]))
            replies = exchange(phase, controls, payload)
            if phase == Phase.PROBE:
                probes.append(replies)
                versions.append(controls[0])
            return replies

        monkeypatch.setattr(control, "_exchange", capture)
        # Enough blocks for several chunks, but no state to save or resume.
        pids = owner._group.pids
        with pytest.raises(ReservationError, match="invalid Muse prefix"):
            run(owner, [MuseQuestion((), (1, 2, 3))] * 6)
        assert not commands and not probes
        torch.testing.assert_close(run(owner), expected, atol=1e-5, rtol=1e-5)
        assert owner._group.pids == pids
        assert commands == [Access.SAVE, Access.READ, Access.RELEASE, Access.NONE]
        assert probes == [[(1,)] * size] * 2
        evict = True
        commands.clear()
        probes.clear()
        versions.clear()
        torch.testing.assert_close(run(owner), expected, atol=1e-5, rtol=1e-5)
        assert probes == [[(0,)] + [(1,)] * (size - 1), [(1,)] * size]
        assert versions == [(1, 1), (1, 2)]
        assert commands == [Access.SAVE, Access.SAVE, Access.RELEASE, Access.NONE]
        # Reusing key 1 in a new batch must never resurrect prior content.
        changed = [replace(q, prefix=(8, 8, 2, 1)) for q in QUESTIONS[:2]]
        torch.testing.assert_close(
            run(owner, changed), reference(model, changed), atol=1e-5, rtol=1e-5
        )


def test_workspace_limit_rejects_before_run_and_keeps_group(checkpoint, monkeypatch):
    model, index = checkpoint
    # Both inputs fit the token cap. Two local FP32 heads need at least
    # 128 MiB for the full score matrix alone, above the 64 MiB rank limit.
    long = (1,) * 4096
    short = QUESTIONS[:1]
    expected = reference(model, short)
    with running(executor(index, max_tokens=8192)) as owner:
        pids = owner._group.pids
        frames = owner._control._frames
        phases = []

        def capture(phase, *args, **kwargs):
            assert phase != Phase.RUN, "over-budget step reached execution"
            phases.append(phase)
            replies = frames(phase, *args, **kwargs)
            if phase == Phase.PREPARE:
                assert [r.data for r in replies] == [Refusal.LIMIT.value] * len(pids)
            return replies

        for item in (MuseQuestion(long, (2,)), MuseQuestion((2,), long)):
            phases.clear()
            with monkeypatch.context() as patch:
                patch.setattr(owner._control, "_frames", capture)
                with pytest.raises(ReservationError) as rejected:
                    run(owner, [item])
            assert rejected.value.exceeds_limit
            assert phases == [Phase.PREPARE, Phase.ABORT, Phase.CLEAR]
            torch.testing.assert_close(
                run(owner, short), expected, atol=1e-5, rtol=1e-5
            )
            assert owner._group.pids == pids


def test_death_with_live_kv_fences_replica(checkpoint, monkeypatch):
    model, index = checkpoint
    owner = executor(index)
    with running(owner):
        commit = owner._control._commit

        def lose_member():
            commit()
            os.kill(owner._group.pids[0], signal.SIGKILL)

        monkeypatch.setattr(owner._control, "_commit", lose_member)
        with pytest.raises((OSError, EOFError, RuntimeError)):
            run(owner)
        with pytest.raises(RuntimeError):
            owner.check_alive()
        owner.publish_cache(lambda: pytest.fail("published after worker death"))
    with running(executor(index)) as fresh:
        assert fresh.replica.epoch != owner.replica.epoch
        torch.testing.assert_close(
            run(fresh), reference(model, QUESTIONS), atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize("fault", ["plan", "receipt", "budget"])
def test_reject_incomplete_startup(checkpoint, fault):
    _, index = checkpoint
    owner = executor(index, limit_bytes=1 if fault == "budget" else 64 << 20)
    if fault == "budget":
        error = (OSError, EOFError, RuntimeError)
    else:
        field = "identities" if fault == "plan" else "receipts"
        reports = getattr(owner._runner, field)
        owner._runner = replace(owner._runner, **{field: (reports[0], reports[0])})
        error = ProtocolError
    with pytest.raises(error), running(owner):
        pytest.fail("unverified workers entered traffic")
