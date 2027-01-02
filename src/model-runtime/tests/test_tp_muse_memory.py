"""Shape, state lifetime and allocator pressure are separate capacity checks."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.engines.native.models.branch import Context
from vllm_srun.engines.native.parallel.devices import RankDevice, _Memory
from vllm_srun.engines.native.parallel.layout import compile_layout
from vllm_srun.engines.native.parallel.muse import muse_layout
from vllm_srun.engines.native.parallel.muse_memory import MuseWorkspace
from vllm_srun.engines.native.parallel.muse_steps import MuseInput
from vllm_srun.engines.native.parallel.muse_workers import MuseLimits, _Local, _Runner
from vllm_srun.execution.bootstrap import DeviceBudgetError
from vllm_srun.execution.protocol import Access, RankStep, Refusal

from .test_tp_muse import CONFIG, CPU, _checkpoint


@pytest.fixture
def local(tmp_path):
    with torch.random.fork_rng(devices=[]):
        _, _, index, sources, adapters = _checkpoint(tmp_path, True)
    layout = muse_layout(CONFIG, sources, adapters)
    plan = compile_layout(layout, index, 2, 0).ranks[0]
    device = RankDevice(CPU, None, lambda: 64 << 20, initialized=4096)
    return _Local(
        CONFIG,
        plan,
        MuseLimits(8192, 64 << 20, 1),
        device,
        MuseWorkspace.from_plan(CONFIG, plan),
    )


def test_workspace_follows_local_shapes_and_largest_attention_call(local):
    ws = local.workspace
    assert (ws.heads, ws.kv_heads, ws.dim, ws.inner) == (2, 1, 16, 48)
    assert ws.adapter_rank == 3
    blocks = ((2,) * 8, (3,) * 8)
    packed = MuseInput((1,) * 16, blocks)
    long = MuseInput((1,) * 24, (blocks[0],))
    assert long.token_count == packed.token_count
    assert ws.score_area(packed) == 16 * 16
    assert ws.score_area(long) == 24 * 24
    assert ws.bytes_for(long) > ws.bytes_for(packed)
    wide = replace(ws, kv_projection_width=32)
    assert wide.bytes_for(packed) - ws.bytes_for(packed) == 32 * packed.token_count * 4
    assert wide.kv_per_token == ws.kv_per_token
    assert ws.bytes_for(replace(packed, routes=(1, 2))) > ws.bytes_for(packed)
    assert replace(ws, inner=1024).bytes_for(packed) > ws.bytes_for(packed)

    sliding = replace(ws, full=False, window=4)
    assert sliding.score_area(packed) == 8 * (3 + 8)
    assert sliding.score_area(MuseInput((1,) * 512, ((2,),))) == 4 * 7
    assert ws.score_area(MuseInput((), blocks, 16)) == 8 * (16 + 8)


def test_row_cast_budget_covers_the_largest_local_product(local):
    ws = local.workspace
    assert ws.row_cast_bytes(8) == (64 * 48 + 8 * 48) * 4
    wide = replace(ws, heads=4)
    assert wide.row_cast_bytes(8) == (64 * 64 + 8 * 64) * 4


def _step(data, access):
    return RankStep(
        1,
        ((0, len(data.blocks[0])),),
        data.token_count,
        access,
        1,
        1,
        data.to_bytes(),
        CONFIG["hidden_size"],
    )


def test_read_and_replay_are_priced_separately(local):
    data = MuseInput((1,) * 1024, ((2,),))
    cached = MuseInput((), data.blocks, len(data.prefix))
    ws = local.workspace
    k = torch.empty(2, 1024, 1, 16)
    state = Context(k, torch.empty_like(k), 1024)
    assert state.nbytes == 1024 * ws.kv_per_token
    states = {(1, 1): state}
    fixed = local.device.initialized + local.plan.budget().resident_bytes
    read = _step(cached, Access.READ)
    replay = replace(_step(data, Access.SAVE), version=2)
    limit = fixed + state.nbytes + ws.bytes_for(cached)
    small = replace(local, limits=replace(local.limits, limit_bytes=limit))
    assert small.admits(read, states) is True
    assert small.admits(replay, {}) is Refusal.LIMIT
    below = replace(small, limits=replace(small.limits, limit_bytes=limit - 1))
    assert below.admits(read, states) is Refusal.LIMIT

    # DROP removed the missed version. Another live prefix still costs memory.
    other = {(2, 1): state}
    limit = fixed + state.nbytes + ws.bytes_for(data)
    larger = replace(local, limits=replace(local.limits, limit_bytes=limit))
    assert larger.admits(replay, {}) is True
    assert larger.admits(replay, other) is False
    assert local.admits(replay, other) is True


def test_native_allocator_failure_is_a_fatal_device_budget_error(local, monkeypatch):
    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("allocator details")

    monkeypatch.setattr(MuseInput, "forward", fail)
    runner = _Runner(None, local.limits, True, None, (), None)
    step = _step(MuseInput((1,), ((2,),)), Access.NONE)
    with pytest.raises(DeviceBudgetError, match="exhausted device memory"):
        runner.run(step, step.rows, None)


def test_workspace_floor_and_temporary_pressure(local):
    floor = 1 << 20
    step = _step(MuseInput((1,), ((2,),)), Access.NONE)
    free = floor - 1
    rank = replace(
        local,
        device=replace(local.device, free=lambda: free),
        limits=replace(local.limits, workspace_bytes=floor),
    )
    assert rank.admits(step, {}) is False
    free += 1
    assert rank.admits(step, {}) is True


def test_device_rechecks_room_after_conditional_reclaim(monkeypatch):
    monitor = _Memory(0, 1, 20, 10, 0, 90)
    reserved = 60
    calls = []

    def release():
        nonlocal reserved
        calls.append(reserved)
        reserved = 40  # Not all idle blocks could be reclaimed.

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (90 - reserved, 100))
    monkeypatch.setattr(torch.cuda, "empty_cache", release)
    assert monitor.available(20) == 20
    assert monitor.available(51) < 51
    assert not calls
    assert monitor.available(45) == 40
    assert calls == [60]

    # Current usage is low again, but an earlier overrun still fences the group.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: 81)
    with pytest.raises(DeviceBudgetError):
        monitor.completed(0)
