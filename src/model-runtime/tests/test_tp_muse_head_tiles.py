"""The SDPA fallback budget must bound every real call, including cache hits."""

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from vllm_srun.engines.native.models.muse_glimmer import (
    Attention,
    MuseGlimmerBackbone,
    SDPAHeadTiles,
)
from vllm_srun.engines.native.parallel.devices import RankDevice
from vllm_srun.engines.native.parallel.layout import compile_layout
from vllm_srun.engines.native.parallel.muse import muse_layout
from vllm_srun.engines.native.parallel.muse_forward import MuseForward
from vllm_srun.engines.native.parallel.muse_memory import MuseWorkspace
from vllm_srun.engines.native.parallel.muse_staging import MuseShard
from vllm_srun.engines.native.parallel.muse_steps import MuseInput
from vllm_srun.execution.protocol import Refusal
from vllm_srun.plugins.base import BranchBatch

from .test_tp_muse import CONFIG, _checkpoint


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("bidir", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_tiled_attention_keeps_keys_positions_and_masks(layer, bidir, cached):
    # Force a short last group and cover sliding/full state and question calls.
    config = dict(CONFIG, num_attention_heads=5, num_key_value_heads=1, head_dim=16)
    attn = Attention(config, layer)
    gen = torch.Generator().manual_seed(14)
    q = torch.randn(9, 5, 16, generator=gen)
    k, v = torch.randn(2, 16, 1, 16, generator=gen)

    def run():
        if cached:
            return attn.block(q, k[:7], v[:7], k[7:], v[7:], bidir)
        return attn.state(q, k[:9], v[:9], bidir)

    expected = run()
    attn.head_tiles = SDPAHeadTiles(48)
    with patch.object(
        F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
    ) as sdpa:
        actual = run()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert sdpa.call_count > 1
    for call in sdpa.call_args_list:
        queries, keys, values = call.args
        area = queries.shape[-2] * keys.shape[-2]
        assert keys.shape == values.shape
        assert keys.shape[1] == 1
        assert area * queries.shape[1] <= max(48, area)
        assert call.kwargs["scale"] == attn.scaling


def test_tile_bound_includes_smaller_untiled_calls_and_one_oversize_head():
    with pytest.raises(ValueError):
        SDPAHeadTiles(0)
    tiles = SDPAHeadTiles(64)
    # 16 cells x 4 heads can cost more than 17 cells x 2 heads.
    assert tiles.width(4, 16) == 4
    assert tiles.width(4, 17) == 2
    assert tiles.peak_scores(4, 17) >= 64
    for heads in (1, 2, 5, 16):
        for area in (1, 9, 17, 32, 64, 65, 126):
            peak = tiles.peak_scores(heads, area)
            assert peak >= max(tiles.width(heads, n) * n for n in range(1, area + 1))


def test_16k_tp2_prices_the_actual_tiling_and_staging():
    # Release geometry with no weight allocation. Reproduce the 3-question case.
    ws = MuseWorkspace(
        hidden=6656,
        inner=9984,
        heads=16,
        kv_heads=1,
        dim=128,
        full=True,
        window=128,
        adapter_rank=0,
        kv_per_token=0,
        kv_projection_width=256,
    )
    data = MuseInput((1,) * 16254, ((2,) * 48, (3,) * 42, (4,) * 40))
    tiles = SDPAHeadTiles((1 << 31) - 1)
    tiled = replace(ws, head_tiles=tiles)
    assert tiles.width(ws.heads, ws.score_area(data)) == 8
    assert tiles.width(8, ws.score_area(data)) == 8
    extra = 2 * data.token_count * ws.heads * ws.dim * 4
    saved = (16254**2 * 16 - tiles.max_scores) * 9
    assert ws.bytes_for(data) - tiled.bytes_for(data) == saved - extra
    assert tiled.bytes_for(data) < 25 << 30 < ws.bytes_for(data)
    cached = MuseInput((), data.blocks, len(data.prefix))
    assert tiled.bytes_for(cached) == ws.bytes_for(cached)
    huge = MuseInput((1,) * 32638, data.blocks)
    assert tiled.bytes_for(huge) > tiled.bytes_for(data)


def _shard(tmp_path, kind="npu", kv_heads=1):
    with torch.random.fork_rng(devices=[]):
        _, route, index, sources, adapters = _checkpoint(tmp_path, True)
    layout = muse_layout(CONFIG, sources, adapters)
    rank = compile_layout(layout, index, 2, 0).ranks[0]
    model = MuseGlimmerBackbone(
        dict(CONFIG, num_attention_heads=2, num_key_value_heads=kv_heads, head_dim=16)
    )
    device = RankDevice(Mock(type=kind), None, lambda: 100 << 30)
    return MuseShard(rank, device, model, route, None)


@pytest.mark.parametrize("kind", ["cpu", "cuda"])
def test_non_npu_workers_keep_the_original_attention_budget(tmp_path, kind):
    shard = _shard(tmp_path, kind)
    engine = MuseForward(shard, 1 << 30, 1024)
    assert engine.workspace.head_tiles is None
    assert all(layer.self_attn.head_tiles is None for layer in shard.model.layers)


def test_worker_requires_the_same_head_layout_for_budget_and_run(tmp_path):
    with pytest.raises(ValueError, match="attention heads disagree"):
        MuseForward(_shard(tmp_path, kv_heads=2), 1 << 30, 1024)


def test_worker_binds_the_budget_to_each_layer_and_respects_limits(tmp_path):
    shard = _shard(tmp_path)
    model = shard.model
    engine = MuseForward(shard, 1 << 30, 1024)
    assert engine.workspace.head_tiles is not None
    assert all(
        layer.self_attn.head_tiles is engine.workspace.head_tiles
        for layer in model.layers
    )
    batch = BranchBatch([[1] * 33000], [[2]], [0])
    data = MuseInput((1,) * 33000, ((2,),))
    dims = engine.workspace
    step = dims.bytes_for(data) + 4 * dims.hidden * 4
    engine.limit = engine.budget.resident_bytes + step + 1024
    assert engine.admits(batch, 0, False, {}) is True
    engine.limit -= 1
    assert engine.admits(batch, 0, False, {}) is Refusal.LIMIT


@pytest.mark.parametrize("copies", [2, 4])
def test_repeated_local_heads_keep_every_query_and_one_copy_of_each_key(copies):
    attn = Attention(
        dict(CONFIG, num_attention_heads=4, num_key_value_heads=1, head_dim=16), 0
    )
    q, k, v = (torch.randn(n, h, 16) for n, h in ((3, 4), (11, 1), (11, 1)))
    expected = attn.attend(q, k, v)
    limit = 3 * 11 * 4 * copies
    for budget, heads in [(limit, 4 * copies), (limit - 1, 4)]:
        attn.head_tiles = SDPAHeadTiles(budget, block_copies=copies)
        with patch.object(attn, "_sdpa", wraps=attn._sdpa) as call:
            result = attn.attend(q, k, v)
        torch.testing.assert_close(result, expected)
        queries, keys = call.call_args.args[:2]
        assert queries.shape == (3, heads, 16)
        assert keys.shape == (11, heads // 4, 16)


def test_tp4_channel_workspace_uses_the_peak_of_sequential_phases():
    ws = MuseWorkspace(
        hidden=6656,
        inner=4992,
        heads=8,
        kv_heads=1,
        dim=128,
        full=True,
        window=128,
        adapter_rank=0,
        kv_per_token=0,
        kv_projection_width=256,
        head_tiles=SDPAHeadTiles((1 << 31) - 1, block_copies=4),
    )
    channels = replace(ws, gather_width=19968, channel_exchange=True)
    large = MuseInput((1,) * 32638, ((2,) * 48, (3,) * 42, (4,) * 40))
    # At 32K, attention alone bounds the later projection phase.
    assert channels.bytes_for(large) == ws.bytes_for(large)
    small = MuseInput((1,) * 222, ((2,) * 48, (3,) * 42, (4,) * 40))
    # A short request must still pay for the restored weight width and
    # gathered activations, even with small attention scores.
    required = 4 * (6656 * (19968 + 1) + 3 * 352 * 19968)
    assert channels.bytes_for(small) >= required + 4 * 352 * 4992 * 4
    assert channels.bytes_for(small) > ws.bytes_for(small)
