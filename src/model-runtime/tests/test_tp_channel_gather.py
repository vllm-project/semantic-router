"""The channel protocol moves activations and completed outputs, never partial dots."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from vllm_srun.distributed import hccl
from vllm_srun.distributed.channel_gather import ChannelProjection
from vllm_srun.engines.native.parallel.linear import (
    ColumnParallelLinear,
    GatheredColumnLinear,
)


def _group():
    tp = object.__new__(hccl.HCCLTPGroup)
    tp.rank = 0
    tp.size = 2
    tp._backend = "HCCL"
    tp._group = object()
    tp._sequence = 0
    tp._device = torch.device("cpu")
    tp._agree = Mock(return_value=True)
    return tp


@pytest.mark.parametrize("tile", [0, 2])
def test_projection_waits_for_each_rank_and_places_columns_in_order(monkeypatch, tile):
    tp = _group()
    op = ChannelProjection(
        "o", (7, 2), torch.bfloat16, tile_rows=tile, output_channels=1
    )
    issued = []
    finished = []

    def gather(out, part, *, group, async_op):
        assert group is tp._group and async_op
        ix = len(issued)
        issued.append(part.numel())

        def wait():
            assert ix not in finished
            finished.append(ix)
            out.copy_(torch.cat([part, part + 8]))

        return Mock(wait=wait)

    monkeypatch.setattr(hccl.dist, "all_gather_into_tensor", gather)
    value = torch.arange(14, dtype=torch.bfloat16).reshape(7, 2)

    def project(x):
        assert torch.equal(x[:, 2:], x[:, :2] + 8)
        return x[:, 1:2] + x[:, 2:3]

    with torch.inference_mode(), tp.planned_channels([op]):
        result = tp.gather_projection(op, value, project)
    half = value.sum(1, keepdim=True) + 8
    assert torch.equal(result, torch.cat([half, half + 8], dim=1))
    assert issued == ([4, 4, 2, 6, 2, 3] if tile else [14, 7])
    assert sorted(finished) == list(range(len(issued)))
    assert tp._sequence == 1 and tp._channels is None


@pytest.mark.parametrize("fault", ["shape", "dtype", "channels", "tile", "callback"])
def test_channel_mismatch_retires_the_agreed_group(monkeypatch, fault):
    tp = _group()
    op = ChannelProjection(
        "down", (4, 4), torch.bfloat16, tile_rows=2, output_channels=2
    )
    send = Mock(return_value=Mock())
    monkeypatch.setattr(hccl.dist, "all_gather_into_tensor", send)
    value = torch.zeros(op.shape, dtype=op.dtype)
    actual = op
    if fault == "shape":
        value = value[:2]
    elif fault == "dtype":
        value = value.float()
    elif fault == "channels":
        actual = replace(op, output_channels=1)
    elif fault == "tile":
        actual = replace(op, tile_rows=0)
    with pytest.raises(RuntimeError), tp.planned_channels([op]):
        tp.gather_projection(actual, value, lambda x: x)
    assert send.call_count == (2 if fault == "callback" else 0)
    assert tp._failed and tp._channels is None


def test_channel_shape_and_row_metadata_are_distinct():
    tp = _group()
    op = ChannelProjection(
        "down", (4, 4), torch.bfloat16, tile_rows=2, output_channels=2
    )
    with tp.planned_channels([op]):
        tp._channels.consume(op)
    peer = iter(call.args[0] for call in tp._agree.call_args_list)
    other = _group()
    other._agree.side_effect = lambda x: torch.equal(x, next(peer))
    with (
        pytest.raises(RuntimeError, match="channel plan"),
        other.planned_channels([replace(op, output_channels=1)]),
    ):
        pytest.fail("preflight accepted a different output width")


def test_irregular_length_keeps_one_contraction():
    tp = _group()
    module = ColumnParallelLinear(torch.nn.Linear(12, 3, bias=True))
    gather = GatheredColumnLinear(module, tp, "down")
    assert gather.operation(4096).tile_rows > 0
    assert gather.operation(4097).tile_rows == 0
    expansion = GatheredColumnLinear(
        ColumnParallelLinear(torch.nn.Linear(4, 3)), tp, "o"
    )
    assert expansion.operation(4096).tile_rows == 0
    assert expansion.operation(8193).tile_rows > 0
    x = torch.ones(12, 12)
    torch.testing.assert_close(
        gather._short_contraction(x),
        torch.nn.functional.linear(x, module.weight, module.bias),
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_short_projection_preserves_native_column_positions(monkeypatch, rank):
    tp = _group()
    tp.rank = rank
    layer = ColumnParallelLinear(torch.nn.Linear(12, 3))
    gather = GatheredColumnLinear(layer, tp, "down")
    # Model a kernel where equal columns round differently at the right edge.
    full = torch.arange(24).reshape(4, 6).float()

    def linear(x, weight, bias):
        assert weight.shape == (6, 12) and bias.shape == (6,)
        return full

    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    y = gather._short_contraction(torch.ones(4, 12))
    assert torch.equal(y, full.chunk(2, dim=-1)[rank])


def test_single_tile_uses_full_width_without_widening_each_tile(monkeypatch):
    tp = _group()
    layer = ColumnParallelLinear(torch.nn.Linear(12, 3))
    gather = GatheredColumnLinear(layer, tp, "down")
    observed = []

    def run(op, x, project):
        observed.append((op.tile_rows, project))
        return x

    monkeypatch.setattr(tp, "gather_projection", run)
    for length in (2047, 2048, 2049, 4096):
        gather(torch.zeros((length, 6)))
    assert observed == [
        (0, gather._short_contraction),
        (0, gather._short_contraction),
        (0, layer),
        (2048, layer),
    ]


@pytest.mark.parametrize("failure", ["skip", "order", "sum", "tile", "empty", "width"])
def test_failed_plan_cannot_be_reused(failure):
    tp = _group()
    op = ChannelProjection("layer0.out", (7, 2), torch.bfloat16, 1)
    ops = [op]
    if failure == "empty":
        ops = []
    if failure == "tile":
        ops = [replace(op, tile_rows=5)]
    if failure == "width":
        ops = [replace(op, output_channels=-1)]
    with pytest.raises(RuntimeError), tp.planned_channels(ops):
        if failure == "order":
            tp.gather_projection(
                replace(op, tag="layer1.out"), torch.zeros(7, 2), lambda x: x
            )
        if failure == "sum":
            tp.all_reduce_sum(torch.ones(1), tag="wrong")
    with pytest.raises(RuntimeError), tp.planned_channels([op]):
        pytest.fail("retired group re-entered")
    assert tp._channels is None and tp._failed
