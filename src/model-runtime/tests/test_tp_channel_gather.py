"""The channel protocol moves activations and completed outputs, never partial dots."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from vllm_srun.distributed import hccl
from vllm_srun.distributed.channel_gather import ChannelProjection
from vllm_srun.engines.native.models.branch_lora import Route
from vllm_srun.engines.native.parallel.linear import (
    ColumnParallelLinear,
    GatheredColumnLinear,
    RoutedColumnLinear,
)


def _group(size=2):
    tp = object.__new__(hccl.HCCLTPGroup)
    tp.rank = 0
    tp.size = size
    tp._backend = "HCCL"
    tp._group = object()
    tp._sequence = 0
    tp._device = torch.device("cpu")
    tp._agree = Mock(return_value=True)
    return tp


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("tile", [0, 2])
def test_projection_waits_for_each_rank_and_places_columns_in_order(
    monkeypatch, size, tile
):
    tp = _group(size)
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
            out.copy_(torch.cat([part + 8 * rank for rank in range(size)]))

        return Mock(wait=wait)

    monkeypatch.setattr(hccl.dist, "all_gather_into_tensor", gather)
    value = torch.arange(14, dtype=torch.bfloat16).reshape(7, 2)

    def project(x):
        assert x.shape[1] == size * 2
        for rank, part in enumerate(x.chunk(size, dim=1)):
            assert torch.equal(part, x[:, :2] + 8 * rank)
        return x[:, 1:2] + x[:, -2:-1]

    with torch.inference_mode(), tp.planned_channels([op]):
        result = tp.gather_projection(op, value, project)
    first = value.sum(1, keepdim=True) + 8 * (size - 1)
    assert torch.equal(result, torch.cat([first + 8 * i for i in range(size)], dim=1))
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
        gather._wide_projection(x),
        torch.nn.functional.linear(x, module.weight, module.bias),
    )


@pytest.mark.parametrize("size, rank", [(2, 0), (2, 1), (4, 1), (4, 3)])
def test_short_projection_preserves_native_column_positions(monkeypatch, size, rank):
    tp = _group(size)
    tp.rank = rank
    layer = ColumnParallelLinear(torch.nn.Linear(12, 3))
    gather = GatheredColumnLinear(layer, tp, "down")
    # Model a kernel where equal columns round differently at the right edge.
    width = size * 3
    full = torch.arange(4 * width).reshape(4, width).float()

    def linear(x, weight, bias):
        assert weight.shape == (width, 12) and bias.shape == (width,)
        return full

    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    y = gather._wide_projection(torch.ones(4, 12))
    assert torch.equal(y, full.chunk(size, dim=-1)[rank])


def test_single_tile_uses_full_width_without_widening_each_tile(monkeypatch):
    tp = _group()
    layer = ColumnParallelLinear(torch.nn.Linear(12, 3))
    gather = GatheredColumnLinear(layer, tp, "down")
    observed = []

    def run(op, x, project):
        observed.append((op.tile_rows, project))
        return x

    monkeypatch.setattr(tp, "gather_projection", run)
    for length in (2047, 2048, 2049, 3071, 3072, 4096):
        gather(torch.zeros((length, 6)))
    assert observed == [
        (0, gather._wide_projection),
        (0, gather._wide_projection),
        (0, gather._wide_projection),
        (0, gather._wide_projection),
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


def test_four_rank_contraction_uses_complete_tiles(monkeypatch):
    tp = _group(4)
    layer = ColumnParallelLinear(torch.nn.Linear(16, 3))
    gather = GatheredColumnLinear(layer, tp, "down")
    observed = []

    def run(op, x, project):
        observed.append((op.tile_rows, project))
        return x

    monkeypatch.setattr(tp, "gather_projection", run)
    for length in (2048, 3072, 4096, 4097, 8192, 8193):
        gather(torch.zeros((length, 4)))
    assert observed == [
        (0, gather._wide_projection),
        (0, gather._wide_projection),
        (0, layer),
        (0, gather._wide_projection),
        (4096, layer),
        (0, layer),
    ]
    tp.rank = 3
    x = torch.ones(4097, 16)
    torch.testing.assert_close(gather._wide_projection(x), layer(x))


@pytest.mark.parametrize("rows, copies", [(2049, 4), (3071, 4), (3072, 2), (4097, 2)])
def test_tp4_width_and_rank_position_follow_the_logical_rows(monkeypatch, rows, copies):
    tp = _group(4)
    tp.rank = 2
    layer = ColumnParallelLinear(torch.nn.Linear(16, 3))
    gather = GatheredColumnLinear(layer, tp, "down")

    def linear(x, weight, bias):
        assert weight.shape == (3 * copies, 16)
        return torch.arange(3 * copies).expand(rows, -1)

    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    y = gather._wide_projection(torch.ones(rows, 16))
    start = 6 if copies == 4 else 0
    assert torch.equal(y, torch.arange(start, start + 3).expand(rows, -1))


@pytest.mark.parametrize("size", [2, 4])
def test_only_short_tp4_attention_outputs_restore_native_width(monkeypatch, size):
    tp = _group(size)
    layer = ColumnParallelLinear(torch.nn.Linear(8, 5))
    gather = GatheredColumnLinear(layer, tp, "out")
    observed = []

    def run(op, x, project):
        observed.append(project)
        return x

    monkeypatch.setattr(tp, "gather_projection", run)
    for rows in (1024, 1025):
        gather(torch.ones(rows, 8 // size))
    assert observed == [gather._wide_projection if size == 4 else layer, layer]


@pytest.mark.parametrize("count", [855, 8193])
def test_four_rank_expansion_keeps_adapter_offsets(monkeypatch, count):
    tp = _group(4)
    tp.rank = 3
    route = Route()
    base = ColumnParallelLinear(torch.nn.Linear(8, 3))
    layer = RoutedColumnLinear(base, route, 0)
    layer.add("extra", torch.ones(1, 8), torch.ones(3, 1), 0.5)
    gather = GatheredColumnLinear(layer, tp, "out")
    x = torch.ones(count, 8)
    rows = torch.tensor([0, count // 4, count - 1])
    expected = base(x)
    expected[rows] += 4

    def run(op, local, project):
        assert op.tile_rows == 0
        return project(torch.cat([local] * tp.size, dim=1))

    monkeypatch.setattr(tp, "gather_projection", run)
    with route.on({"extra": rows}, count):
        torch.testing.assert_close(gather(x[:, :2]), expected)
