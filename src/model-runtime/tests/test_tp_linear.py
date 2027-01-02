"""Exercise local projections and routed reductions with hand-checkable inputs."""

import pytest
import torch
from torch import nn
from vllm_srun.engines.native.models.branch_lora import BranchLinear, Route
from vllm_srun.engines.native.parallel.linear import (
    ColumnParallelLinear,
    RoutedColumnLinear,
    RoutedRowLinear,
    RowParallelLinear,
)

from .tp_simulation import simulate


def _linear(weight, bias=None):
    out, width = weight.shape
    base = nn.Linear(width, out, bias=bias is not None, dtype=weight.dtype)
    base.weight = nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        base.bias = nn.Parameter(bias, requires_grad=False)
    return base


def test_column_keeps_gate_and_up_for_the_same_channels():
    # Full weight is [gate0, gate1, up0, up1]. Each rank owns one pair.
    weight = torch.tensor([[2.0], [3.0], [5.0], [7.0]])
    bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
    x = torch.tensor([[1.0], [2.0]])

    def run(group):
        pair = [group.rank, group.rank + group.size]
        base = ColumnParallelLinear(_linear(weight[pair], bias[pair]))
        route = Route()
        layer = BranchLinear(base, route, 0)
        layer.add("extra", torch.ones(1, 1), weight[pair], 0.5)
        with route.on({"extra": torch.tensor([1])}, 2):
            gate, up = layer(x).chunk(2, dim=-1)
        assert group.calls == []
        return gate * up

    result = torch.cat(simulate(2, run), dim=-1)
    # Only the second row sees the extra half of its projection.
    assert torch.equal(result, x.new_tensor([[3 * 8, 5 * 11], [7 * 18, 11 * 25]]))


def test_row_sums_before_bias_and_routes_only_selected_rows():
    weight = torch.tensor([[1.0, 10.0, 100.0, 1000.0]])
    x = torch.tensor([[2.0, 3.0, 5.0, 7.0], [0.0, 0.0, 5.0, 7.0]])

    def run(group):
        local = x.chunk(2, dim=-1)[group.rank]
        base = _linear(weight.chunk(2, dim=-1)[group.rank], torch.tensor([4.0]))
        row = RowParallelLinear(base, group, "down")
        route = Route()
        layer = RoutedRowLinear(row, route, 0)
        layer.add("extra", torch.tensor([[1.0, 2.0]]), torch.tensor([[4.0]]), 0.5)
        with route.on({"extra": torch.tensor([1])}, 2):
            routed = layer(local)
        with route.on({"extra": torch.empty(0, dtype=torch.long)}, 2):
            plain = layer(local)
        assert group.calls == ["down", "down.lora.extra", "down"]
        return plain, routed

    for plain, routed in simulate(2, run):
        assert torch.equal(plain, torch.tensor([[7536.0], [7504.0]]))
        # The entire low-rank contribution (5 + 2*7) * 4/2 comes from rank 1.
        assert torch.equal(routed, torch.tensor([[7536.0], [7542.0]]))


def test_row_and_adapter_keep_the_residual_until_after_sum():
    # The +1 disappears if either partial is rounded to BF16 before SUM.
    weight = torch.tensor([[1024, 1, -1024, 0]], dtype=torch.bfloat16)

    def run(group):
        local = weight.chunk(2, dim=-1)[group.rank]
        row = RowParallelLinear(_linear(local), group, "down")
        row.fp32_sum = True
        route = Route()
        layer = RoutedRowLinear(row, route, 0)
        layer.add("extra", local.float(), torch.ones(1, 1), 1.0)
        with route.on({"extra": torch.tensor([1])}, 2):
            result = layer(weight.new_ones(2, 2))
        assert group.calls == ["down", "down.lora.extra"]
        return result

    for result in simulate(2, run):
        assert result.dtype == torch.bfloat16
        assert torch.equal(result, weight.new_tensor([[1], [2]]))


def test_fp64_row_and_adapter_match_full_width_formula():
    # Isolate the sharding math with exact dyadic inputs. Neither the native
    # reference nor a deployed TP model participates in this diagnostic.
    weight = torch.tensor([[2**25, 1, -(2**25), 0]], dtype=torch.float64)
    x = weight.new_tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    a = weight.new_tensor([[2**25, 1, -(2**25), 0], [1, 2, 3, 4]])
    b = weight.new_tensor([[2, 0.5]])
    expected = x @ weight.T
    expected[1:] += (x[1:] @ a.T) @ b.T
    assert torch.equal(expected, weight.new_tensor([[1], [8]]))

    def run(group):
        cols = slice(2 * group.rank, 2 * (group.rank + 1))
        row = RowParallelLinear(_linear(weight[:, cols]), group, "down")
        route = Route()
        layer = RoutedRowLinear(row, route, 0)
        # The ordinary adapter loader always stores FP32 factors.
        layer.factors["extra"] = (a[:, cols], b, 1.0)
        with route.on({"extra": torch.tensor([1])}, 2):
            result = layer(x[:, cols])
        assert group.calls == ["down", "down.lora.extra"]
        return result

    for result in simulate(2, run):
        assert result.dtype == torch.float64
        assert torch.equal(result, expected)


@pytest.mark.parametrize("autocast", [False, True])
def test_low_rank_sum_keeps_fp32_and_uses_agreed_order(autocast):
    def run(group):
        reduce = group.all_reduce_sum

        def check_sum(value, *, tag):
            if tag == "out":
                assert value.dtype == torch.bfloat16
            else:
                # Only the selected row's low-rank value should cross the group.
                assert value.numel() == 1 and value.dtype == torch.float32
            return reduce(value, tag=tag)

        group.all_reduce_sum = check_sum
        # With autocast, the FP32 bias must not widen the reduced BF16 output.
        dtype = torch.float32 if autocast else torch.bfloat16
        x = torch.tensor([[[1.0], [2.0], [3.0]]], dtype=dtype)
        base = _linear(x.new_zeros(2, 1), x.new_tensor([1.0, 2.0]))
        route = Route()
        layer = RoutedRowLinear(RowParallelLinear(base, group, "out"), route, 1)
        # BF16 would round 257 to 256 and erase the entire update to row 0.
        a = torch.tensor([[257.0 if group.rank == 0 else -256.0]])
        layer.add("z", a, torch.tensor([[1.0], [-2.0]]), 0.5)
        layer.add("a", a, torch.tensor([[2.0], [4.0]]), 0.5)
        rows = {"z": torch.tensor([2]), "a": torch.tensor([0])}
        if group.rank:
            rows = dict(reversed(rows.items()))
        with (
            torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
            route.on(rows, 3),
        ):
            result = layer(x)
        assert group.calls == ["out", "out.lora.a", "out.lora.z"]
        return result

    expected = torch.tensor(
        [[[2.0, 4.0], [1.0, 2.0], [2.5, -1.0]]], dtype=torch.bfloat16
    )
    for result in simulate(2, run):
        assert result.dtype == expected.dtype
        assert torch.equal(result, expected)


def test_column_adapter_preserves_both_fp32_products_under_autocast():
    def run(group):
        base = _linear(torch.tensor([[2.0, 3.0]]), torch.tensor([4.0]))
        route = Route()
        layer = RoutedColumnLinear(ColumnParallelLinear(base), route, 0)
        # Each product has a 257 - 256 cancellation that BF16 would lose.
        a = torch.tensor([[257.0, -256.0], [1.0, 0.0], [1.0, 0.0]])
        b = torch.tensor([[1.0 + group.rank, 257.0, -256.0]])
        layer.add("extra", a, b, 1.0)
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            route.on({"extra": torch.tensor([1])}, 2),
        ):
            output = layer(torch.ones(2, 2))
        assert output.dtype == torch.bfloat16
        assert group.calls == []
        return output

    result = torch.cat(simulate(2, run), dim=-1)
    assert torch.equal(result, result.new_tensor([[9, 9], [11, 12]]))


def test_stale_route_is_rejected_before_adapter_reduction():
    def run(group):
        base = RowParallelLinear(_linear(torch.ones(1, 1)), group, "down")
        route = Route()
        layer = RoutedRowLinear(base, route, 0)
        layer.add("extra", torch.ones(1, 1), torch.ones(1, 1), 1.0)
        with route.on({"extra": torch.tensor([0])}, 2), pytest.raises(RuntimeError):
            layer.adapt(torch.ones(1, 1), torch.zeros(1, 1))
        assert group.calls == []

    simulate(2, run)
