"""Rank-local dense projections. Group creation and ownership stay with the caller."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import nn

from ....distributed.channel_gather import ChannelProjection, tile_sizes
from ..models.branch_lora import BranchLinear, Route, adapted


class TPGroup(Protocol):
    """Only the logical TP group participates. The sum may return fresh storage."""

    @property
    def rank(self) -> int: ...

    @property
    def size(self) -> int: ...

    def all_reduce_sum(self, value: torch.Tensor, *, tag: str) -> torch.Tensor: ...


class ColumnParallelLinear(nn.Module):
    """A complete input row produces only this rank's output channels."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


_TP4_SIZE = 4
_CHANNEL_TILE = 2048
# A contraction just beyond one tile can still use the small-matrix
# reduction. Keep native output positions until 1.5 tiles (3,072 rows).
_NATIVE_ROWS = 3 * _CHANNEL_TILE // 2


@runtime_checkable
class ChannelGroup(Protocol):
    def planned_channels(
        self, operations: Iterable[ChannelProjection]
    ) -> AbstractContextManager[None]: ...

    def gather_projection(
        self,
        operation: ChannelProjection,
        value: torch.Tensor,
        project: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor: ...


class GatheredColumnLinear(nn.Module):
    """Shard outputs when a split inner product changes native BF16 rounding.

    The input and output of this projection are both distributed by channel.
    Materialize input rows, compute disjoint outputs (including local bias
    and adapter), then reassemble them for the replicated residual stream.
    """

    def __init__(self, projection: nn.Module, group: TPGroup, tag: str) -> None:
        super().__init__()
        self.projection = projection
        self.group = group
        self.tag = tag
        self.channels = group if isinstance(group, ChannelGroup) else None

    def _column(self) -> ColumnParallelLinear:
        layer = self.projection
        if isinstance(layer, BranchLinear):
            layer = layer.base
        if not isinstance(layer, ColumnParallelLinear):
            raise RuntimeError("unexpected channel projection")
        return layer

    @property
    def _contraction_tile(self) -> int:
        return _CHANNEL_TILE * (self.group.size // 2)

    def _wide_projection(self, x: torch.Tensor) -> torch.Tensor:
        # The output width and position within a tile can change the
        # reduction order. Restore native width on short rows and the
        # two-way width on irregular TP4 rows without loading peer weights.
        layer = self._column()
        copies = self.group.size if x.shape[0] < _NATIVE_ROWS else 2
        weight = torch.cat((layer.weight,) * copies)
        bias = torch.cat((layer.bias,) * copies) if layer.bias is not None else None
        start = (self.group.rank % copies) * layer.out_features
        full = F.linear(x, weight, bias)
        y = full.narrow(-1, start, layer.out_features).contiguous()
        if isinstance(self.projection, BranchLinear):
            return adapted(x, [self.projection], [y])[0]
        return y

    def _routed_expansion(self, x: torch.Tensor) -> torch.Tensor:
        # LoRA row indices refer to the whole batch. Tile only the base
        # projection and apply the adapter once in its original coordinates.
        layer = self._column()
        sizes = tile_sizes(x.shape[0], _CHANNEL_TILE)
        y = torch.cat([layer(tile) for tile in torch.split(x, sizes)])
        if isinstance(self.projection, BranchLinear):
            return adapted(x, [self.projection], [y])[0]
        return y

    def operation(self, tokens: int) -> ChannelProjection:
        layer = self._column()
        # Adapter offsets refer to the complete batch, including forks.
        routed = isinstance(self.projection, BranchLinear) and bool(
            self.projection.route.rows or self.projection.route.forks
        )
        contraction = layer.in_features > self.group.size * layer.out_features
        # A small split of an expanding projection can change rounding. A
        # wider contraction also needs identical row counts across tiles.
        # The other path can merge the short tail into the preceding tile.
        minimum = 2 if contraction else 4
        # Halving each output shard from TP2 to TP4 also halves the
        # output area per tile. Double the contraction's row count to
        # avoid the small-matrix reduction order on Ascend.
        unit = self._contraction_tile if contraction else _CHANNEL_TILE
        tile = (
            unit
            if not routed
            and (not contraction or tokens % unit == 0)
            and minimum * unit <= tokens <= 32 * unit
            else 0
        )
        return ChannelProjection(
            self.tag,
            (tokens, layer.in_features // self.group.size),
            torch.bfloat16,
            tile_rows=tile,
            output_channels=layer.out_features,
        )

    def _gather(self, x: torch.Tensor, phase: str) -> torch.Tensor:
        # The checked SUM protocol also implements a gather when channel
        # ranges are disjoint. Each element has exactly one nonzero source.
        width = x.shape[-1]
        shape = (*x.shape[:-1], self.group.size * width)
        parts = x.new_zeros(shape, dtype=torch.float32)
        parts.narrow(-1, self.group.rank * width, width).copy_(x)
        full = self.group.all_reduce_sum(parts, tag=f"{self.tag}.{phase}")
        return full.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channels is not None:
            op = self.operation(x.shape[0])
            # Decide on the original logical shape. A tile from a longer
            # request must keep the local width for the whole pipeline.
            project: Callable[[torch.Tensor], torch.Tensor] = self.projection
            rows, width = op.shape
            if width > op.output_channels:
                unit = self._contraction_tile
                irregular = (
                    self.group.size == _TP4_SIZE
                    and rows < 2 * unit
                    and rows % unit != 0
                )
                if rows < _NATIVE_ROWS or irregular:
                    project = self._wide_projection
            elif self.group.size == _TP4_SIZE:
                # Small attention outputs can also select a different
                # reduction when their width falls to a quarter.
                if rows <= _CHANNEL_TILE // 2:
                    project = self._wide_projection
                elif not op.tile_rows and rows >= 4 * _CHANNEL_TILE:
                    project = self._routed_expansion
            return self.channels.gather_projection(op, x, project)
        local = self.projection(self._gather(x, "input"))
        return self._gather(local, "output")


def _wide_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Older torch releases do not expose the out_dtype overload.
    mm: Any = torch.mm
    partial: torch.Tensor = mm(
        x.reshape(-1, x.shape[-1]), weight.t(), out_dtype=torch.float32
    )
    if partial.dtype != torch.float32:
        raise RuntimeError("row projection did not produce FP32 partials")
    return partial.reshape(*x.shape[:-1], weight.shape[0])


def supports_wide_mm(device: torch.device) -> bool:
    """Probe once in a worker, before a request can enter a collective."""
    if device.type == "cpu":
        return False
    probe = torch.ones((16, 16), dtype=torch.bfloat16, device=device)
    try:
        _wide_mm(probe, probe)
    except (TypeError, NotImplementedError):
        return False
    return True


class RowParallelLinear(nn.Module):
    """A slice of the input channels produces a contribution to every output."""

    def __init__(self, base: nn.Linear, group: TPGroup, tag: str) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.group = group
        self.tag = tag
        self.fp32_sum = False
        self.wide_mm = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp32_sum:
            # Rounding each partial to BF16 before a cancellation can erase
            # the full product. Round only after SUM and the single bias add.
            with torch.autocast(x.device.type, enabled=False):
                partial = (
                    _wide_mm(x, self.weight)
                    if self.wide_mm
                    else F.linear(x.float(), self.weight.float())
                )
                full = self.group.all_reduce_sum(partial, tag=self.tag)
                if self.bias is not None:
                    full = full + self.bias.float()
                return full.to(x.dtype)
        partial = F.linear(x, self.weight)
        full = self.group.all_reduce_sum(partial, tag=self.tag)
        return full if self.bias is None else full + self.bias.to(full.dtype)


class _DynamicLinear(BranchLinear):
    """Use the dynamic path even when autocast is enabled for the base matmul."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The native static adapter kernel expects complete inputs on every rank.
        if self.route.static is not None:
            raise ValueError("parallel adapters require dynamic routes")
        return self.adapt(x, self.base(x))

    def adapt(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Native packed projections also invoke adapt directly, bypassing forward.
        if self.route.static is not None:
            raise ValueError("parallel adapters require dynamic routes")
        if not self.route.rows and not self.route.forks:
            return y
        with torch.autocast(x.device.type, enabled=False):
            return self._apply_factors(x, y)

    def _apply_factors(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return super().adapt(x, y)


class RoutedColumnLinear(_DynamicLinear):
    """A is replicated. The local rows of B produce the local output channels."""

    def __init__(self, base: ColumnParallelLinear, route: Route, layer: int) -> None:
        super().__init__(base, route, layer)


class RoutedRowLinear(_DynamicLinear):
    """Every rank must receive identical logical rows in the same order."""

    base: RowParallelLinear

    def __init__(self, base: RowParallelLinear, route: Route, layer: int) -> None:
        super().__init__(base, route, layer)

    def _apply_factors(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        route = self.route
        dim = x.dim() - 2
        if x.shape[dim] != route.total:
            raise RuntimeError("stale branch route")
        for name in sorted(route.names()):
            rows = route.at(name, self.layer)
            factors = self.factors.get(name)
            if factors is None or rows is None or not rows.numel():
                continue
            a, b, scale = factors
            selected = x.index_select(dim, rows)
            partial = F.linear(selected.to(a.dtype), a)
            z = self.base.group.all_reduce_sum(
                partial, tag=f"{self.base.tag}.lora.{name}"
            )
            delta = (F.linear(z, b) * scale).to(y.dtype)
            y = y.index_add(dim, rows, delta)
        return y
