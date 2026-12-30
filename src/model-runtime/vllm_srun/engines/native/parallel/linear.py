"""Rank-local dense projections. Group creation and ownership stay with the caller."""

from __future__ import annotations

from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn

from ..models.branch_lora import BranchLinear, Route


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
        self.sum_dtype: torch.dtype | None = None
        self.wide_mm = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = self.sum_dtype
        if dtype is not None:
            # Rounding each partial to BF16 before a cancellation can erase
            # the full product. Round only after SUM and the single bias add.
            with torch.autocast(x.device.type, enabled=False):
                partial = (
                    _wide_mm(x, self.weight)
                    if self.wide_mm
                    else F.linear(x.to(dtype), self.weight.to(dtype))
                )
                full = self.group.all_reduce_sum(partial, tag=self.tag)
                if self.bias is not None:
                    full = full + self.bias.to(dtype)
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
            dtype = self.base.sum_dtype or a.dtype
            partial = F.linear(selected.to(dtype), a.to(dtype))
            z = self.base.group.all_reduce_sum(
                partial, tag=f"{self.base.tag}.lora.{name}"
            )
            delta = (F.linear(z, b.to(dtype)) * scale).to(y.dtype)
            y = y.index_add(dim, rows, delta)
        return y
