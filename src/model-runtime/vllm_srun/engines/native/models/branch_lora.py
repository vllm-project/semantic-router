"""Branch LoRA: adapters that a branched forward routes to some of its packed rows only.

A state-once forward packs states and the question blocks branched from
them in one row (``branch.py``). An extension package adapts the rows of its
own question blocks only, so the states and every other block read the
backbone as if no adapter were loaded; a forked package also adapts its
states' rows from a layer up (``Route.forks``). ``BranchLinear`` computes,
in eval mode, what the packages' ``MultiBranchLoRALinear`` computes:

    y = base(x)
    y = y.index_add(0, rows, ((x[rows].float() @ A.T) @ B.T * alpha / r).to(y.dtype))

for each adapter the forward routes, whose rows are disjoint from every
other adapter's: every other row is ``base(x)`` bit for bit, and with no
adapter routed it returns ``base(x)`` itself. Factors stay FP32 whatever the
backbone holds, and are plain tensors, not parameters, as the gated
adapters' are: the backbone's parameter count, dtype casts and checkpoint
layout are the base's.
"""

from __future__ import annotations

import contextlib
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from ....plugins.base import BranchAdapterSpec

LAYER = re.compile(r"layers\.(\d+)\.")

# The rows a static layout lists for an adapter come in tiles of this many (``accel/triton_lora.py``).
TILE = 32


@dataclass(frozen=True)
class StaticRoutes:
    """The rows each adapter of a static layout acts on, in tensors whose sizes its shape fixes: a run of ``sizes``
    listed rows for each of ``names`` (a multiple of ``TILE``; -1: none), and each tile's adapter by its number in
    the stacked factors."""

    names: tuple[str, ...]
    sizes: tuple[int, ...]
    rows: torch.Tensor
    slots: torch.Tensor


class Route(threading.local):
    """The packed rows each branch adapter acts on in the current thread's forward."""

    def __init__(self) -> None:
        self.rows: dict[str, torch.Tensor] = {}
        self.forks: dict[str, tuple[torch.Tensor, int]] = {}
        self.total = 0
        self.static: StaticRoutes | None = None

    @contextlib.contextmanager
    def fixed(self, static: StaticRoutes) -> Iterator[None]:
        """Route a static layout's rows (``static_segments.py``)."""
        saved, self.static = self.static, static if static.names else None
        try:
            yield
        finally:
            self.static = saved

    @contextlib.contextmanager
    def on(
        self,
        rows: Mapping[str, torch.Tensor],
        total: int,
        forks: Mapping[str, tuple[torch.Tensor, int]] | None = None,
    ) -> Iterator[None]:
        """Route ``rows`` (and ``forks``: an adapter's rows from a layer index up) for a row of ``total`` tokens."""
        saved = (self.rows, self.forks, self.total)
        self.rows = {name: r for name, r in rows.items() if r.numel()}
        self.forks = dict(forks or {})
        self.total = int(total)
        try:
            yield
        finally:
            self.rows, self.forks, self.total = saved

    def after(self, base: int) -> contextlib.AbstractContextManager[None]:
        """The routes in force without the states' first ``base`` rows, for a pass over the block rows alone
        (``recurrence.py``). An adapter's own rows are block rows; a fork adds only its states' to them.
        """
        rows = {name: r - base for name, r in self.rows.items()}
        return self.on(rows, self.total - base)

    def names(self) -> list[str]:
        return [*self.rows, *(name for name in self.forks if name not in self.rows)]

    def at(self, name: str, layer: int) -> torch.Tensor | None:
        """The rows adapter ``name`` acts on in layer ``layer``."""
        fork = self.forks.get(name)
        if fork is not None and layer >= fork[1]:
            return fork[0]
        return self.rows.get(name)


class BranchLinear(nn.Module):
    """A Linear (or a quantized one) with branch LoRA adapters (``BranchAdapterSpec``)."""

    adapts = True

    def __init__(self, base: nn.Module, route: Route, layer: int):
        super().__init__()
        self.base = base
        self.route = route
        self.layer = layer
        # name -> (A [r, in], B [out, r], scaling); FP32 plain tensors.
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        # Every adapter of the model, in the order a static layout's factors are stacked.
        self.order: tuple[str, ...] = ()
        # The factors of the projections that read one input with this one, stacked for a static layout.
        self.shared: dict[tuple[int, ...], SharedFactors] = {}

    @property
    def in_features(self) -> int:
        return int(cast(Any, self.base).in_features)

    @property
    def out_features(self) -> int:
        return int(cast(Any, self.base).out_features)

    def add(self, name: str, a: torch.Tensor, b: torch.Tensor, scaling: float) -> None:
        self.factors[name] = (a.float(), b.float(), float(scaling))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return adapted(x, [self], [self.base(x)])[0]

    def adapt(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The base's product ``y`` of ``x``, plus each routed adapter's at its rows."""
        route = self.route
        if not route.rows and not route.forks:
            return y
        dim = x.dim() - 2
        if x.shape[dim] != route.total:
            raise RuntimeError(
                f"stale branch route: {route.total} tokens routed, the input has {x.shape[dim]}"
            )
        for name in route.names():
            factors = self.factors.get(name)
            rows = route.at(name, self.layer)
            if factors is None or rows is None or not rows.numel():
                continue
            a, b, scaling = factors
            # Rows of their own forward (``segments.py``) often run one adapter alone: no row to pick or put back.
            whole = rows.numel() == route.total
            selected = (x if whole else x.index_select(dim, rows)).to(a.dtype)
            delta = (F.linear(F.linear(selected, a), b) * scaling).to(y.dtype)
            y = y + delta if whole else y.index_add(dim, rows, delta)
        return y


@dataclass(frozen=True)
class SharedFactors:
    """The factors of projections that read one input: every adapter's A side by side (``[projections x rank, in]``),
    and per projection every adapter's B with its scaling (``[adapters, out, rank]``).
    """

    rank: int
    down: dict[str, torch.Tensor]
    up: list[torch.Tensor]

    @classmethod
    def of(
        cls, projections: Sequence[nn.Module], names: Sequence[str]
    ) -> SharedFactors:
        wrapped = [p for p in projections if isinstance(p, BranchLinear)]
        rank = max(a.shape[0] for p in wrapped for a, _, _ in p.factors.values())
        some = next(iter(wrapped[0].factors.values()))[0]
        down: dict[str, list[torch.Tensor]] = {name: [] for name in names}
        up = []
        for p in projections:
            size = cast(Any, p)
            wide = some.new_zeros((len(names), size.out_features, rank))
            for number, name in enumerate(names):
                a = some.new_zeros((rank, size.in_features))
                found = p.factors.get(name) if isinstance(p, BranchLinear) else None
                if found is not None:
                    factor, back, scaling = found
                    a[: len(factor)] = factor
                    wide[number, :, : back.shape[1]] = back * scaling
                down[name].append(a)
            up.append(wide)
        return cls(rank, {name: torch.cat(parts) for name, parts in down.items()}, up)

    def hold(self, projections: Sequence[nn.Module], names: Sequence[str]) -> None:
        """Let the projections read their factors here, so that they are in memory once."""
        for number, p in enumerate(projections):
            if not isinstance(p, BranchLinear):
                continue
            rows = slice(number * self.rank, (number + 1) * self.rank)
            for slot, name in enumerate(names):
                if name in p.factors:
                    p.factors[name] = (
                        self.down[name][rows],
                        self.up[number][slot],
                        1.0,
                    )


def adapted(
    x: torch.Tensor, projections: Sequence[nn.Module], plain: Sequence[torch.Tensor]
) -> list[torch.Tensor]:
    """The products ``plain`` of one input ``x``, each with the updates of the adapters that are routed.

    A static layout's updates share what the projections have in common: the rows are picked and widened once and
    the A factors multiply in one product (``accel/triton_lora.py``). Its products are written in place.
    """
    first = next(p for p in projections if isinstance(p, BranchLinear))
    routes = first.route.static
    if routes is None:
        return [
            p.adapt(x, y) if isinstance(p, BranchLinear) else y
            for p, y in zip(projections, plain, strict=True)
        ]
    group = tuple(id(p) for p in projections)
    shared = first.shared.get(group)
    if shared is None:
        names = first.order
        shared = first.shared[group] = SharedFactors.of(projections, names)
        shared.hold(projections, names)
    rows = x.reshape(-1, x.shape[-1])
    fused = _fused_updates(rows, plain)
    taken = _take(rows, routes.rows, fused)
    parts = [
        F.linear(part, shared.down[name])
        for name, part in zip(
            routes.names, torch.split(taken, list(routes.sizes)), strict=True
        )
    ]
    inner = parts[0] if len(parts) == 1 else torch.cat(parts)
    out = []
    for number, (y, up) in enumerate(zip(plain, shared.up, strict=True)):
        h = inner[:, number * shared.rank : (number + 1) * shared.rank]
        flat = y.reshape(-1, y.shape[-1])
        _add(flat, h, up, routes, fused)
        out.append(flat.view(y.shape))
    return out


def _fused_updates(rows: torch.Tensor, plain: Sequence[torch.Tensor]) -> bool:
    """Whether the updates run as Triton kernels: BF16 rows on a GPU that has them."""
    if not rows.is_cuda or any(y.dtype != torch.bfloat16 for y in (rows, *plain)):
        return False
    try:
        from ....accel import triton_lora  # noqa: F401
    except ImportError:
        return False
    return True


def _take(rows: torch.Tensor, listed: torch.Tensor, fused: bool) -> torch.Tensor:
    if fused:
        from ....accel.triton_lora import take_rows

        return take_rows(rows, listed)
    picked = rows.index_select(0, listed.clamp(min=0)).float()
    return picked * (listed >= 0)[:, None]


def _add(
    y: torch.Tensor,
    h: torch.Tensor,
    up: torch.Tensor,
    routes: StaticRoutes,
    fused: bool,
) -> None:
    if fused:
        from ....accel.triton_lora import add_update

        add_update(y, h, up, routes.rows, routes.slots)
        return
    factors = up.index_select(0, routes.slots).repeat_interleave(TILE, dim=0)
    update = torch.einsum("lr,lor->lo", h, factors).to(y.dtype)
    update = update * (routes.rows >= 0)[:, None].to(y.dtype)
    y.index_add_(0, routes.rows.clamp(min=0), update)


def attach_branch(
    backbone: nn.Module,
    adapters: Mapping[str, BranchAdapterSpec],
    route: Route,
    device: torch.device,
) -> dict[str, int]:
    """Wrap every Linear an adapter names and load its factors onto ``device``; returns modules per adapter."""
    from safetensors.torch import load_file

    counts = {}
    for name, spec in adapters.items():
        tensors = load_file(str(Path(spec.weight_file)))
        modules: set[str] = set()
        for key in tensors:
            if not key.startswith(spec.prefix) or not key.endswith(
                (".lora_a", ".lora_b")
            ):
                raise ValueError(
                    f"branch adapter {name}: {key} is not a {spec.prefix}<module>.lora_a / .lora_b factor"
                )
            modules.add(key[len(spec.prefix) :].rsplit(".", 1)[0])
        if len(tensors) != 2 * len(modules):
            raise ValueError(f"branch adapter {name}: unpaired A / B factors")
        for module in sorted(modules):
            found = LAYER.match(module)
            if found is None:
                raise ValueError(
                    f"branch adapter {name}: {module} is not in a decoder layer"
                )
            parent_path, _, attr = module.rpartition(".")
            parent = backbone.get_submodule(parent_path)
            layer = getattr(parent, attr)
            if not isinstance(layer, BranchLinear):
                if not hasattr(layer, "in_features") or not hasattr(
                    layer, "out_features"
                ):
                    raise ValueError(
                        f"branch adapter {name}: {module} is not a Linear layer"
                    )
                layer = BranchLinear(layer, route, int(found.group(1)))
                layer.order = tuple(sorted(adapters))
                setattr(parent, attr, layer)
            a = tensors[f"{spec.prefix}{module}.lora_a"]
            b = tensors[f"{spec.prefix}{module}.lora_b"]
            if a.shape != (spec.rank, layer.in_features) or b.shape != (
                layer.out_features,
                spec.rank,
            ):
                raise ValueError(
                    f"branch adapter {name}: factor shapes do not fit {module}"
                )
            layer.add(name, a.to(device), b.to(device), spec.alpha / spec.rank)
        counts[name] = len(modules)
    return counts
