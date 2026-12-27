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
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from ....plugins.base import BranchAdapterSpec

LAYER = re.compile(r"layers\.(\d+)\.")


class Route(threading.local):
    """The packed rows each branch adapter acts on in the current thread's forward."""

    def __init__(self) -> None:
        self.rows: dict[str, torch.Tensor] = {}
        self.forks: dict[str, tuple[torch.Tensor, int]] = {}
        self.total = 0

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

    def __init__(self, base: nn.Module, route: Route, layer: int):
        super().__init__()
        self.base = base
        self.route = route
        self.layer = layer
        # name -> (A [r, in], B [out, r], scaling); FP32 plain tensors.
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}

    @property
    def in_features(self) -> int:
        return int(cast(Any, self.base).in_features)

    @property
    def out_features(self) -> int:
        return int(cast(Any, self.base).out_features)

    def add(self, name: str, a: torch.Tensor, b: torch.Tensor, scaling: float) -> None:
        self.factors[name] = (a.float(), b.float(), float(scaling))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapt(x, self.base(x))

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
