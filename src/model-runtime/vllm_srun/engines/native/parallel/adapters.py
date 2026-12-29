"""Branch LoRA factors follow the base projection's logical partition."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch

from .index import TensorInfo
from .layout import MATRIX_NDIM, BranchBinding, ModelLayout, Segment, Split, Weight


@dataclass(frozen=True, slots=True)
class BranchFactors:
    a: Weight
    b: Weight
    scale: float


def branch_factors(
    base: Weight,
    a: TensorInfo,
    b: TensorInfo,
    *,
    name: str,
    rank: int,
    alpha: float,
) -> BranchFactors:
    """Declare FP32 destinations for A[r, in] and B[out, r] of one projection.

    The caller identifies the pair and its unique destination stem. Only the
    factor sharing the sharded dimension follows the base's slice, including
    any replicated KV heads. The low-rank dimension stays whole.
    """
    if len(base.parts) != 1 or base.axis not in (0, 1):
        raise ValueError("expected a standalone branch projection")
    part = base.parts[0]
    shape = part.source.shape
    if (
        len(shape) != MATRIX_NDIM
        or min(shape) <= 0
        or part.start != 0
        or part.length not in (None, shape[base.axis])
        or part.split in (Split.OWNER, Split.QUERY_GATE)
    ):
        raise ValueError("unsupported branch projection layout")
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha):
        raise ValueError("invalid branch rank or scale")
    if (
        not name
        or (a.file, a.key) == (b.file, b.key)
        or a.shape != (rank, shape[1])
        or b.shape != (shape[0], rank)
    ):
        raise ValueError(f"invalid branch factor pair for {base.name}")
    a_split = part.split if base.axis == 1 else Split.REPLICATE
    b_split = part.split if base.axis == 0 else Split.REPLICATE
    return BranchFactors(
        Weight(f"{name}.lora_a", (Segment(a, a_split),), axis=1, dtype=torch.float32),
        Weight(f"{name}.lora_b", (Segment(b, b_split),), dtype=torch.float32),
        alpha / rank,
    )


@dataclass(frozen=True, slots=True)
class BranchAdapter:
    """Checkpoint pairs keyed by logical projection path, resolved by the family."""

    name: str
    rank: int
    alpha: float
    factors: Mapping[str, tuple[TensorInfo, TensorInfo]]


def with_adapters(
    layout: ModelLayout, adapters: Sequence[BranchAdapter]
) -> ModelLayout:
    """Keep factor destinations, route names and scaling in the same plan."""
    by_name = {w.name: w for w in layout.weights}
    weights = list(layout.weights)
    bindings = list(layout.branches)
    seen = {b.adapter for b in bindings}
    for adapter in sorted(adapters, key=lambda item: item.name):
        if not adapter.name or adapter.name in seen or not adapter.factors:
            raise ValueError("expected a unique named adapter with projections")
        seen.add(adapter.name)
        for path, (a, b) in sorted(adapter.factors.items()):
            base = by_name.get(f"{path}.weight")
            if base is None or not base.parts or base.parts[0].split is Split.REPLICATE:
                raise ValueError(f"unknown sharded projection: {path}")
            pair = branch_factors(
                base,
                a,
                b,
                name=f"adapters.{adapter.name}.{path}",
                rank=adapter.rank,
                alpha=adapter.alpha,
            )
            weights.extend((pair.a, pair.b))
            bindings.append(
                BranchBinding(path, adapter.name, pair.a.name, pair.b.name, pair.scale)
            )
    return replace(layout, weights=tuple(weights), branches=tuple(bindings))
