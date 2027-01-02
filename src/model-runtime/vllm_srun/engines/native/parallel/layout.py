"""Compile model-declared logical segments into device-independent rank views."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum

import torch

from ....registry.artifacts import sha256_json
from .budget import RankBudget
from .index import TensorIndex, TensorInfo

MATRIX_NDIM = 2
# A tile must hold at least one source and one converted destination element.
_MIN_CHUNK_BYTES = 2 * torch.float64.itemsize


class Split(str, Enum):
    REPLICATE = "replicate"
    OWNER = "owner"
    CHANNEL = "channel"
    QUERY = "query"
    QUERY_GATE = "query_gate"  # [head, 2, d], not [2, head, d]
    KV = "kv"


@dataclass(frozen=True, slots=True)
class LocalHeads:
    query_start: int
    query_count: int
    kv_start: int
    kv_count: int
    head_dim: int
    kv_replicas: int  # TP ranks sharing each KV head, within one model replica

    @property
    def groups(self) -> int:
        return self.query_count // self.kv_count


@dataclass(frozen=True, slots=True)
class Heads:
    query: int
    kv: int
    head_dim: int  # resolved against the global config, before sharding

    @classmethod
    def resolve(
        cls, *, hidden: int, query: int, kv: int, head_dim: int | None = None
    ) -> Heads:
        if (
            type(hidden) is not int
            or hidden <= 0
            or type(query) is not int
            or query <= 0
        ):
            raise ValueError("invalid model dimensions")
        if head_dim is None:
            if hidden % query:
                raise ValueError("need an explicit head dimension")
            head_dim = hidden // query
        return cls(query, kv, head_dim)

    def local(self, rank: int, size: int) -> LocalHeads:
        if type(rank) is not int or type(size) is not int or not 0 <= rank < size:
            raise ValueError("rank outside TP group")
        if any(
            type(n) is not int or n <= 0 for n in (self.query, self.kv, self.head_dim)
        ):
            raise ValueError("invalid attention dimensions")
        if self.query % self.kv or self.query % size:
            raise ValueError("query heads do not divide into KV groups and TP ranks")
        if max(size, self.kv) % min(size, self.kv):
            raise ValueError("KV heads cannot be evenly sharded or replicated")
        count = self.query // size
        return LocalHeads(
            rank * count,
            count,
            rank * self.kv // size,
            max(1, self.kv // size),
            self.head_dim,
            max(1, size // self.kv),
        )


@dataclass(frozen=True, slots=True)
class Segment:
    """An expected checkpoint key or a contiguous logical part of a packed key."""

    source: TensorInfo
    split: Split
    start: int = 0
    length: int | None = None


@dataclass(frozen=True, slots=True)
class Weight:
    """One destination. Parts appear in local storage order, along the same axis."""

    name: str
    parts: tuple[Segment, ...]
    axis: int = 0
    dtype: torch.dtype | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BranchBinding:
    """Which local factors a projection consumes, in the plan's route order."""

    projection: str
    adapter: str
    a: str
    b: str
    scale: float


@dataclass(frozen=True, slots=True)
class ModelLayout:
    weights: tuple[Weight, ...]
    heads: Heads | None = None
    ignored: tuple[TensorInfo, ...] = ()
    branches: tuple[BranchBinding, ...] = ()


@dataclass(frozen=True, slots=True)
class CopySpec:
    source: TensorInfo
    split: Split
    start: int
    length: int
    offset: int


@dataclass(frozen=True, slots=True)
class LocalWeight:
    name: str
    aliases: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    axis: int
    copies: tuple[CopySpec, ...]

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True, slots=True)
class RankPlan:
    snapshot: str
    rank: int
    size: int
    output_rank: int
    heads: LocalHeads | None
    weights: tuple[LocalWeight, ...]
    chunk_bytes: int
    branches: tuple[BranchBinding, ...] = ()

    @property
    def digest(self) -> str:
        return _digest(self)

    def budget(self, *, reserve_bytes: int = 0) -> RankBudget:
        # One bounded copy at a time. Count a conservative staging allowance
        # even on backends that copy directly into the destination.
        resident = sum(w.nbytes for w in self.weights)
        return RankBudget(
            resident_bytes=resident,
            load_scratch_bytes=self.chunk_bytes if resident else 0,
            reserve_bytes=reserve_bytes,
        )


@dataclass(frozen=True, slots=True)
class ShardPlan:
    ranks: tuple[RankPlan, ...]
    digest: str

    def validate(self) -> None:
        if self.digest != _shard_digest(self.ranks):
            raise ValueError("shard plan changed after compilation")

    def for_rank(self, rank: int) -> RankPlan:
        if type(rank) is not int or not 0 <= rank < len(self.ranks):
            raise ValueError("rank outside TP group")
        return self.ranks[rank]


def _shard_digest(ranks: tuple[RankPlan, ...]) -> str:
    return sha256_json({"version": 1, "ranks": [r.digest for r in ranks]})


def _digest(plan: RankPlan) -> str:
    data = asdict(plan)
    for weight in data["weights"]:
        weight["dtype"] = str(weight["dtype"])
        for copy in weight["copies"]:
            copy["source"]["dtype"] = str(copy["source"]["dtype"])
    return sha256_json(data)


def _width(part: Segment, axis: int) -> int:
    width = part.source.shape[axis]
    length = width - part.start if part.length is None else part.length
    if (
        type(part.start) is not int
        or part.start < 0
        or type(length) is not int
        or length <= 0
        or part.start + length > width
    ):
        raise ValueError("invalid checkpoint segment")
    return length


def _validate_part(weight: Weight, part: Segment, heads: Heads | None) -> int:
    first = weight.parts[0]
    shape = part.source.shape
    axis = weight.axis
    if not isinstance(part.split, Split) or (part.split is Split.OWNER) != (
        first.split is Split.OWNER
    ):
        raise ValueError("incompatible ownership in one destination")
    if not axis < len(shape) <= MATRIX_NDIM or any(n <= 0 for n in shape):
        raise ValueError("expected nonempty vector or matrix")
    if weight.dtype is None and part.source.dtype != first.source.dtype:
        raise ValueError("mixed source types require an explicit destination dtype")
    if (
        shape[:axis] + shape[axis + 1 :]
        != first.source.shape[:axis] + first.source.shape[axis + 1 :]
    ):
        raise ValueError("incompatible destination dimensions")
    length = _width(part, axis)
    if part.split is Split.KV and (
        heads is None or length != heads.kv * heads.head_dim
    ):
        raise ValueError("invalid KV width")
    return length


def _validate(layout: ModelLayout, index: TensorIndex) -> None:
    # Validate global coverage before multiplying any segment by its replica count.
    remaining = set(index.tensors)
    for unused in layout.ignored:
        if unused not in remaining:
            raise ValueError("unknown or duplicate ignored tensor")
        remaining.remove(unused)
    names: set[str] = set()
    coverage: dict[TensorInfo, dict[int, int]] = {}
    axes: dict[TensorInfo, int] = {}
    for weight in layout.weights:
        for name in (weight.name, *weight.aliases):
            if not name or name in names:
                raise ValueError(f"duplicate or empty destination: {name}")
            names.add(name)
        axis = weight.axis
        if not weight.parts or type(axis) is not int or axis not in (0, 1):
            raise ValueError("invalid destination layout")
        for part in weight.parts:
            source = part.source
            if source not in remaining:
                raise ValueError(f"unexpected source metadata: {source.key}")
            if axes.setdefault(source, axis) != axis:
                raise ValueError("inconsistent checkpoint axis")
            length = _validate_part(weight, part, layout.heads)
            intervals = coverage.setdefault(source, {})
            if part.start in intervals:
                raise ValueError(f"duplicate segment: {source.key}")
            intervals[part.start] = part.start + length
    if not names or coverage.keys() != remaining:
        raise ValueError("incomplete checkpoint inventory")
    for source, intervals in coverage.items():
        cursor = 0
        for start, end in sorted(intervals.items()):
            if start != cursor:
                raise ValueError(f"overlapping or missing source segment: {source.key}")
            cursor = end
        if cursor != source.shape[axes[source]]:
            raise ValueError(f"incomplete source: {source.key}")


def _range(
    part: Segment, axis: int, rank: int, size: int, heads: LocalHeads | None
) -> tuple[int, int]:
    width = _width(part, axis)
    if part.split in (Split.OWNER, Split.REPLICATE):
        return part.start, width
    if part.split is Split.CHANNEL:
        if width % size:
            raise ValueError("channel count is not divisible by TP size")
        return part.start + rank * (width // size), width // size
    if heads is None:
        raise ValueError("missing attention layout")
    if part.split is Split.KV:
        start, count = heads.kv_start, heads.kv_count
        unit = heads.head_dim
    else:
        start, count = heads.query_start, heads.query_count
        unit = heads.head_dim * (2 if part.split is Split.QUERY_GATE else 1)
        if width != count * size * unit:
            raise ValueError("invalid query width")
    return part.start + start * unit, count * unit


def _local(
    weight: Weight, heads: LocalHeads | None, rank: int, size: int
) -> LocalWeight:
    copies = []
    offset = 0
    for part in weight.parts:
        start, length = _range(part, weight.axis, rank, size, heads)
        copies.append(CopySpec(part.source, part.split, start, length, offset))
        offset += length
    first = weight.parts[0].source
    shape = list(first.shape)
    shape[weight.axis] = offset
    dtype = weight.dtype or first.dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("unsupported destination dtype")
    return LocalWeight(
        weight.name, weight.aliases, tuple(shape), dtype, weight.axis, tuple(copies)
    )


def compile_layout(
    layout: ModelLayout,
    index: TensorIndex,
    tp_size: int,
    output_rank: int = 0,
    *,
    chunk_bytes: int = 4 << 20,
) -> ShardPlan:
    """Freeze a static layout without inspecting any device or allocating weights."""
    if type(tp_size) is not int or tp_size <= 0:
        raise ValueError("invalid TP size")
    if type(output_rank) is not int or not 0 <= output_rank < tp_size:
        raise ValueError("invalid output rank")
    if type(chunk_bytes) is not int or chunk_bytes < _MIN_CHUNK_BYTES:
        raise ValueError("invalid staging bound")
    _validate(layout, index)
    ranks = []
    for rank in range(tp_size):
        heads = layout.heads.local(rank, tp_size) if layout.heads else None
        weights = tuple(
            _local(weight, heads, rank, tp_size)
            for weight in layout.weights
            if rank == output_rank or weight.parts[0].split is not Split.OWNER
        )
        ranks.append(
            RankPlan(
                index.digest,
                rank,
                tp_size,
                output_rank,
                heads,
                weights,
                chunk_bytes,
                layout.branches,
            )
        )
    local_plans = tuple(ranks)
    return ShardPlan(local_plans, _shard_digest(local_plans))
