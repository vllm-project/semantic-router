"""Load only the rank's declared slices, with bounded CPU staging."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from itertools import pairwise

import torch

from ....registry.artifacts import sha256_json
from .index import TensorIndex, TensorSlice
from .layout import CopySpec, LocalWeight, RankPlan, ShardPlan


@dataclass(frozen=True, slots=True)
class Write:
    target: str
    file: str
    key: str
    start: int
    offset: int
    length: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class Receipt:
    rank: int
    digest: str
    writes: tuple[Write, ...]


def receipt_digest(report: Receipt) -> tuple[int, ...]:
    """Canonical wire identity independent of file traversal order."""
    ordered = sorted(report.writes, key=lambda w: (w.target, w.offset))
    digest = sha256_json(
        {
            "rank": report.rank,
            "digest": report.digest,
            "writes": [asdict(w) for w in ordered],
        }
    )
    return tuple(bytes.fromhex(digest))


def allocate(plan: RankPlan, device: torch.device) -> dict[str, torch.Tensor]:
    """Materialize only unique local storage. Model builders can supply their own."""
    targets = {}
    for weight in plan.weights:
        tensor = torch.empty(weight.shape, dtype=weight.dtype, device=device)
        for name in (weight.name, *weight.aliases):
            targets[name] = tensor
    return targets


def validate_targets(targets: Mapping[str, torch.Tensor], plan: RankPlan) -> None:
    """Check the complete rank storage contract, including aliases and adapters."""
    names = {n for w in plan.weights for n in (w.name, *w.aliases)}
    if targets.keys() != names:
        raise ValueError("unexpected or missing local targets")
    storage: list[tuple[int, int]] = []
    devices: set[torch.device] = set()
    for weight in plan.weights:
        tensor = targets[weight.name]
        if (
            tensor.is_meta
            or tensor.shape != weight.shape
            or tensor.dtype != weight.dtype
            or not tensor.is_contiguous()
            or tensor.untyped_storage().nbytes() != weight.nbytes
        ):
            raise ValueError(f"invalid destination storage: {weight.name}")
        if any(targets[name] is not tensor for name in weight.aliases):
            raise ValueError(f"broken alias: {weight.name}")
        devices.add(tensor.device)
        storage.append((tensor.data_ptr(), tensor.data_ptr() + weight.nbytes))
    # External builders may use different offsets into one backing allocation.
    # Equality of the start addresses alone misses partial overlaps.
    storage.sort()
    if len(devices) > 1 or any(
        end > start for (_, end), (start, _) in pairwise(storage)
    ):
        raise ValueError("overlapping targets or multiple devices")


def _tiles(shape: tuple[int, ...], limit: int) -> Iterator[tuple[slice, ...]]:
    """Split across columns as well when one row exceeds the bound."""
    if len(shape) == 1:
        for i in range(0, shape[0], limit):
            yield (slice(i, min(i + limit, shape[0])),)
        return
    rows, cols = shape
    height = max(1, limit // cols)
    for i in range(0, rows, height):
        for j in range(0, cols, limit):
            yield slice(i, min(i + height, rows)), slice(j, min(j + limit, cols))


def _copy(
    src: TensorSlice,
    dst: torch.Tensor,
    weight: LocalWeight,
    copy: CopySpec,
    chunk_bytes: int,
) -> Write:
    axis = weight.axis
    view = dst.narrow(axis, copy.offset, copy.length)
    limit = chunk_bytes // (copy.source.dtype.itemsize + dst.element_size())
    cursor = 0
    for tile in _tiles(tuple(view.shape), limit):
        # Tiles must cover consecutive logical elements, even for a strided
        # column slice. Checking just the byte total would miss repeated tiles.
        begin = end = 0
        for span, width in zip(tile, view.shape, strict=True):
            begin = begin * width + span.start
            end = end * width + span.stop - 1
        target = view[tile]
        if (
            begin != cursor
            or cursor + target.numel() != end + 1
            or target.numel() > limit
        ):
            raise ValueError(f"invalid tile coverage for {weight.name}")
        source = list(tile)
        part = source[axis]
        source[axis] = slice(part.start + copy.start, part.stop + copy.start)
        values = src[tuple(source)]
        if values.shape != target.shape or values.dtype != copy.source.dtype:
            raise ValueError(f"wrong slice for {weight.name}")
        # Convert on the host. A non-contiguous column slice must not cause a
        # whole-matrix transfer or an implicit device-side cast.
        target.copy_(
            values.to(
                dtype=dst.dtype, memory_format=torch.contiguous_format
            ).contiguous()
        )
        cursor += target.numel()
        del values
    if cursor != view.numel():
        raise ValueError(f"missing tile for {weight.name}")
    return Write(
        weight.name,
        copy.source.file,
        copy.source.key,
        copy.start,
        int((view.storage_offset() - dst.storage_offset()) // dst.stride(axis)),
        view.size(axis),
        cursor * dst.element_size(),
    )


def expected_receipt(plan: RankPlan) -> Receipt:
    """Derive the complete write set before any rank loads weights."""
    expected = []
    for w in plan.weights:
        cursor = 0
        for copy in w.copies:
            source = copy.source
            nbytes = w.nbytes // w.shape[w.axis] * copy.length
            expected.append(
                Write(
                    w.name,
                    source.file,
                    source.key,
                    copy.start,
                    cursor,
                    copy.length,
                    nbytes,
                )
            )
            cursor += copy.length
        if cursor != w.shape[w.axis]:
            raise ValueError(f"unfilled destination: {w.name}")
    return Receipt(plan.rank, plan.digest, tuple(expected))


def _verify(plan: RankPlan, receipt: Receipt) -> None:
    if receipt.rank != plan.rank or receipt.digest != plan.digest:
        raise ValueError("wrong rank or plan digest")
    expected = expected_receipt(plan).writes
    if len(receipt.writes) != len(expected) or set(receipt.writes) != set(expected):
        raise ValueError("unexpected or missing checkpoint writes")


@torch.no_grad()
def load_into(
    targets: Mapping[str, torch.Tensor],
    index: TensorIndex,
    plan: RankPlan,
) -> Receipt:
    """Fill a fresh set of destinations. Discard it on any exception."""
    if index.digest != plan.snapshot:
        raise ValueError("checkpoint snapshot does not match plan")
    validate_targets(targets, plan)
    by_file: dict[str, list[tuple[LocalWeight, CopySpec]]] = defaultdict(list)
    for weight in plan.weights:
        for copy in weight.copies:
            by_file[copy.source.file].append((weight, copy))
    writes = []
    for file, operations in by_file.items():
        with index.open(file) as reader:
            for weight, copy in operations:
                writes.append(
                    _copy(
                        reader.get_slice(copy.source.key),
                        targets[weight.name],
                        weight,
                        copy,
                        plan.chunk_bytes,
                    )
                )
    receipt = Receipt(plan.rank, plan.digest, tuple(writes))
    _verify(plan, receipt)
    return receipt


def verify_receipts(plan: ShardPlan, receipts: tuple[Receipt, ...]) -> None:
    """The caller must check every rank against its original, approved plan."""
    if len(receipts) != len(plan.ranks):
        raise ValueError("incomplete rank reports")
    for rank, report in enumerate(sorted(receipts, key=lambda r: r.rank)):
        _verify(plan.for_rank(rank), report)
