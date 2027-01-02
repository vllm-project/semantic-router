"""One text state and its ordered question blocks in a bounded worker frame."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from ...execution.protocol import (
    FP32_BYTES,
    Access,
    ProtocolError,
    RankStep,
)
from ...plugins.base import BranchBatch
from .answers import CORE_TYPES
from .family import CODE_COUNT, MAX_POSITIONS
from .planning import Readout
from .tp_weights import TextPackage

# Lengths and slots of individual blocks already travel in RankStep.inputs.
# The header identifies the state even when its tokens are omitted on a hit.
_MAGIC = b"MBT1"
_OPERATION = 2
_HEADER = struct.Struct("!4sIIIHH32s")
_BLOCK = struct.Struct("!BBBBB")
_STATE = struct.Struct("!IIHH")
_ID_BYTES = 4
_POSITION_BYTES = 2
_NOUL_OPTIONS = 2


def payload_bytes(tokens: int, positions: int, blocks: int) -> int:
    return (
        _HEADER.size
        + blocks * _BLOCK.size
        + positions * _POSITION_BYTES
        + tokens * _ID_BYTES
    )


@dataclass(frozen=True)
class TextStep:
    prefix: tuple[int, ...]
    context_length: int
    blocks: tuple[tuple[int, ...], ...]
    adapters: tuple[str | None, ...]
    fork: tuple[str, int] | None
    positions: tuple[int, ...]
    reads: tuple[Readout, ...]
    width: int
    state_digest: bytes
    readout_bytes: int

    def batch(self) -> BranchBatch:
        return BranchBatch(
            [list(self.prefix)],
            [list(block) for block in self.blocks],
            [0] * len(self.blocks),
            adapters=list(self.adapters),
            forks=[self.fork],
            state_reads=[self.positions or None],
        )


def _state_id(
    ids: tuple[int, ...], positions: tuple[int, ...], adapter: int, layer: int
) -> bytes:
    # Include read positions and fork provenance, even for identical input IDs.
    digest = hashlib.sha256(_STATE.pack(len(ids), len(positions), adapter, layer))
    digest.update(struct.pack(f"!{len(ids)}I", *ids))
    digest.update(struct.pack(f"!{len(positions)}H", *positions))
    return digest.digest()


def encode(
    package: TextPackage,
    batch: BranchBatch,
    reads: tuple[Readout, ...],
    width: int,
) -> RankStep:
    """Encode a self-contained step. Cached variants share its state identity."""
    prefix = tuple(batch.states[0])
    positions = (batch.state_reads or [None])[0] or ()
    fork = (batch.forks or [None])[0]
    adapters = (None, *(a.name for a in package.adapters))
    kinds = (None, *(e.kind for e in package.extensions))
    route, layer = (adapters.index(fork[0]), fork[1]) if fork else (0, 0)
    digest = _state_id(prefix, positions, route, layer)
    body = bytearray(
        _HEADER.pack(_MAGIC, len(prefix), 0, len(positions), route, layer, digest)
    )
    for read, adapter in zip(reads, batch.adapters or [None] * len(reads), strict=True):
        body.extend(
            _BLOCK.pack(
                CORE_TYPES.index(read.task_type),
                read.options,
                kinds.index(read.extension),
                adapters.index(adapter),
                int(read.pointer),
            )
        )
    body.extend(struct.pack(f"!{len(positions)}H", *positions))
    for block in (*batch.blocks, prefix):
        body.extend(struct.pack(f"!{len(block)}I", *block))
    inputs = tuple((r.slot, len(b)) for r, b in zip(reads, batch.blocks, strict=True))
    units = len(prefix) + sum(map(len, batch.blocks))
    return RankStep(_OPERATION, inputs, units, payload=bytes(body), width=width)


def resume(
    full: RankStep, access: Access, key: int, version: int
) -> tuple[RankStep, tuple[int, ...]]:
    """The prefix is the final ID range, so hits do not retransmit it."""
    magic, n, _, positions, route, layer, digest = _HEADER.unpack_from(full.payload)
    header = _HEADER.pack(magic, 0, n, positions, route, layer, digest)
    payload = header + full.payload[_HEADER.size : -n * _ID_BYTES]
    cached = RankStep(
        full.operation,
        full.inputs,
        full.units - n,
        access,
        key,
        version,
        payload,
        full.width,
    )
    return cached, tuple(digest)


def validate_retry(package: TextPackage, original: RankStep, retry: RankStep) -> None:
    # Re-derive the exact cached form, including the question order, adapter
    # IDs, output dimensions and state identity agreed before dispatch.
    # Verify the retransmitted tokens as well: resume strips those IDs.
    unpack(retry, package)
    expected = (
        (Access.SAVE, original.key, original.version + 1)
        if original.access == Access.READ
        else (Access.NONE, 0, 0)
    )
    restored, _ = resume(retry, original.access, original.key, original.version)
    if restored != original or (retry.access, retry.key, retry.version) != expected:
        raise ProtocolError("MOBIUS replay changed the logical step")


def _readout_bytes(package: TextPackage, blocks: int, positions: int) -> int:
    # Core: selected hidden rows, FP32 cast, logits, softmax and FP64 host
    # conversion. Pointer heads run sequentially, one material at a time.
    hidden = int(package.config["hidden_size"])
    rank = max(int(e.spec["pointer_rank"]) for e in package.extensions)
    core = blocks * (2 * hidden + 6 * CODE_COUNT)
    pointer = positions * (3 * hidden + 3 * rank + 8)
    return FP32_BYTES * (core + pointer)


def unpack(step: RankStep, package: TextPackage) -> TextStep:
    """Check the token, route, readout and cache contract before computation."""
    data = step.payload
    if (
        step.operation != _OPERATION
        or len(data) < _HEADER.size
        or not step.fits_frame(step.rows)
    ):
        raise ProtocolError("invalid MOBIUS operation or truncated header")
    magic, n, kept, count, route, layer, digest = _HEADER.unpack_from(data)
    length = n + kept
    sizes = [width for _, width in step.inputs]
    names = (None, *(a.name for a in package.adapters))
    if (
        magic != _MAGIC
        or bool(n) == bool(kept)
        or bool(kept) != (step.access in (Access.READ, Access.RELEASE))
        or not sizes
        or min(sizes) <= 0
        or length + max(sizes) > MAX_POSITIONS
        or step.units != n + sum(sizes)
        or count > length
        or len(data) != payload_bytes(step.units, count, len(sizes))
        or route >= len(names)
        or (not route and layer)
        or layer >= package.config["num_hidden_layers"]
    ):
        raise ProtocolError("invalid MOBIUS state or block lengths")
    cursor = _HEADER.size
    reads = []
    adapters = []
    name = names[route]
    fork = (name, layer) if name else None
    width = 0
    for slot, _ in step.inputs:
        task, options, kind, adapter, pointer = _BLOCK.unpack_from(data, cursor)
        cursor += _BLOCK.size
        if (
            task >= len(CORE_TYPES)
            or not options
            or (CORE_TYPES[task] == "noul" and options != _NOUL_OPTIONS)
            or kind > len(package.extensions)
            or adapter >= len(names)
            or pointer not in (0, 1)
        ):
            raise ProtocolError("invalid MOBIUS readout description")
        extension = package.extensions[kind - 1] if kind else None
        expected = None
        if extension is not None and extension.fork:
            expected = (
                extension.adapter,
                package.config["num_hidden_layers"] - extension.fork,
            )
        if (
            names[adapter] != (extension.adapter if extension else None)
            or fork != expected
            or (pointer and (not extension or extension.kind == "relation"))
            or (not pointer and extension and extension.kind in ("extract", "span"))
        ):
            raise ProtocolError("MOBIUS adapter or fork does not match its task")
        reads.append(
            Readout(
                slot,
                CORE_TYPES[task],
                options,
                extension.kind if extension else None,
                bool(pointer),
                (),
            )
        )
        adapters.append(names[adapter])
        width = max(width, options + count * pointer)
    positions = struct.unpack_from(f"!{count}H", data, cursor)
    cursor += count * _POSITION_BYTES
    ids = struct.unpack_from(f"!{step.units}I", data, cursor)
    if (
        step.width != width
        or max(ids) >= package.config["vocab_size"]
        or max(positions, default=-1) >= length
        or tuple(sorted(set(positions))) != positions
    ):
        raise ProtocolError("invalid MOBIUS token or readout layout")
    prefix = ids[-n:] if n else ()
    if n and _state_id(prefix, positions, route, layer) != digest:
        raise ProtocolError("MOBIUS state identity mismatch")
    blocks = []
    at = 0
    for size in sizes:
        blocks.append(ids[at : at + size])
        at += size
    return TextStep(
        prefix,
        kept,
        tuple(blocks),
        tuple(adapters),
        fork,
        positions,
        tuple(reads),
        width,
        digest,
        _readout_bytes(
            package, len(sizes), count if any(r.pointer for r in reads) else 0
        ),
    )


# A fresh forward embeds independent MBT1 frames. Hits, saves and retries
# always use a single MBT1 frame and its own state identity.
_FRESH = 3
_MIN_FRESH_STATES = 2
_PART = struct.Struct("!IIII")


def is_fresh_group(step: RankStep) -> bool:
    return step.operation == _FRESH


def group(parts: list[RankStep]) -> RankStep:
    """Retain the native planner's state and block order in one bounded frame."""
    body = bytearray()
    for part in parts:
        if part.operation != _OPERATION or part.access != Access.NONE:
            raise ProtocolError("expected an independent MOBIUS state")
        body.extend(
            _PART.pack(len(part.inputs), part.units, part.width, len(part.payload))
        )
        body.extend(part.payload)
    return RankStep(
        _FRESH,
        tuple(row for part in parts for row in part.inputs),
        sum(p.units for p in parts),
        payload=bytes(body),
        width=max(p.width for p in parts),
    )


def unpack_group(step: RankStep, package: TextPackage) -> tuple[TextStep, ...]:
    if (
        not is_fresh_group(step)
        or step.access != Access.NONE
        or step.key
        or step.version
        or not step.fits_frame(step.rows)
    ):
        raise ProtocolError("invalid fresh MOBIUS group")
    out = []
    pos = at = total = 0
    while pos < len(step.payload):
        if len(step.payload) - pos < _PART.size:
            raise ProtocolError("truncated MOBIUS group")
        rows, units, width, size = _PART.unpack_from(step.payload, pos)
        pos += _PART.size
        if not rows or at + rows > len(step.inputs) or pos + size > len(step.payload):
            raise ProtocolError("invalid MOBIUS group lengths")
        part = RankStep(
            _OPERATION,
            step.inputs[at : at + rows],
            units,
            payload=step.payload[pos : pos + size],
            width=width,
        )
        out.append(unpack(part, package))
        total += units
        at += rows
        pos += size
    if (
        len(out) < _MIN_FRESH_STATES
        or at != len(step.inputs)
        or total != step.units
        or max(part_data.width for part_data in out) != step.width
    ):
        raise ProtocolError("inconsistent MOBIUS group")
    return tuple(out)
