"""Bounded control messages for the first CPU worker backend.

Only signed 64-bit words cross the data channel. The bootstrap factory is
trusted application code, supplied before spawn, never part of a request.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

from ..distributed.topology import Replica

_VERSION = 1
_HEADER = struct.Struct("!BQQQBBBBI")
MAX_ROWS = 4096
_MAX_WORDS = 3 * MAX_ROWS + 16
_PREFIX = 7
_PAIR = 2
Words = tuple[int, ...]


def _word(value: int) -> bool:
    return type(value) is int and -(1 << 63) <= value < 1 << 63


class ProtocolError(RuntimeError):
    """The group cannot continue in this incarnation."""


class Phase(IntEnum):
    START = 1
    PROBE = 2
    PREPARE = 3
    ABORT = 4
    RUN = 5
    COMMIT = 6
    CLEAR = 7
    TRAFFIC = 8
    DROP = 9


class Access(IntEnum):
    NONE = 0
    SAVE = 1
    READ = 2
    RELEASE = 3


@dataclass(frozen=True, slots=True)
class RankStep:
    """A rank-local input, with row identities independent of output slots."""

    operation: int
    inputs: tuple[tuple[int, int], ...]
    units: int
    access: Access = Access.NONE
    key: int = 0
    version: int = 0

    @property
    def rows(self) -> Words:
        return tuple(row for row, _ in self.inputs)

    def fits_frame(self, slots: Words) -> bool:
        return len(self.inputs) <= MAX_ROWS and len(slots) <= MAX_ROWS

    def validate(self, slots: Words) -> None:
        """Check plan semantics independently of the transport's row limit."""
        if (
            not isinstance(self.access, Access)
            or any(
                not _word(x)
                for x in (self.operation, self.key, self.version, self.units)
            )
            or any(
                len(pair) != _PAIR or any(not _word(x) for x in pair)
                for pair in self.inputs
            )
            or any(not _word(i) or i < 0 for i in slots)
            or len(set(slots)) != len(slots)
            or self.operation < 0
            or self.units <= 0
            or not self.inputs
            or len(set(self.rows)) != len(self.inputs)
            or min(self.rows) < 0
        ):
            raise ValueError("invalid rank step")
        if self.access == Access.NONE:
            if self.key or self.version:
                raise ValueError("unexpected state reference")
        elif self.key <= 0 or self.version <= 0:
            raise ValueError("invalid state reference")

    def pack(self, slots: Words) -> Words:
        self.validate(slots)
        if not self.fits_frame(slots):
            raise ValueError("rank step exceeds frame row limit")
        return (
            self.operation,
            self.units,
            int(self.access),
            self.key,
            self.version,
            len(self.inputs),
            len(slots),
            *slots,
            *(word for pair in self.inputs for word in pair),
        )

    @classmethod
    def unpack(cls, data: Words) -> tuple[RankStep, Words]:
        if len(data) < _PREFIX:
            raise ProtocolError("truncated preparation")
        op, units, access, key, version, count, width = data[:_PREFIX]
        if not (
            0 < count <= MAX_ROWS
            and 0 <= width <= MAX_ROWS
            and len(data) == _PREFIX + width + _PAIR * count
        ):
            raise ProtocolError("invalid preparation length")
        slots = data[_PREFIX : _PREFIX + width]
        if any(i < 0 for i in slots) or len(set(slots)) != len(slots):
            raise ProtocolError("invalid preparation slots")
        words = data[_PREFIX + width :]
        try:
            step = cls(
                op,
                tuple(zip(words[::2], words[1::2], strict=True)),
                units,
                Access(access),
                key,
                version,
            )
            step.pack(slots)
        except ValueError as exc:
            raise ProtocolError("invalid rank preparation") from exc
        return step, slots


@dataclass(frozen=True, slots=True)
class Frame:
    seq: int
    phase: Phase
    data: Words = ()

    def encode(self, replica: Replica, rank: int, *, reply: bool = False) -> bytes:
        if (
            type(rank) is not int
            or not 0 <= rank < replica.size
            or type(self.seq) is not int
            or not 0 <= self.seq < 1 << 64
            or not isinstance(self.phase, Phase)
            or len(self.data) > _MAX_WORDS
            or any(not _word(x) for x in self.data)
        ):
            raise ProtocolError("invalid frame layout")
        code = int(self.phase) | (128 if reply else 0)
        return _HEADER.pack(
            _VERSION,
            replica.replica_id,
            replica.epoch,
            self.seq,
            replica.size,
            replica.output_rank,
            rank,
            code,
            len(self.data),
        ) + struct.pack(f"!{len(self.data)}q", *self.data)

    @classmethod
    def decode(
        cls, raw: bytes, replica: Replica, rank: int, *, reply: bool = False
    ) -> Frame:
        if (
            len(raw) < _HEADER.size
            or type(rank) is not int
            or not 0 <= rank < replica.size
        ):
            raise ProtocolError("truncated header")
        version, rid, epoch, seq, size, out, peer, code, count = _HEADER.unpack_from(
            raw
        )
        if (
            (version, rid, epoch, size, out, peer)
            != (
                _VERSION,
                replica.replica_id,
                replica.epoch,
                replica.size,
                replica.output_rank,
                rank,
            )
            or bool(code & 128) != reply
            or count > _MAX_WORDS
            or len(raw) != _HEADER.size + count * 8
        ):
            raise ProtocolError("invalid frame identity or length")
        try:
            phase = Phase(code & 127)
        except ValueError as exc:
            raise ProtocolError("invalid worker phase") from exc
        return cls(seq, phase, struct.unpack_from(f"!{count}q", raw, _HEADER.size))


def stale(raw: bytes, replica: Replica) -> bool:
    if len(raw) < _HEADER.size:
        return False
    version, rid, epoch, _, size, out, peer, code, count = _HEADER.unpack_from(raw)
    return bool(
        version == _VERSION
        and rid == replica.replica_id
        and epoch != replica.epoch
        and size == replica.size
        and out == replica.output_rank
        and peer < size
        and code & 128
        and (code & 127) in Phase._value2member_map_
        and count <= _MAX_WORDS
        and len(raw) == _HEADER.size + count * 8
    )
