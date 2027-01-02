"""Bounded worker messages. Control words never contain serialized objects."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum, IntEnum

from ..distributed.topology import Replica

_VERSION = 1
_WITH_PAYLOAD = 2
_HEADER = struct.Struct("!BQQQBBBBI")
_LENGTH = struct.Struct("!I")
MAX_ROWS = 4096
# Leave room for the largest control record inside the 1 MiB transport limit.
MAX_PAYLOAD = 512 * 1024
FP32_BYTES = 4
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
    INSPECT = 10
    LOAD = 11
    MEMORY = 12
    DISCOVER = 13
    CONNECT = 14


class Access(IntEnum):
    NONE = 0
    SAVE = 1
    READ = 2
    RELEASE = 3


class Refusal(Enum):
    """A PREPARE decline with a reason. A bare (0,) remains retryable."""

    LIMIT = (0, 1)


class DiscoveryFailure(Enum):
    """Permanent placement errors. A valid report starts with a device ordinal."""

    DEVICE = (-1,)
    CONFIG = (-2,)


class RunFailure(Enum):
    """Fatal RUN replies. Success is empty or begins with a 0/1 feedback flag."""

    EXECUTION = (-1,)
    MEMORY = (-2,)


@dataclass(frozen=True, slots=True)
class RankStep:
    """Bounded shared input and rank-local words. Width zero keeps integer I/O."""

    operation: int
    inputs: tuple[tuple[int, int], ...]
    units: int
    access: Access = Access.NONE
    key: int = 0
    version: int = 0
    payload: bytes = b""
    width: int = 0

    @property
    def rows(self) -> Words:
        return tuple(row for row, _ in self.inputs)

    def fits_frame(self, slots: Words) -> bool:
        return (
            len(self.inputs) <= MAX_ROWS
            and len(slots) <= MAX_ROWS
            and len(self.payload) <= MAX_PAYLOAD
            and max(1, len(slots)) * self.width * FP32_BYTES <= MAX_PAYLOAD
        )

    def validate(self, slots: Words) -> None:
        """Check plan semantics independently of the transport's row limit."""
        if (
            not isinstance(self.access, Access)
            or type(self.payload) is not bytes
            or not _word(self.width)
            or self.width < 0
            or bool(self.width) != bool(self.payload)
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
            raise ValueError("rank step exceeds frame row limit or payload budget")
        return (
            self.operation,
            self.units,
            int(self.access),
            self.key,
            self.version,
            len(self.inputs),
            len(slots),
            *((self.width,) if self.payload else ()),
            *slots,
            *(word for pair in self.inputs for word in pair),
        )

    @classmethod
    def unpack(cls, data: Words, payload: bytes = b"") -> tuple[RankStep, Words]:
        prefix = _PREFIX + int(bool(payload))
        if len(data) < prefix:
            raise ProtocolError("truncated preparation")
        op, units, access, key, version, count, nslots = data[:_PREFIX]
        if not (
            0 < count <= MAX_ROWS
            and 0 <= nslots <= MAX_ROWS
            and len(data) == prefix + nslots + _PAIR * count
        ):
            raise ProtocolError("invalid preparation length")
        slots = data[prefix : prefix + nslots]
        if any(i < 0 for i in slots) or len(set(slots)) != len(slots):
            raise ProtocolError("invalid preparation slots")
        words = data[prefix + nslots :]
        try:
            step = cls(
                op,
                tuple(zip(words[::2], words[1::2], strict=True)),
                units,
                Access(access),
                key,
                version,
                payload,
                data[_PREFIX] if payload else 0,
            )
            step.pack(slots)
        except ValueError as exc:
            raise ProtocolError("invalid rank preparation") from exc
        return step, slots


def _allows_payload(phase: Phase, reply: bool, output: bool) -> bool:
    return (reply and output and phase == Phase.RUN) or (
        not reply and phase == Phase.PREPARE
    )


def _payload_start(raw: bytes, version: int, count: int) -> int:
    """Version 1 ends after the words. Version 2 appends a sized byte string."""
    end = _HEADER.size + count * 8
    if version == _VERSION and len(raw) == end:
        return end
    start = end + _LENGTH.size
    if (
        version == _WITH_PAYLOAD
        and start < len(raw) <= start + MAX_PAYLOAD
        and _LENGTH.unpack_from(raw, end)[0] == len(raw) - start
    ):
        return start
    raise ProtocolError("invalid payload version or length")


@dataclass(frozen=True, slots=True)
class Frame:
    seq: int
    phase: Phase
    data: Words = ()
    payload: bytes = b""

    def encode(self, replica: Replica, rank: int, *, reply: bool = False) -> bytes:
        if (
            type(rank) is not int
            or not 0 <= rank < replica.size
            or type(self.seq) is not int
            or not 0 <= self.seq < 1 << 64
            or not isinstance(self.phase, Phase)
            or len(self.data) > _MAX_WORDS
            or any(not _word(x) for x in self.data)
            or type(self.payload) is not bytes
            or len(self.payload) > MAX_PAYLOAD
        ):
            raise ProtocolError("invalid frame layout")
        if self.payload and not _allows_payload(
            self.phase, reply, rank == replica.output_rank
        ):
            raise ProtocolError("unexpected worker payload")
        code = int(self.phase) | (128 if reply else 0)
        control = _HEADER.pack(
            _WITH_PAYLOAD if self.payload else _VERSION,
            replica.replica_id,
            replica.epoch,
            self.seq,
            replica.size,
            replica.output_rank,
            rank,
            code,
            len(self.data),
        ) + struct.pack(f"!{len(self.data)}q", *self.data)
        if self.payload:
            return control + _LENGTH.pack(len(self.payload)) + self.payload
        return control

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
            (rid, epoch, size, out, peer)
            != (
                replica.replica_id,
                replica.epoch,
                replica.size,
                replica.output_rank,
                rank,
            )
            or bool(code & 128) != reply
            or count > _MAX_WORDS
        ):
            raise ProtocolError("invalid frame identity or length")
        try:
            phase = Phase(code & 127)
        except ValueError as exc:
            raise ProtocolError("invalid worker phase") from exc
        start = _payload_start(raw, version, count)
        if start < len(raw) and not _allows_payload(phase, reply, rank == out):
            raise ProtocolError("unexpected worker payload")
        return cls(
            seq, phase, struct.unpack_from(f"!{count}q", raw, _HEADER.size), raw[start:]
        )


def stale(raw: bytes, replica: Replica) -> bool:
    if len(raw) < _HEADER.size:
        return False
    version, rid, epoch, _, size, out, peer, code, count = _HEADER.unpack_from(raw)
    try:
        start = _payload_start(raw, version, count)
        phase = Phase(code & 127)
    except (ProtocolError, ValueError):
        return False
    return bool(
        rid == replica.replica_id
        and epoch != replica.epoch
        and size == replica.size
        and out == replica.output_rank
        and peer < size
        and code & 128
        and count <= _MAX_WORDS
        and (start == len(raw) or _allows_payload(phase, True, peer == out))
    )
