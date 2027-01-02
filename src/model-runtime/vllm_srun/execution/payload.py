"""CPU worker readouts. Only the designated output rank sends final rows."""

from __future__ import annotations

import math
import struct

from .protocol import FP32_BYTES, MAX_PAYLOAD, ProtocolError, Words

RowValue = int | tuple[float, ...]
Rows = tuple[tuple[int, RowValue], ...]


def _layout(width: int, count: int) -> struct.Struct:
    if width <= 0 or width * max(1, count) * FP32_BYTES > MAX_PAYLOAD:
        raise ProtocolError("invalid worker readout shape")
    return struct.Struct(f"!{width}f")


def pack_rows(rows: Rows, slots: Words, width: int) -> tuple[Words, bytes]:
    if len(rows) != len(slots) or any(type(i) is not int for i, _ in rows):
        raise ProtocolError("invalid worker output rows")
    if not width:
        words: list[int] = []
        for slot, value in rows:
            if type(value) is not int:
                raise ProtocolError("expected integer worker output")
            words.extend((slot, value))
        return tuple(words), b""

    if tuple(i for i, _ in rows) != slots:
        raise ProtocolError("unexpected vector output slots")
    layout = _layout(width, len(slots))
    data = bytearray(len(slots) * layout.size)
    for index, (_, vector) in enumerate(rows):
        if (
            not isinstance(vector, tuple)
            or len(vector) != width
            or any(type(x) is not float or not math.isfinite(x) for x in vector)
        ):
            raise ProtocolError("invalid FP32 worker output")
        try:
            layout.pack_into(data, index * layout.size, *vector)
        except OverflowError as exc:
            raise ProtocolError("worker output outside FP32 range") from exc
    return (width, *slots), bytes(data)


def unpack_rows(words: Words, payload: bytes, slots: Words, width: int) -> Rows:
    if not width:
        if payload or len(words) != 2 * len(slots):
            raise ProtocolError("invalid integer worker output")
        return tuple(zip(words[::2], words[1::2], strict=True))

    layout = _layout(width, len(slots))
    if words != (width, *slots) or len(payload) != layout.size * len(slots):
        raise ProtocolError("invalid vector output layout")
    rows: list[tuple[int, RowValue]] = []
    for slot, vector in zip(slots, layout.iter_unpack(payload), strict=True):
        if not all(map(math.isfinite, vector)):
            raise ProtocolError("non-finite FP32 worker output")
        rows.append((slot, vector))
    return tuple(rows)
