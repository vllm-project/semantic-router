"""Compact FP32 readouts from the output rank, with host-side core calibration."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from ...execution.payload import Rows, RowValue
from ...execution.protocol import ProtocolError
from ...plugins.decisions import SUM_TOLERANCE
from .answers import tempered
from .family import MobiusItem
from .planning import Readout
from .runner import Read, Temperature, raw_probabilities, temperature_for
from .tp_codec import TextStep
from .tp_weights import Readouts, TextPackage


def validate_rows(
    reads: tuple[Readout, ...], positions: int, width: int, rows: Rows
) -> None:
    """A bad option or truncated pointer must fail the group before COMMIT."""
    if len(reads) != len(rows):
        raise ProtocolError("missing MOBIUS answer rows")
    for item, (slot, values) in zip(reads, rows, strict=True):
        size = item.options + (positions if item.pointer else 0)
        if (
            slot != item.slot
            or not isinstance(values, tuple)
            or len(values) != width
            or size > width
            or not all(0.0 <= v <= 1.0 for v in values[:size])
            or any(values[size:])
            # Only the option softmax is normalized. Pointer scores are
            # independent sigmoids and must stay out of the probability sum.
            or abs(sum(values[: item.options]) - 1.0) >= SUM_TOLERANCE
        ):
            raise ProtocolError("invalid MOBIUS answer row")


def read_rows(
    step: TextStep,
    package: TextPackage,
    readouts: Readouts,
    hidden: torch.Tensor,
    state_rows: torch.Tensor | None,
) -> Rows:
    """Use the actual bound heads. Only option and pointer probabilities leave the rank."""
    width = int(package.config["hidden_size"])
    positions = len(step.positions)
    if (
        hidden.shape != (len(step.reads), width)
        or (state_rows is None and positions)
        or (state_rows is not None and state_rows.shape != (positions, width))
    ):
        raise ProtocolError("incomplete MOBIUS hidden or state rows")
    core = [k for k, r in enumerate(step.reads) if r.extension is None]
    values: dict[int, list[float]] = {}
    if core:
        probs = raw_probabilities(
            hidden if len(core) == len(step.reads) else hidden[core],
            [step.reads[k] for k in core],
            readouts.readout,
            package.multiplier,
            package.softcap,
        )
        values.update(zip(core, probs, strict=True))
    rows: list[tuple[int, RowValue]] = []
    for k, item in enumerate(step.reads):
        if item.extension is None:
            row = values[k]
        else:
            heads = readouts.extensions[item.extension].heads
            row = heads.probabilities(hidden[k], item.options)
            if len(row) != item.options:
                raise ProtocolError("missing MOBIUS extension probabilities")
            if item.pointer and positions:
                assert state_rows is not None
                row.extend(heads.pointer(state_rows, hidden[k]))
        expected = item.options + (positions if item.pointer else 0)
        if len(row) != expected or expected > step.width:
            raise ProtocolError("incomplete MOBIUS readout")
        rows.append((item.slot, tuple(row) + (0.0,) * (step.width - expected)))
    return tuple(rows)


def restore(
    temperatures: Mapping[str, Temperature],
    items: list[MobiusItem],
    rows: list[RowValue],
) -> list[Read]:
    """Restore the local runner's result types in the original batch order."""
    results: list[Read] = []
    for item, row in zip(items, rows, strict=True):
        count = len(item.keys)
        length = len(item.state.reads) if item.pointer else 0
        if not isinstance(row, tuple) or len(row) < count + length:
            raise ProtocolError("truncated MOBIUS probabilities")
        options = list(row[:count])
        if item.extension is None:
            temp = temperature_for(temperatures, item.task_type, count)
            results.append(tempered(options, temp))
        else:
            pointer = list(row[count : count + length]) if length else None
            results.append((options, pointer))
    return results
