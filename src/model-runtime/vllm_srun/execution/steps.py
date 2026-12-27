"""Ordered in-process work for one borrowed batch.

A slot is an index in this call's input list. The payload owns any finer
mapping (e.g. several readout positions forming a single item result).
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

Payload = TypeVar("Payload")
Result = TypeVar("Result")


@dataclass(frozen=True, slots=True)
class Step(Generic[Payload]):
    """One runner call and the item slots it must produce, in runner order."""

    payload: Payload
    slots: tuple[int, ...]


def execute_steps(
    count: int,
    steps: Generator[Step[Payload], tuple[Result, ...], None],
    run: Callable[[Payload], Sequence[tuple[int, Result]]],
) -> list[Result]:
    """Validate each step before advancing the plan. Publish only a complete batch.

    The plan can use the last step's results to choose its next step. A
    runner may compute a value once and explicitly return it for several
    slots. None is a legitimate result, so track completion separately.
    """
    results: dict[int, Result] = {}
    previous: tuple[Result, ...] | None = None
    try:
        while True:
            try:
                step = next(steps) if previous is None else steps.send(previous)
            except StopIteration:
                break
            if len(set(step.slots)) != len(step.slots) or any(
                slot < 0 or slot >= count or slot in results for slot in step.slots
            ):
                raise ValueError("invalid or repeated output slot in execution plan")
            # Validate and deliver the same view even for a mutable runner buffer.
            rows = tuple(run(step.payload))
            if tuple(slot for slot, _ in rows) != step.slots:
                raise ValueError("runner output slots do not match the execution plan")
            results.update(rows)
            previous = tuple(value for _, value in rows)
    finally:
        steps.close()
    if len(results) != count:
        raise ValueError("execution plan did not complete every input")
    return [results[i] for i in range(count)]
