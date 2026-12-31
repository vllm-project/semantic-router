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
Feedback = TypeVar("Feedback")


class InvalidPlanError(ValueError):
    """Host slot validation failed between steps, with no dispatch in flight."""


@dataclass(frozen=True, slots=True)
class Step(Generic[Payload]):
    """One runner call and the item slots it must produce, in runner order."""

    payload: Payload
    slots: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StepResult(Generic[Result, Feedback]):
    """Final item rows and independent feedback for the next planning decision."""

    rows: Sequence[tuple[int, Result]]
    feedback: Feedback


def execute_steps(
    count: int,
    steps: Generator[Step[Payload], Feedback, None],
    run: Callable[[Payload], StepResult[Result, Feedback]],
) -> list[Result]:
    """Validate each step before advancing the plan. Publish only a complete batch.

    A step can report feedback without completing an item. A
    runner may compute a value once and explicitly return it for several
    slots. None is a legitimate result, so track completion separately.
    """
    return execute_ordered(count, steps, lambda step: run(step.payload))


def execute_ordered(
    count: int,
    steps: Generator[Step[Payload], Feedback, None],
    dispatch: Callable[[Step[Payload]], StepResult[Result, Feedback]],
    confirm: Callable[[], None] | None = None,
) -> list[Result]:
    """Confirm a staged step only after validating the returned slot order."""
    results: dict[int, Result] = {}
    previous: Feedback | None = None
    try:
        while True:
            try:
                step = next(steps) if previous is None else steps.send(previous)
            except StopIteration:
                break
            if any(
                type(slot) is not int or not 0 <= slot < count or slot in results
                for slot in step.slots
            ) or len(set(step.slots)) != len(step.slots):
                raise InvalidPlanError(
                    "invalid or repeated output slot in execution plan"
                )
            reply = dispatch(step)
            rows = tuple(reply.rows)
            slots = tuple(slot for slot, _ in rows)
            if slots != step.slots or any(type(slot) is not int for slot in slots):
                raise ValueError("runner output slots do not match the execution plan")
            if confirm is not None:
                confirm()
            results.update(rows)
            previous = reply.feedback
    except BaseException as failure:
        # The scheduler must still see the original device fault or cancellation.
        try:
            steps.close()
        except BaseException as cleanup:
            raise failure from cleanup
        raise
    if len(results) != count:
        raise InvalidPlanError("execution plan did not complete every input")
    return [results[i] for i in range(count)]
