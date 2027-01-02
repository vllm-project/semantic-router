"""Opt-in batch execution for a family that can describe its local steps."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Generic, TypeVar

from ..plugins.base import ItemT, LoadedModel, ResultT
from ..plugins.execution import BatchInput
from .local import LocalExecutor
from .steps import Feedback, Step, StepResult, execute_steps

Payload = TypeVar("Payload")


@dataclass(frozen=True, slots=True)
class LocalSteps(Generic[ItemT, ResultT, Payload, Feedback]):
    """Batch computation for a single load. The owner supplies the device context."""

    model: LoadedModel[ItemT, ResultT]
    plan: Callable[[BatchInput[ItemT]], Generator[Step[Payload], Feedback, None]]
    run_step: Callable[[Payload], StepResult[ResultT, Feedback]]

    def run(self, batch: BatchInput[ItemT]) -> list[ResultT]:
        return execute_steps(len(batch.items), self.plan(batch), self.run_step)


class PlannedExecutor(
    LocalExecutor[ItemT, ResultT], Generic[ItemT, ResultT, Payload, Feedback]
):
    """Borrow an existing local executor's model and device context.

    Construct explicitly for comparisons. The planner sees the full batch
    mode, while the runner sees only the payload of the current step.
    """

    def __init__(
        self,
        local: LocalExecutor[ItemT, ResultT],
        plan: Callable[[BatchInput[ItemT]], Generator[Step[Payload], Feedback, None]],
        run_step: Callable[[Payload], StepResult[ResultT, Feedback]],
    ) -> None:
        super().__init__(
            local.model, local.execute, steps=LocalSteps(local.model, plan, run_step)
        )
