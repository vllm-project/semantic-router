"""Opt-in batch execution for a family that can describe its local steps."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from functools import partial
from typing import Generic, TypeVar

from ..plugins.base import ItemT, ResultT
from ..plugins.execution import BatchInput, RunControl
from .local import LocalExecutor
from .steps import Step, execute_steps

Payload = TypeVar("Payload")


class PlannedExecutor(LocalExecutor[ItemT, ResultT], Generic[ItemT, ResultT, Payload]):
    """Borrow an existing local executor's model and device context.

    Construct explicitly for comparisons. The planner sees the full batch
    mode, while the runner sees only the payload of the current step.
    """

    def __init__(
        self,
        local: LocalExecutor[ItemT, ResultT],
        plan: Callable[
            [BatchInput[ItemT]], Generator[Step[Payload], tuple[ResultT, ...], None]
        ],
        run_step: Callable[[Payload], Sequence[tuple[int, ResultT]]],
    ) -> None:
        super().__init__(local.model, local.execute)
        self._plan = plan
        self._run_step = run_step

    def run(self, batch: BatchInput[ItemT], control: RunControl) -> list[ResultT]:
        work = control.wrap(partial(self._run_plan, batch))
        return work() if control.nested else self.execute(work)

    def _run_plan(self, batch: BatchInput[ItemT]) -> list[ResultT]:
        return execute_steps(len(batch.items), self._plan(batch), self._run_step)
