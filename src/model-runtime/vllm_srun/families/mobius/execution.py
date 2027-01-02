"""Opt-in in-process step execution for a loaded MOBIUS model."""

from __future__ import annotations

from collections.abc import Generator
from functools import partial
from typing import Any

from ...execution.local import LocalExecutor
from ...execution.planned import LocalSteps, PlannedExecutor
from ...execution.steps import Step, StepResult, execute_steps
from ...plugins.base import LoadedModel
from ...plugins.execution import BatchInput
from .family import MobiusItem, MobiusModel
from .planning import Branches, Segments
from .runner import MobiusRunner, Read

Forward = Branches | Segments


def _plan(
    model: MobiusModel, items: list[MobiusItem]
) -> Generator[Step[Forward], None, None]:
    for forward in model.forwards(items):
        yield Step(forward, forward.slots())


def _run_step(runner: MobiusRunner, forward: Forward) -> StepResult[Read, None]:
    # Readout heads may finish in a different order. Keep their real item
    # indices when restoring the block order promised to the plan.
    out: dict[int, Read] = {}
    runner.run_into(forward, out)
    order = forward.slots()
    if len(out) != len(order):
        raise ValueError("unexpected number of MOBIUS readouts")
    return StepResult([(i, out[i]) for i in order], None)


def run_planned(model: MobiusModel, items: list[MobiusItem]) -> list[Read]:
    """Compare steps directly while already in the loaded model's device context."""
    return execute_steps(
        len(items), _plan(model, items), partial(_run_step, model.runner)
    )


def local_steps(
    model: LoadedModel[Any, Any],
) -> LocalSteps[MobiusItem, Read, Forward, None]:
    """Bind planning and readout to this load without taking ownership."""
    if not isinstance(model, MobiusModel):
        raise TypeError("MOBIUS steps require a MOBIUS model")

    def plan(
        batch: BatchInput[MobiusItem],
    ) -> Generator[Step[Forward], None, None]:
        # MOBIUS run_shared and run_approximate both delegate to run.
        return _plan(model, batch.items)

    return LocalSteps(model, plan, partial(_run_step, model.runner))


def planned_executor(
    local: LocalExecutor[MobiusItem, Read],
) -> PlannedExecutor[MobiusItem, Read, Forward, None]:
    """Borrow a local executor for direct comparisons."""
    steps = local_steps(local.model)
    return PlannedExecutor(local, steps.plan, steps.run_step)
