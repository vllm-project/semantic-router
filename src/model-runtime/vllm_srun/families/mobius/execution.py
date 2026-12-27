"""Opt-in in-process step execution for MOBIUS comparisons."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from functools import partial

from ...execution.local import LocalExecutor
from ...execution.planned import PlannedExecutor
from ...execution.steps import Step, execute_steps
from ...plugins.execution import BatchInput
from .family import MobiusItem, MobiusModel
from .planning import Branches, Segments
from .runner import MobiusRunner, Read


@dataclass(frozen=True, slots=True)
class _Work:
    items: list[MobiusItem]
    forward: Branches | Segments

    def slots(self) -> tuple[int, ...]:
        if isinstance(self.forward, Branches):
            return tuple(self.forward.picked)
        return tuple(i for i, _, _ in self.forward.reads)


def _plan(
    model: MobiusModel, items: list[MobiusItem]
) -> Generator[Step[_Work], tuple[Read, ...], None]:
    for forward in model.forwards(items):
        work = _Work(items, forward)
        yield Step(work, work.slots())


def _run_step(runner: MobiusRunner, work: _Work) -> list[tuple[int, Read]]:
    # Readout heads may finish in a different order. Keep their real item
    # indices when restoring the block order promised to the plan.
    out: dict[int, Read] = {}
    forward = work.forward
    runner.run_into(work.items, forward, out)
    order = work.slots()
    if len(out) != len(order):
        raise ValueError("unexpected number of MOBIUS readouts")
    return [(i, out[i]) for i in order]


def run_planned(model: MobiusModel, items: list[MobiusItem]) -> list[Read]:
    """Compare steps directly while already in the loaded model's device context."""
    return execute_steps(
        len(items), _plan(model, items), partial(_run_step, model.runner)
    )


def planned_executor(
    local: LocalExecutor[MobiusItem, Read],
) -> PlannedExecutor[MobiusItem, Read, _Work]:
    """Inject into a test scheduler without taking ownership of the loaded model."""
    model = local.model
    if not isinstance(model, MobiusModel):
        raise TypeError("MOBIUS steps require a MOBIUS model")

    def plan(
        batch: BatchInput[MobiusItem],
    ) -> Generator[Step[_Work], tuple[Read, ...], None]:
        # MOBIUS run_shared and run_approximate both delegate to run.
        return _plan(model, batch.items)

    return PlannedExecutor(local, plan, partial(_run_step, model.runner))
