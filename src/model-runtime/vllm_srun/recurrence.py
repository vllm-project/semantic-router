"""Recurrent depth: blocks of decoder layers that run more than once, with a damped step and no new weights.

A package names it (``recurrence`` in ``decision_config.json``): ``blocks``,
half-open layer ranges in depth order; ``steps``, one number per pass; and
``scope``. With F a block's layers in order, each pass is

    x <- x + step * (F(x) - x)

computed in FP32 and rounded once to the stream's dtype (step 1 is F(x)
itself). Every pass starts the gated-delta layers again, a state from zeros
and a question block from its state, so the layout stays state-once:

- ``all``: states and questions make every pass. In pass k a question reads
  what its state left in pass k.
- ``questions``: a state makes one plain pass, as without the loop, and each
  layer keeps what the state left in it. Every pass of a
  question reads that, so later passes hold no state rows.

Families read it from a package and hand it to the engine in the backbone's
config (``recurrence``); ``engines/native/models/recurrence.py`` runs it.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

ALL = "all"
QUESTIONS = "questions"
SCOPES = (ALL, QUESTIONS)


@dataclass(frozen=True)
class Recurrence:
    blocks: tuple[tuple[int, int], ...]
    steps: tuple[float, ...]
    scope: str = ALL

    @classmethod
    def read(cls, value: Any, layers: int) -> Recurrence | None:
        """A config's ``recurrence`` checked against a stack of ``layers`` layers; None when it names none."""
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {"blocks", "steps", "scope"}:
            raise ValueError("recurrence needs blocks, steps and scope")
        blocks = tuple((int(start), int(stop)) for start, stop in value["blocks"])
        steps = tuple(float(step) for step in value["steps"])
        end = 0
        for start, stop in blocks:
            if not end <= start < stop <= layers:
                raise ValueError(
                    f"recurrence blocks {list(blocks)} must be disjoint, in depth order and within {layers} layers"
                )
            end = stop
        if not blocks or not steps:
            raise ValueError("recurrence needs at least one block and one step")
        if not all(math.isfinite(step) and 0 < step <= 1 for step in steps):
            raise ValueError(f"recurrence steps {list(steps)} must be in (0, 1]")
        if value["scope"] not in SCOPES:
            raise ValueError(f"recurrence scope must be one of {SCOPES}")
        return cls(blocks, steps, str(value["scope"]))

    @property
    def questions_only(self) -> bool:
        return self.scope == QUESTIONS

    def stages(self, layers: int) -> Iterator[tuple[int, int, bool]]:
        """The stack as (first layer, end, looped) runs in depth order."""
        at = 0
        for start, stop in self.blocks:
            if at < start:
                yield at, start, False
            yield start, stop, True
            at = stop
        if at < layers:
            yield at, layers, False
