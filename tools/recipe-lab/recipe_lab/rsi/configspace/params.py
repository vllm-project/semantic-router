"""Typed, addressable knobs of a recipe document.

A ``Param`` is one concrete setting (a path in the document plus its legal
values). Domains discover Params from a document; algorithms (BO, evolution)
operate on Params without knowing what they mean.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

from recipe_lab.rsi.docpath import get_path, set_path


@dataclass(frozen=True)
class Param:
    path: str
    kind: str  # float | int | enum | bool
    domain: str
    default: Any
    lo: float | None = None
    hi: float | None = None
    choices: tuple[Any, ...] = ()
    risk: str = "low"  # low | medium | high
    requires: tuple[str, ...] = ()

    def read(self, doc: dict[str, Any]) -> Any:
        try:
            return get_path(doc, self.path)
        except (KeyError, IndexError, ValueError, TypeError):
            return self.default

    def with_value(self, doc: dict[str, Any], value: Any) -> dict[str, Any]:
        out = copy.deepcopy(doc)
        set_path(out, self.path, value)
        return out

    def clamp(self, value: Any) -> Any:
        if self.kind in ("float", "int"):
            v = min(self.hi, max(self.lo, float(value)))  # type: ignore[arg-type]
            return int(round(v)) if self.kind == "int" else round(v, 4)
        return value

    def perturb(self, current: Any, rng: random.Random) -> Any:
        if self.kind in ("float", "int"):
            span = float(self.hi) - float(self.lo)  # type: ignore[arg-type]
            return self.clamp(float(current) + rng.gauss(0.0, 0.15 * span))
        if self.kind == "bool":
            return not bool(current)
        others = [c for c in self.choices if c != current]
        return rng.choice(others) if others else current
