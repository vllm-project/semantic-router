"""The improver's tunable settings as one small declarative file.

Everything here changes how the search is run, never what is safe: the gate,
the red lines and the config schema are not part of the policy.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# name -> (low, high); int fields are rounded
BOUNDS: dict[str, tuple[float, float]] = {
    "conf": (0.55, 0.95),  # d3 answers at least this sure are applied without A/B
    "reserve_frac": (0.2, 0.8),  # share of the budget kept for BO and evolution
    "max_ab_frac": (0.03, 0.25),  # share of the budget d3 may spend on A/B checks
    "bo_n_init": (1, 6),
    "bo_n_iter": (1, 8),
    "ga_pop": (4, 16),
    "ga_offspring": (4, 16),
    "top_k": (1, 4),
}
_INTS = {"bo_n_init", "bo_n_iter", "ga_pop", "ga_offspring", "top_k"}


@dataclass(frozen=True)
class ImproverPolicy:
    conf: float = 0.75
    reserve_frac: float = 0.5
    max_ab_frac: float = 0.125
    bo_n_init: int = 2
    bo_n_iter: int = 3
    ga_pop: int = 8
    ga_offspring: int = 8
    top_k: int = 3

    def clipped(self) -> "ImproverPolicy":
        vals: dict[str, Any] = {}
        for k, (lo, hi) in BOUNDS.items():
            v = min(max(float(getattr(self, k)), lo), hi)
            vals[k] = int(round(v)) if k in _INTS else v
        return ImproverPolicy(**vals)

    def max_ab(self, budget: int) -> int:
        return max(2, int(round(budget * self.max_ab_frac)))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ImproverPolicy":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known}).clipped()

    @classmethod
    def load(cls, path: str | Path) -> "ImproverPolicy":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(p)
