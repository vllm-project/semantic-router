"""Per-domain model_scores consumed by the static selector."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.configspace.docutil import (
    algo_type,
    conditions,
    decisions,
    models_of,
    recipes,
)
from recipe_lab.rsi.configspace.params import Param


class ModelScores:
    name = "model_scores"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        out: list[Param] = []
        for rp, r in recipes(doc):
            bound: dict[str, set[str]] = {}
            for _, d in decisions(r, rp):
                if algo_type(d) != "static":
                    continue
                for c in conditions(d):
                    if c.get("type") == "domain" and c.get("name"):
                        bound.setdefault(c["name"], set()).update(models_of(d))
            for dom, models in bound.items():
                for m in sorted(models):
                    out.append(
                        Param(
                            f"{rp}.signals.domains[name={dom}].model_scores[model={m}].score",
                            "float",
                            self.name,
                            1.0,
                            0.0,
                            1.0,
                        )
                    )
        return out
