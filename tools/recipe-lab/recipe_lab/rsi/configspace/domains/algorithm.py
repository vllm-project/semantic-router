"""Selection algorithm per decision: type switch plus per-type parameters."""

from __future__ import annotations

import random
from typing import Any

from recipe_lab.rsi.configspace.docutil import algo_type, decisions, recipes
from recipe_lab.rsi.configspace.params import Param

TYPES = ("static", "multi_factor", "escalate", "systemone", "ratings", "random")


def default_block(kind: str) -> dict[str, Any]:
    if kind == "multi_factor":
        return {
            "type": kind,
            "multi_factor": {"weights": {"quality": 0.5, "cost": 0.5}},
        }
    if kind == "escalate":
        return {
            "type": kind,
            "escalate": {"order": "cost", "accept": {"systemone": {"gte": 0.7}}},
        }
    if kind == "systemone":
        return {"type": kind, "systemone": {"accept": {"gte": 0.55}}}
    if kind == "ratings":
        return {"type": kind, "ratings": {"margin": 0.0}}
    if kind == "random":
        return {"type": kind}
    return {"type": "static"}


class AlgorithmDomain:
    name = "algorithm"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        out: list[Param] = []
        for rp, r in recipes(doc):
            for dp, d in decisions(r, rp):
                t = algo_type(d)
                if t == "multi_factor":
                    for k in ("quality", "cost"):
                        out.append(
                            Param(
                                f"{dp}.algorithm.multi_factor.weights.{k}",
                                "float",
                                self.name,
                                0.5,
                                0.0,
                                1.0,
                            )
                        )
                elif t == "escalate":
                    out.append(
                        Param(
                            f"{dp}.algorithm.escalate.accept.systemone.gte",
                            "float",
                            self.name,
                            0.7,
                            0.3,
                            0.95,
                        )
                    )
                elif t == "systemone":
                    out.append(
                        Param(
                            f"{dp}.algorithm.systemone.accept.gte",
                            "float",
                            self.name,
                            0.55,
                            0.2,
                            0.95,
                        )
                    )
                elif t == "ratings":
                    out.append(
                        Param(
                            f"{dp}.algorithm.ratings.margin",
                            "float",
                            self.name,
                            0.0,
                            -0.3,
                            0.5,
                        )
                    )
        return out

    def mutate(self, doc: dict[str, Any], ctx: Any, rng: random.Random) -> bool:
        items = [
            (d, algo_type(d)) for rp, r in recipes(doc) for _, d in decisions(r, rp)
        ]
        if not items:
            return False
        d, cur = rng.choice(items)
        new = rng.choice([t for t in TYPES if t != cur])
        d["algorithm"] = default_block(new)
        return True
