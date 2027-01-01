"""Candidate model set / ordering per decision (modelRefs)."""

from __future__ import annotations

import random
from typing import Any

from recipe_lab.rsi.configspace.docutil import conditions, decisions, models_of, recipes
from recipe_lab.rsi.configspace.space import pick_guided


class ModelSets:
    name = "modelsets"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list:
        return []

    def mutate(self, doc: dict[str, Any], ctx: Any, rng: random.Random) -> bool:
        ds = [d for rp, r in recipes(doc) for _, d in decisions(r, rp)]
        if not ds:
            return False
        d = rng.choice(ds)
        cur = models_of(d)
        pool0 = [m for m in ctx.models if m not in ctx.never_route]
        if not cur and pool0:
            # Never search from an empty model set: seed then mutate.
            d["modelRefs"] = [{"model": pool0[0]}]
            cur = models_of(d)
        if ctx.stats and rng.random() < 0.4:
            dom = next(
                (c.get("name") for c in conditions(d) if c.get("type") == "domain"),
                None,
            )
            g = pick_guided(ctx, dom, rng)
            if g and g not in cur:
                d["modelRefs"] = [{"model": g}] + [
                    {"model": m} for m in cur[:1] if rng.random() < 0.5 and m != g
                ]
                return True
        pool = [m for m in ctx.models if m not in ctx.never_route]
        absent = [m for m in pool if m not in cur]
        ops = []
        if absent:
            ops.append("add")
        if len(cur) > 1:
            ops += ["drop", "swap", "reorder"]
        if not ops:
            return False
        op = rng.choice(ops)
        new = list(cur)
        if op == "add":
            new.insert(rng.randrange(len(new) + 1), rng.choice(absent))
        elif op == "drop":
            new.pop(rng.randrange(len(new)))
        elif op == "swap" and absent:
            new[rng.randrange(len(new))] = rng.choice(absent)
        else:
            rng.shuffle(new)
        if new == cur or not new:
            return False
        d["modelRefs"] = [{"model": m} for m in new]
        return True
