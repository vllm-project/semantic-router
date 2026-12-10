"""Decision topology: split by domain / complexity, merge, re-prioritise."""

from __future__ import annotations

import copy
import random
from typing import Any

from recipe_lab.rsi.configspace.space import pick_guided
from recipe_lab.rsi.configspace.docutil import (
    conditions,
    domain_signals,
    recipes,
)


def _rule(conds: list[dict[str, Any]]) -> dict[str, Any]:
    return {"operator": "AND", "conditions": conds}


class Rules:
    name = "rules"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list:
        return []

    def mutate(self, doc: dict[str, Any], ctx: Any, rng: random.Random) -> bool:
        if not ctx.allow_topology:
            return False
        recs = list(recipes(doc))
        if not recs:
            return False
        _, r = rng.choice(recs)
        ds = r.setdefault("decisions", [])
        if not ds:
            return False
        op = rng.choice(
            [
                "split_domain",
                "split_domain",
                "split_complexity",
                "merge",
                "reprioritise",
                "rebuild_domain",
            ]
        )
        if op == "rebuild_domain":
            return self._rebuild(r, ctx, rng)
        if op == "merge":
            tail = [d for d in ds if conditions(d)]
            if not tail:
                return False
            ds.remove(rng.choice(tail))
            return True
        if op == "reprioritise":
            if len(ds) < 2:
                return False
            a, b = rng.sample(ds, 2)
            a["priority"], b["priority"] = b.get("priority", 0), a.get("priority", 0)
            return a["priority"] != b["priority"]
        base = rng.choice(ds)
        if op == "split_domain":
            if not ctx.domain_labels:
                return False
            label = rng.choice(list(ctx.domain_labels))
            sigs = r.setdefault("signals", {}).setdefault("domains", [])
            if label not in {s.get("name") for s in domain_signals(r)}:
                sigs.append(
                    {"name": label, "labels": [label], "predicate": {"gte": 0.5}}
                )
            cond = {"type": "domain", "name": label}
        else:
            if not ctx.complexity_labels:
                return False
            label = rng.choice(list(ctx.complexity_labels))
            sigs = r.setdefault("signals", {}).setdefault("complexity", [])
            if "difficulty" not in {s.get("name") for s in sigs}:
                sigs.append({"name": "difficulty"})
            cond = {"type": "complexity", "name": "difficulty", "label": label}
        name = f"{base.get('name', 'd')}__{cond['name']}" + (
            f"_{cond.get('label')}" if "label" in cond else ""
        )
        if name in {d.get("name") for d in ds}:
            return False
        new = copy.deepcopy(base)
        guided = pick_guided(ctx, label, rng) if cond["type"] == "domain" else None
        if guided and rng.random() < 0.7:
            new["modelRefs"] = [{"model": guided}]
            new["algorithm"] = {"type": "static"}
        new["name"] = name
        new["priority"] = int(base.get("priority", 0)) + 10
        new["rules"] = _rule(conditions(base) + [cond])
        ds.append(new)
        return True

    @staticmethod
    def _rebuild(recipe: dict[str, Any], ctx: Any, rng: random.Random) -> bool:
        """Macro move: one guided decision per domain from evidence stats.

        Per domain pick argmax of ``quality - lam * cost / cost_ref`` (lam random),
        keep the lowest-priority existing decision as the catch-all.
        """
        labels = [d for d in ctx.domain_labels if d in ctx.stats]
        decs = recipe.get("decisions") or []
        glob = ctx.stats.get("*")
        if not labels or not decs or not glob:
            return False
        ref = sum(c for _, c in glob.values()) / len(glob) or 1.0
        lam = rng.choice([0.02, 0.05, 0.1, 0.2, 0.4])
        allowed = [m for m in ctx.models if m not in ctx.never_route]
        fallback = min(decs, key=lambda d: int(d.get("priority", 0)))
        fb = copy.deepcopy(fallback)
        fb.pop("rules", None)
        fb["name"] = fallback.get("name", "default")
        fb["priority"] = 0
        sigs = recipe.setdefault("signals", {}).setdefault("domains", [])
        have = {s.get("name") for s in sigs if isinstance(s, dict)}
        new_decs = []
        for lab in labels:
            table = {m: qc for m, qc in ctx.stats[lab].items() if m in allowed}
            if not table:
                continue
            m = max(table, key=lambda k: table[k][0] - lam * table[k][1] / ref)
            if lab not in have:
                sigs.append({"name": lab, "labels": [lab], "predicate": {"gte": 0.5}})
            new_decs.append(
                {
                    "name": f"{fb['name']}__{lab}",
                    "priority": 10,
                    "rules": _rule([{"type": "domain", "name": lab}]),
                    "modelRefs": [{"model": m}],
                    "algorithm": {"type": "static"},
                }
            )
        if not new_decs:
            return False
        recipe["decisions"] = new_decs + [fb]
        return True
