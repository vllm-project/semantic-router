"""Mutation operators over recipe documents (used by the evolutionary proposer)."""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from typing import Any

from recipe_lab.rsi.evolve import recipe as R


class RecipeOperators:
    def __init__(
        self,
        *,
        models: Sequence[str],
        cost_order: Sequence[str],
        domains: Sequence[str] = (),
        allow_topology: bool = False,
    ) -> None:
        self.models = list(models)
        self.cost_rank = {m: i for i, m in enumerate(cost_order or models)}
        self.domains = list(domains)
        self.allow_topology = allow_topology

    def _sorted(self, ms: Sequence[str]) -> list[str]:
        return sorted(ms, key=lambda m: self.cost_rank.get(m, len(self.cost_rank)))

    def mutate(
        self, doc: dict[str, Any], rng: random.Random
    ) -> tuple[dict[str, Any], str] | None:
        ops = ["add_model", "drop_model", "swap_model"]
        if R.tunables(doc):
            ops += ["perturb", "perturb"]
        if self.allow_topology:
            ops += ["split", "merge"]
        op = rng.choice(ops)
        out = copy.deepcopy(doc)
        decs = R.decisions(out)
        if not decs:
            return None
        fn = getattr(self, f"_op_{op}")
        ok = fn(out, decs, rng)
        return (out, op) if ok else None

    def _pick_decision(
        self, decs: list[dict[str, Any]], rng: random.Random
    ) -> dict[str, Any]:
        return rng.choice(decs)

    def _op_add_model(self, doc, decs, rng) -> bool:
        d = self._pick_decision(decs, rng)
        cur = R.model_names(d)
        pool = [m for m in self.models if m not in cur]
        if not pool:
            return False
        R.set_models(d, self._sorted([*cur, rng.choice(pool)]))
        return True

    def _op_drop_model(self, doc, decs, rng) -> bool:
        d = self._pick_decision(decs, rng)
        cur = R.model_names(d)
        if len(cur) <= 1:
            return False
        cur.remove(rng.choice(cur))
        R.set_models(d, cur)
        return True

    def _op_swap_model(self, doc, decs, rng) -> bool:
        d = self._pick_decision(decs, rng)
        cur = R.model_names(d)
        pool = [m for m in self.models if m not in cur]
        if not cur or not pool:
            return False
        cur.remove(rng.choice(cur))
        cur.append(rng.choice(pool))
        R.set_models(d, self._sorted(cur))
        return True

    def _op_perturb(self, doc, decs, rng) -> bool:
        tun = R.tunables(doc)
        if not tun:
            return False
        t = rng.choice(tun)
        d = self._pick_decision(decs, rng)
        name = d["name"]
        cur = R.get_param(doc, name, t.param, (t.lo + t.hi) / 2)
        new = min(t.hi, max(t.lo, cur + rng.gauss(0.0, 0.15 * (t.hi - t.lo))))
        if abs(new - cur) < 1e-9:
            return False
        d_path = d
        # nested assignment into the decision dict
        node = d_path
        keys = t.param.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = round(new, 4)
        return True

    def _covered(self, decs: list[dict[str, Any]]) -> set[str]:
        out: set[str] = set()
        for d in decs:
            out.update(R.decision_domains(d))
        return out

    def _op_split(self, doc, decs, rng) -> bool:
        free = [dom for dom in self.domains if dom not in self._covered(decs)]
        if not free:
            return False
        dom = rng.choice(free)
        base = decs[-1]  # catch-all is last by convention
        new = copy.deepcopy(base)
        new["name"] = f"domain_{dom}"
        new["rules"] = [{"signal_type": "domain", "signal_name": dom}]
        doc["recipes"][0]["decisions"].insert(len(decs) - 1, new)
        return True

    def _op_merge(self, doc, decs, rng) -> bool:
        specific = [d for d in decs[:-1] if d.get("rules")]
        if not specific:
            return False
        victim = rng.choice(specific)
        doc["recipes"][0]["decisions"] = [d for d in decs if d is not victim]
        return True
