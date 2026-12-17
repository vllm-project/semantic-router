"""A small, total view of a recipe: what to serve per domain, and how.

The d3 proposer answers questions about this view; ``apply_policy`` turns the
answers back into a real recipe in the router's own schema. The view does not
restrict the search space (any model, any domain, cascade or not, any gate):
it is only the bridge between yes/no/choice answers and a recipe document.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT = "*"  # pseudo-domain: the default decision (no domain rule matched)
GATES = (0.5, 0.7, 0.85)
WEIGHTS = {
    "cost_first": (0.3, 0.7),
    "balanced": (0.5, 0.5),
    "quality_first": (0.7, 0.3),
}


@dataclass(frozen=True)
class DomPol:
    model: str
    fallback: str | None = None  # not None => cascade model -> fallback
    gate: float = 0.7


@dataclass
class Policy:
    doms: dict[str, DomPol] = field(default_factory=dict)
    weights: str | None = None  # key of WEIGHTS for the default decision

    def copy(self) -> Policy:
        return Policy(dict(self.doms), self.weights)

    def key(self) -> tuple:
        return (tuple(sorted((d, p) for d, p in self.doms.items())), self.weights)


def _recipe(doc: dict[str, Any]) -> dict[str, Any]:
    recs = doc.get("recipes") or [{}]
    return recs[0] if recs and isinstance(recs[0], dict) else {}


def _domain_of_rules(node: Any) -> str | None:
    if not isinstance(node, dict):
        return None
    if node.get("type") == "domain":
        return str(node.get("name"))
    for c in node.get("conditions") or []:
        r = _domain_of_rules(c)
        if r:
            return r
    return None


def policy_from_doc(doc: dict[str, Any]) -> Policy:
    """Read the per-domain decisions the view understands; ignore the rest."""
    pol = Policy()
    for d in _recipe(doc).get("decisions") or []:
        if not isinstance(d, dict):
            continue
        rules = d.get("rules") or {}
        if d.get("name") == "default" and not rules:
            refs = [
                r.get("model")
                for r in d.get("modelRefs") or []
                if isinstance(r, dict) and r.get("model")
            ]
            algo = d.get("algorithm") or {}
            if algo.get("type") == "static" and len(refs) == 1:
                pol.doms[DEFAULT] = DomPol(refs[0])
            elif algo.get("type") == "escalate" and len(refs) == 2:
                gate = float(
                    ((algo.get("escalate") or {}).get("accept") or {})
                    .get("systemone", {})
                    .get("gte", 0.7)
                )
                pol.doms[DEFAULT] = DomPol(refs[0], refs[1], gate)
            continue
        conds = rules.get("conditions") or []
        dom = _domain_of_rules(rules)
        if not dom or len(conds) != 1 or conds[0].get("type") != "domain":
            continue
        refs = [
            r.get("model")
            for r in d.get("modelRefs") or []
            if isinstance(r, dict) and r.get("model")
        ]
        if not refs:
            continue
        algo = d.get("algorithm") or {}
        if algo.get("type") == "escalate" and len(refs) >= 2:
            gate = float(
                ((algo.get("escalate") or {}).get("accept") or {})
                .get("systemone", {})
                .get("gte", 0.7)
            )
            pol.doms[dom] = DomPol(refs[0], refs[1], gate)
        else:
            pol.doms[dom] = DomPol(refs[0])
    for d in _recipe(doc).get("decisions") or []:
        w = (
            ((d.get("algorithm") or {}).get("multi_factor") or {}).get("weights")
        ) or {}
        if d.get("name") == "default" and w:
            pair = (float(w.get("quality", 0.5)), float(w.get("cost", 0.5)))
            for k, v in WEIGHTS.items():
                if abs(v[0] - pair[0]) < 1e-6:
                    pol.weights = k
    return pol


def _decision(dom: str, p: DomPol) -> dict[str, Any]:
    refs = [{"model": p.model}]
    if p.fallback and p.fallback != p.model:
        refs.append({"model": p.fallback})
        algo: dict[str, Any] = {
            "type": "escalate",
            "escalate": {
                "order": "cost",
                "accept": {"systemone": {"gte": float(p.gate)}},
            },
        }
    else:
        algo = {"type": "static"}
    if dom == DEFAULT:
        return {"name": "default", "priority": 0, "modelRefs": refs, "algorithm": algo}
    return {
        "name": dom,
        "priority": 10,
        "rules": {
            "operator": "AND",
            "conditions": [{"type": "domain", "name": dom}],
        },
        "modelRefs": refs,
        "algorithm": algo,
    }


def apply_policy(
    doc: dict[str, Any], pol: Policy, domains: Sequence[str]
) -> dict[str, Any]:
    """Return ``doc`` with ``pol`` written into it; everything else is kept."""
    out = copy.deepcopy(doc)
    recs = out.setdefault("recipes", [{}])
    if not recs:
        recs.append({})
    rec = recs[0]
    decs = [d for d in rec.get("decisions") or [] if isinstance(d, dict)]
    names = {d.get("name") for d in decs}
    by_dom = {dom: _decision(dom, p) for dom, p in pol.doms.items()}
    if DEFAULT in by_dom:
        by_dom["default"] = by_dom.pop(DEFAULT)
    new: list[dict[str, Any]] = []
    for d in decs:
        n = d.get("name")
        if n in by_dom:
            new.append(by_dom.pop(n))
        else:
            new.append(d)
    new = list(by_dom.values()) + new if by_dom else new
    # the flat default decision keeps serving whatever no domain rule claims
    for d in new:
        if d.get("name") == "default" and pol.weights in WEIGHTS:
            wq, wc = WEIGHTS[pol.weights]
            algo = d.setdefault("algorithm", {})
            if algo.get("type") == "multi_factor":
                algo["multi_factor"] = {"weights": {"quality": wq, "cost": wc}}
    rec["decisions"] = new
    sig = rec.setdefault("signals", {})
    have = {s.get("name") for s in sig.get("domains") or [] if isinstance(s, dict)}
    add = [
        {"name": dom, "labels": [dom], "predicate": {"gte": 0.5}}
        for dom in pol.doms
        if dom != DEFAULT and dom not in have and dom in set(domains)
    ]
    if add:
        sig["domains"] = list(sig.get("domains") or []) + add
    del names
    return out
