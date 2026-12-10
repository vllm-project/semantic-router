"""Candidate validation: schema shape and redlines (kept out of proposer plumbing)."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.models import Candidate, IntentSpec, path_matches_never_change


def schema_errors(doc: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    decs = R.decisions(doc)
    if not decs:
        return ["no decisions"]
    names = [d.get("name") for d in decs]
    if len(set(names)) != len(names):
        errs.append("duplicate decision names")
    for d in decs:
        if not R.model_names(d):
            errs.append(f"decision {d.get('name')} has empty modelRefs")
    return errs


def real_schema_errors(doc: dict[str, Any]) -> list[str]:
    """Shape checks for the real vllm-sr recipe schema (rules tree, signals, algorithm).

    Rejects placeholder or malformed rules so they never reach the router.
    """
    errs: list[str] = []
    rec = (doc.get("recipes") or [{}])[0]
    sig = rec.get("signals") or {}
    declared = {
        "domain": {
            s.get("name") for s in sig.get("domains") or [] if isinstance(s, dict)
        },
        "complexity": {
            s.get("name") for s in sig.get("complexity") or [] if isinstance(s, dict)
        },
    }

    for group, items in sig.items():
        for s in items if isinstance(items, list) else []:
            ms = s.get("model_scores") if isinstance(s, dict) else None
            if ms is not None and not (
                isinstance(ms, list)
                and all(
                    isinstance(e, dict) and "model" in e and "score" in e for e in ms
                )
            ):
                errs.append(
                    f"signals.{group}[{s.get('name')}]: model_scores must be a list of {{model, score}}"
                )

    def walk(node: Any, where: str) -> None:
        if not isinstance(node, dict):
            errs.append(f"{where}: rules node must be a mapping")
            return
        if "operator" in node:
            if str(node["operator"]).upper() not in {"AND", "OR", "NOT"}:
                errs.append(f"{where}: bad operator {node['operator']!r}")
            conds = node.get("conditions")
            if not isinstance(conds, list):
                errs.append(f"{where}: conditions must be a list")
                return
            for i, c in enumerate(conds):
                walk(c, f"{where}.conditions[{i}]")
            return
        t = node.get("type")
        if t in declared and node.get("name") not in declared[t]:
            errs.append(f"{where}: undeclared {t} signal {node.get('name')!r}")
        elif t not in declared:
            errs.append(f"{where}: unsupported condition type {t!r}")

    for d in R.decisions(doc):
        rules = d.get("rules")
        if rules not in (None, {}):
            walk(rules, f"decision {d.get('name')}.rules")
        algo = d.get("algorithm")
        if algo is not None and (not isinstance(algo, dict) or "type" not in algo):
            errs.append(f"decision {d.get('name')}: algorithm needs a type")
    return errs


class CandidateValidator:
    def __init__(self, extra_checks: tuple = ()) -> None:
        self.extra_checks = tuple(extra_checks)

    def validate(self, cand: Candidate, intent: IntentSpec) -> tuple[bool, str]:
        errs = schema_errors(cand.document)
        for check in self.extra_checks:
            errs.extend(check(cand.document))
        if errs:
            return False, "; ".join(errs)
        blocked = set(intent.redlines.never_route)
        for d in R.decisions(cand.document):
            bad = blocked.intersection(R.model_names(d))
            if bad:
                return False, f"never_route model in {d.get('name')}: {sorted(bad)}"
        for site in cand.sites:
            if path_matches_never_change(site.path, intent.redlines.never_change):
                return False, f"never_change path touched: {site.path}"
        return True, ""
