"""Candidate validation: schema shape and redlines (kept out of proposer plumbing)."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.docpath import get_path
from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.models import Candidate, IntentSpec, path_matches_never_change

_ABSENT = object()

# Rule condition ``type`` → signals group key in the recipe.
_RULE_TYPE_TO_SIGNAL = {
    "domain": "domains",
    "complexity": "complexity",
    "keyword": "keywords",
    "keywords": "keywords",
    "fact_check": "fact_check",
    "systemone": "systemone",
    "jailbreak": "jailbreak",
    "language": "language",
    "context": "context",
    "agent": "agent",
    "pii": "pii",
    "user_feedback": "user_feedbacks",
    "user_feedbacks": "user_feedbacks",
    "turn_relation": "turn_relation",
    "modality": "modality",
    "input_modality": "input_modality",
    "hallucination": "hallucination",
    "refusal": "refusal",
    "safety": "safety",
    "conversation": "conversation",
    "metadata": "metadata",
    "role_bindings": "role_bindings",
}
# Router builtins that may appear without a dedicated signals[] entry.
_RULE_TYPES_EXTRA = {"projection", "authz"}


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

    Aligns with production signal groups (not only domain/complexity), so a
    fullblood starting config can be searched without false rejects.
    """
    errs: list[str] = []
    rec = (doc.get("recipes") or [{}])[0]
    sig = rec.get("signals") or {}
    named_by_group: dict[str, set[Any]] = {}
    for group, items in sig.items():
        names: set[Any] = set()
        for s in items if isinstance(items, list) else []:
            if isinstance(s, dict) and s.get("name") is not None:
                names.add(s.get("name"))
        named_by_group[str(group)] = names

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
        if t is None:
            errs.append(f"{where}: condition missing type")
            return
        t = str(t)
        if t in _RULE_TYPES_EXTRA:
            return
        group = _RULE_TYPE_TO_SIGNAL.get(t, t)
        names = named_by_group.get(group) or named_by_group.get(t) or set()
        known = (
            t in _RULE_TYPE_TO_SIGNAL or group in named_by_group or t in named_by_group
        )
        if not known:
            errs.append(f"{where}: unsupported condition type {t!r}")
            return
        nm = node.get("name")
        # Known type but missing/undeclared signal name (incl. empty signals{}).
        if nm is not None and nm not in names:
            errs.append(f"{where}: undeclared {t} signal {nm!r}")

    for d in R.decisions(doc):
        rules = d.get("rules")
        if rules not in (None, {}):
            walk(rules, f"decision {d.get('name')}.rules")
        algo = d.get("algorithm")
        if algo is not None and (not isinstance(algo, dict) or "type" not in algo):
            errs.append(f"decision {d.get('name')}: algorithm needs a type")
    return errs


def doc_validation_errors(doc: dict[str, Any]) -> list[str]:
    """Same checks live CandidateValidator runs on the document body."""
    return schema_errors(doc) + real_schema_errors(doc)


def ensure_decision_models(
    doc: dict[str, Any],
    models: list[str] | tuple[str, ...] | None,
    *,
    never_route: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Fill empty modelRefs so every decision is routable. Returns (doc, changed)."""
    blocked = set(never_route or ())
    fallback = [m for m in (models or []) if m not in blocked]
    if not fallback:
        return doc, False
    changed = False
    for d in R.decisions(doc):
        if not R.model_names(d):
            R.set_models(d, [fallback[0]])
            changed = True
    return doc, changed


def _locked_value(doc: dict[str, Any], rule: str) -> Any:
    try:
        return get_path(doc, rule[:-2] if rule.endswith(".*") else rule)
    except (KeyError, IndexError, TypeError, ValueError):
        return _ABSENT


class CandidateValidator:
    def __init__(self, extra_checks: tuple = ()) -> None:
        self.extra_checks = tuple(extra_checks)

    def validate(
        self,
        cand: Candidate,
        intent: IntentSpec,
        parent: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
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
        # A site can sit above a locked path (diff_sites stops at a named list
        # whose entries changed), so compare the locked content itself.
        if parent is not None:
            for rule in intent.redlines.never_change:
                if rule and _locked_value(parent, rule) != _locked_value(
                    cand.document, rule
                ):
                    return False, f"never_change path changed: {rule}"
        return True, ""
