"""Read-only walkers over the real recipe document shape (shared by domains)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def recipes(doc: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for i, r in enumerate(doc.get("recipes") or []):
        if isinstance(r, dict):
            name = r.get("name")
            yield (f"recipes[name={name}]" if name else f"recipes[{i}]"), r


def decisions(
    recipe: dict[str, Any], rpath: str
) -> Iterator[tuple[str, dict[str, Any]]]:
    for i, d in enumerate(recipe.get("decisions") or []):
        if isinstance(d, dict):
            name = d.get("name")
            yield (
                f"{rpath}.decisions[name={name}]" if name else f"{rpath}.decisions[{i}]"
            ), d


def conditions(decision: dict[str, Any]) -> list[dict[str, Any]]:
    rules = decision.get("rules") or {}
    conds = rules.get("conditions") or []
    return [c for c in conds if isinstance(c, dict)]


def models_of(decision: dict[str, Any]) -> list[str]:
    out = []
    for ref in decision.get("modelRefs") or []:
        m = ref.get("model") if isinstance(ref, dict) else None
        if m:
            out.append(m)
    return out


def algo_type(decision: dict[str, Any]) -> str:
    return str((decision.get("algorithm") or {}).get("type") or "static")


def domain_signals(recipe: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        s
        for s in (recipe.get("signals") or {}).get("domains") or []
        if isinstance(s, dict)
    ]
