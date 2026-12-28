"""Surgical document mutation helpers shared by proposers and adapters."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from recipe_lab.rsi.docpath import set_path
from recipe_lab.rsi.models import CandidateSite


def _normalize(path: str, value: Any) -> Any:
    if path.endswith("modelRefs") and isinstance(value, list):
        return [{"model": m} if isinstance(m, str) else m for m in value]
    return value


def _apply_legacy(doc: dict[str, Any], site: CandidateSite) -> None:
    """Bootstrap-shaped fallback: first recipe, first decision."""
    if site.path.endswith("modelRefs") and isinstance(site.to_value, list):
        recipes = doc.get("recipes") or []
        decisions = (recipes[0].get("decisions") or []) if recipes else []
        if decisions:
            decisions[0]["modelRefs"] = _normalize(site.path, site.to_value)
    if "adaptations.mode" in site.path:
        recipes = doc.get("recipes") or []
        decisions = (recipes[0].get("decisions") or []) if recipes else []
        if decisions:
            decisions[0].setdefault("adaptations", {})["mode"] = site.to_value


def apply_sites(
    document: dict[str, Any], sites: Sequence[CandidateSite]
) -> dict[str, Any]:
    doc = copy.deepcopy(document)
    for site in sites:
        try:
            set_path(
                doc, site.path, _normalize(site.path, copy.deepcopy(site.to_value))
            )
        except (KeyError, IndexError, ValueError):
            _apply_legacy(doc, site)
    return doc
