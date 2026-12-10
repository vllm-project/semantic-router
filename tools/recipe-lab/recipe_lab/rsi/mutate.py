"""Surgical document mutation helpers shared by proposers and adapters."""

from __future__ import annotations

import copy
from typing import Any, Sequence

from recipe_lab.rsi.models import CandidateSite


def apply_sites(document: dict[str, Any], sites: Sequence[CandidateSite]) -> dict[str, Any]:
    doc = copy.deepcopy(document)
    for site in sites:
        if site.path.endswith("modelRefs") and isinstance(site.to_value, list):
            recipes = doc.get("recipes") or []
            if recipes:
                decisions = recipes[0].get("decisions") or []
                if decisions:
                    decisions[0]["modelRefs"] = [
                        {"model": m} if isinstance(m, str) else m for m in site.to_value
                    ]
        if "adaptations.mode" in site.path:
            recipes = doc.get("recipes") or []
            if recipes:
                decisions = recipes[0].get("decisions") or []
                if decisions:
                    decisions[0].setdefault("adaptations", {})["mode"] = site.to_value
        if site.path.endswith("learning.adaptation.strategy"):
            doc.setdefault("global", {}).setdefault("router", {}).setdefault(
                "learning", {}
            ).setdefault("adaptation", {})["strategy"] = site.to_value
    return doc
