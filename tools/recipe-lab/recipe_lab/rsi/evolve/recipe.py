"""Recipe-document conventions the evolve package relies on.

* ``recipes[0].decisions`` is an ordered list; the first matching decision wins
  and a decision without ``rules`` is the catch-all.
* ``decision.modelRefs`` is a list of ``{"model": name}``.
* ``decision.rules`` entries may be ``{"signal_type": "domain", "signal_name": d}``.
* ``metadata.rsi.tunables`` lists bounded numeric parameters that exist on every
  decision: ``[{"param": "selection.margin", "lo": -0.3, "hi": 0.5}]``.

A backend adapter decides how these map onto a real router; this module only
reads and edits the document.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from recipe_lab.rsi.docpath import get_path, set_path


@dataclass(frozen=True)
class Tunable:
    param: str
    lo: float
    hi: float


def recipe_name(doc: dict[str, Any]) -> str:
    recipes = doc.get("recipes") or []
    return str(recipes[0].get("name", "")) if recipes else ""


def decisions(doc: dict[str, Any]) -> list[dict[str, Any]]:
    recipes = doc.get("recipes") or []
    return list(recipes[0].get("decisions") or []) if recipes else []


def model_names(decision: dict[str, Any]) -> list[str]:
    return [
        r.get("model") if isinstance(r, dict) else str(r)
        for r in (decision.get("modelRefs") or [])
    ]


def set_models(decision: dict[str, Any], models: Sequence[str]) -> None:
    decision["modelRefs"] = [{"model": m} for m in models]


def decision_domains(decision: dict[str, Any]) -> list[str]:
    out = []
    for rule in decision.get("rules") or []:
        if isinstance(rule, dict) and rule.get("signal_type") == "domain":
            out.append(str(rule.get("signal_name")))
    return out


def tunables(doc: dict[str, Any]) -> list[Tunable]:
    raw = ((doc.get("metadata") or {}).get("rsi") or {}).get("tunables") or []
    return [Tunable(str(t["param"]), float(t["lo"]), float(t["hi"])) for t in raw]


def decision_path(doc: dict[str, Any], decision_name: str, param: str = "") -> str:
    base = f"recipes[name={recipe_name(doc)}].decisions[name={decision_name}]"
    return f"{base}.{param}" if param else base


def get_param(
    doc: dict[str, Any], decision_name: str, param: str, default: float = 0.0
) -> float:
    try:
        return float(get_path(doc, decision_path(doc, decision_name, param)))
    except (KeyError, IndexError, ValueError, TypeError):
        return default


def with_param(
    doc: dict[str, Any], decision_name: str, param: str, value: float
) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    set_path(out, decision_path(out, decision_name, param), value)
    return out
