"""Walk a recipe document and expose every numeric / bool leaf as a Param.

Covers knobs that dedicated domains have not named yet (plugin floats,
timeouts, priorities, predicates other than gte, etc.) so BO/evolve can
search the whole recipe, not a hand-picked subset.
"""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.configspace.docutil import recipes
from recipe_lab.rsi.configspace.params import Param

# Paths we never auto-tune: identity / wiring / text blobs.
_SKIP_KEYS = frozenset(
    {
        "name",
        "labels",
        "description",
        "type",
        "model",
        "provider",
        "endpoint",
        "protocol",
        "currency",
        "address",
        "cert_file",
        "key_file",
        "apis",
        "model_names",
        "recipe",
        "provider_model_id",
        "backend_refs",
    }
)
_SKIP_PREFIX = (
    "listeners",
    "providers",
    "entrypoints",
    "global",
    "evaluation",
    "version",
    "tag",
)


def _bounds(key: str, val: float) -> tuple[float, float]:
    k = key.lower()
    if "timeout" in k or k.endswith("_ms"):
        return (50.0, max(5000.0, float(val) * 4))
    if "priority" in k:
        return (0.0, 100.0)
    if any(
        x in k
        for x in (
            "rate",
            "threshold",
            "gte",
            "gt",
            "lte",
            "lt",
            "weight",
            "coverage",
            "frac",
        )
    ):
        return (0.0, 1.0)
    if "arity" in k or "n_" in k or k.endswith("_n"):
        return (1.0, max(16.0, float(val) * 4))
    lo = min(float(val) * 0.25, float(val) - 1.0) if val else 0.0
    hi = max(float(val) * 4.0, float(val) + 1.0, 1.0)
    if lo > hi:
        lo, hi = hi, lo
    return (lo, hi)


class GenericKnobs:
    name = "generic_knobs"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        out: list[Param] = []
        seen: set[str] = set()
        for rp, r in recipes(doc):
            self._walk(r, rp, out, seen)
        # also walk bare document recipes if recipes() already covered them
        if not out and isinstance(doc.get("recipes"), list):
            for i, r in enumerate(doc["recipes"]):
                if isinstance(r, dict):
                    self._walk(r, f"recipes[{i}]", out, seen)
        return out

    def _walk(self, obj: Any, path: str, out: list[Param], seen: set[str]) -> None:
        if any(path.startswith(p) for p in _SKIP_PREFIX):
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in _SKIP_KEYS:
                    continue
                p = f"{path}.{k}"
                if isinstance(v, bool):
                    if p not in seen:
                        seen.add(p)
                        out.append(Param(p, "bool", self.name, v, risk="low"))
                elif isinstance(v, int) and not isinstance(v, bool):
                    if p not in seen:
                        seen.add(p)
                        lo, hi = _bounds(k, float(v))
                        out.append(Param(p, "int", self.name, v, lo, hi, risk="low"))
                elif isinstance(v, float):
                    if p not in seen:
                        seen.add(p)
                        lo, hi = _bounds(k, v)
                        out.append(Param(p, "float", self.name, v, lo, hi, risk="low"))
                else:
                    self._walk(v, p, out, seen)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                if isinstance(item, dict) and item.get("name"):
                    self._walk(item, f"{path}[name={item['name']}]", out, seen)
                else:
                    self._walk(item, f"{path}[{i}]", out, seen)
