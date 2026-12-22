"""Signal thresholds: domain / complexity predicate.gte gates."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.configspace.docutil import conditions, decisions, recipes
from recipe_lab.rsi.configspace.params import Param


class SignalThresholds:
    name = "signal_thresholds"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        out: list[Param] = []
        for rp, r in recipes(doc):
            for group, items in (r.get("signals") or {}).items():
                for s in items if isinstance(items, list) else []:
                    if not isinstance(s, dict) or not s.get("name"):
                        continue
                    pred = s.get("predicate") or {}
                    for key in ("gte", "gt", "lte", "lt"):
                        if key in pred or (group == "domains" and key == "gte"):
                            cur = pred.get(key)
                            out.append(
                                Param(
                                    f"{rp}.signals.{group}[name={s['name']}].predicate.{key}",
                                    "float",
                                    self.name,
                                    0.5 if cur is None else float(cur),
                                    0.05,
                                    0.99,
                                )
                            )
                            break
                    for key in (
                        "threshold",
                        "bm25_threshold",
                        "ngram_threshold",
                        "min_coverage",
                        "timeout_ms",
                    ):
                        if (
                            key in s
                            and isinstance(s[key], (int, float))
                            and not isinstance(s[key], bool)
                        ):
                            kind = (
                                "int"
                                if isinstance(s[key], int) and "timeout" in key
                                else ("int" if isinstance(s[key], int) else "float")
                            )
                            lo, hi = (50.0, 5000.0) if "timeout" in key else (0.0, 1.0)
                            out.append(
                                Param(
                                    f"{rp}.signals.{group}[name={s['name']}].{key}",
                                    kind,
                                    self.name,
                                    s[key],
                                    lo,
                                    hi,
                                )
                            )
            for dp, d in decisions(r, rp):
                for i, c in enumerate(conditions(d)):
                    pred = c.get("predicate") or {}
                    for key in ("gte", "gt", "lte", "lt"):
                        if key in pred:
                            out.append(
                                Param(
                                    f"{dp}.rules.conditions[{i}].predicate.{key}",
                                    "float",
                                    self.name,
                                    float(pred[key]),
                                    0.05,
                                    0.99,
                                )
                            )
        return out
