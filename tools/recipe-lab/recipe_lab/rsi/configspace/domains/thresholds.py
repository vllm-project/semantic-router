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
                    gte = (s.get("predicate") or {}).get("gte")
                    if group == "domains" or gte is not None:
                        out.append(
                            Param(
                                f"{rp}.signals.{group}[name={s['name']}].predicate.gte",
                                "float",
                                self.name,
                                0.5 if gte is None else float(gte),
                                0.1,
                                0.95,
                            )
                        )
            for dp, d in decisions(r, rp):
                for i, c in enumerate(conditions(d)):
                    if c.get("type") in ("domain", "complexity") and "predicate" in c:
                        out.append(
                            Param(
                                f"{dp}.rules.conditions[{i}].predicate.gte",
                                "float",
                                self.name,
                                0.5,
                                0.15,
                                0.9,
                            )
                        )
        return out
