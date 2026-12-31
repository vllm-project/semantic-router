"""Plugin configuration knobs (sample_rate, timeouts, budgets, thresholds)."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.configspace.docutil import decisions, recipes
from recipe_lab.rsi.configspace.params import Param


def _collect(conf: dict[str, Any], base: str, out: list[Param], domain: str) -> None:
    for k, v in conf.items():
        p = f"{base}.{k}"
        if isinstance(v, bool):
            out.append(Param(p, "bool", domain, v))
        elif isinstance(v, int) and not isinstance(v, bool):
            lo, hi = (
                (0, max(100, v * 4)) if "timeout" not in k else (50, max(5000, v * 4))
            )
            if "rate" in k or "frac" in k:
                lo, hi = 0, 1
            out.append(Param(p, "int", domain, v, float(lo), float(hi)))
        elif isinstance(v, float):
            lo, hi = (
                (0.0, 1.0)
                if any(x in k for x in ("rate", "threshold", "frac", "gte"))
                else (
                    min(v * 0.25, v - 1) if v else 0.0,
                    max(v * 4, 1.0),
                )
            )
            out.append(Param(p, "float", domain, v, float(lo), float(hi)))
        elif isinstance(v, dict):
            _collect(v, p, out, domain)


class Plugins:
    name = "plugins"
    requires = ("single_turn",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        out: list[Param] = []
        for rp, r in recipes(doc):
            for dp, d in decisions(r, rp):
                for i, plug in enumerate(d.get("plugins") or []):
                    if not isinstance(plug, dict):
                        continue
                    conf = plug.get("configuration") or {}
                    base = f"{dp}.plugins[{i}].configuration"
                    _collect(conf, base, out, self.name)
            # decision-level priority as its own searchable knob
            for dp, d in decisions(r, rp):
                if "priority" in d and isinstance(d["priority"], int):
                    out.append(
                        Param(
                            f"{dp}.priority",
                            "int",
                            self.name,
                            int(d["priority"]),
                            0.0,
                            100.0,
                        )
                    )
        return out
