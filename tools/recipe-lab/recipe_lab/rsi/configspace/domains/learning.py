"""Online-adaptation and session-protection knobs.

Declared here so the space is complete. They are only searched when the
replay backend declares the capability: 'online' (per-request sampling over a
live stream) or 'session' (multi-turn). A single-turn dataset cannot score
them, so the space drops them instead of guessing.
"""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.configspace.docutil import decisions, recipes
from recipe_lab.rsi.configspace.params import Param


class Learning:
    name = "learning"
    requires = ("online",)

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        out = []
        for rp, r in recipes(doc):
            for dp, d in decisions(r, rp):
                if isinstance(d.get("adaptations"), dict):
                    out.append(
                        Param(
                            f"{dp}.adaptations.mode",
                            "enum",
                            self.name,
                            "observe",
                            choices=("observe", "apply"),
                            risk="medium",
                        )
                    )
        return out


class Protection:
    name = "protection"
    requires = ("session",)

    BASE = "global.router.learning.protection.tuning"

    def params(self, doc: dict[str, Any], ctx: Any) -> list[Param]:
        b = self.BASE
        return [
            Param(
                f"{b}.switch_margin", "float", self.name, 0.1, 0.0, 0.4, risk="medium"
            ),
            Param(
                f"{b}.stability_weight",
                "float",
                self.name,
                1.0,
                0.2,
                3.0,
                risk="medium",
            ),
            Param(
                f"{b}.min_turns_before_switch", "int", self.name, 1, 0, 4, risk="medium"
            ),
            Param(
                f"{b}.idle_timeout_seconds",
                "int",
                self.name,
                900,
                60,
                3600,
                risk="medium",
            ),
        ]
