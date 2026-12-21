"""Autonomy graduation checks for RSI auto mode."""

from __future__ import annotations

from dataclasses import dataclass

from recipe_lab.rsi.models import AutonomyMode, GraduationRequirements, IntentSpec


@dataclass
class GraduationState:
    shadow_days: float = 0.0
    canary_successes: int = 0
    rollback_rate_7d: float = 0.0
    open_require_human: int = 0
    # when the shadow run that shadow_days counts from passed first (UTC)
    shadow_since: str = ""

    def to_dict(self) -> dict:
        return {
            "shadow_days": self.shadow_days,
            "canary_successes": self.canary_successes,
            "rollback_rate_7d": self.rollback_rate_7d,
            "open_require_human": self.open_require_human,
            "shadow_since": self.shadow_since,
        }


@dataclass
class GraduationDecision:
    allowed: bool
    reasons: list[str]

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "reasons": self.reasons}


def check_graduation(
    intent: IntentSpec,
    state: GraduationState,
    *,
    target: AutonomyMode = AutonomyMode.AUTO,
) -> GraduationDecision:
    """Fail closed: auto is refused until all graduation bits pass."""
    if target not in (AutonomyMode.AUTO, AutonomyMode.CANARY):
        return GraduationDecision(True, [])

    req: GraduationRequirements = intent.graduation
    reasons: list[str] = []
    if state.shadow_days < req.require_shadow_days:
        reasons.append(
            f"shadow_days {state.shadow_days} < require_shadow_days {req.require_shadow_days}"
        )
    if (
        target == AutonomyMode.AUTO
        and state.canary_successes < req.require_canary_successes
    ):
        reasons.append(
            "canary_successes "
            f"{state.canary_successes} < require_canary_successes {req.require_canary_successes}"
        )
    if state.rollback_rate_7d > req.max_rollback_rate_7d:
        reasons.append(
            f"rollback_rate_7d {state.rollback_rate_7d} > max {req.max_rollback_rate_7d}"
        )
    if state.open_require_human > 0:
        reasons.append(f"open require_human findings: {state.open_require_human}")
    return GraduationDecision(allowed=not reasons, reasons=reasons)
