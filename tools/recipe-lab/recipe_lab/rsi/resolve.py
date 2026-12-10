"""IntentResolver: IntentSpec + defaults + inventory -> ResolvedGoal."""

from __future__ import annotations

from recipe_lab.rsi.defaults import get_profile
from recipe_lab.rsi.models import IntentSpec, InventorySnapshot, ResolvedGoal


def resolve_goal(intent: IntentSpec, inventory: InventorySnapshot) -> ResolvedGoal:
    if not inventory.models and not intent.models:
        # Discovery may be deferred; empty inventory is only fatal at bootstrap apply.
        pass
    eligible = inventory.eligible(intent.redlines.never_route)
    if inventory.models and not eligible:
        raise ValueError(
            "inventory empty after redlines.never_route; refuse to resolve goal"
        )

    profile = get_profile(intent.profile)
    constraints = dict(profile)
    constraints.update(intent.constraints or {})
    quality = (intent.constraints or {}).get("quality") or {}
    reliability = (intent.constraints or {}).get("reliability") or {}
    canary = ((intent.evaluation or {}).get("gates") or {}).get("canary") or {}

    goal = ResolvedGoal(
        intent_name=intent.name,
        profile=intent.profile,
        autonomy=intent.autonomy,
        constraints=constraints,
        objectives=dict(intent.objectives or {"primary": intent.profile}),
        inventory_digest=inventory.digest(),
        non_inferior_delta=float(
            quality.get("non_inferior_delta", profile["non_inferior_delta"])
        ),
        max_error_rate=float(
            reliability.get("max_error_rate", profile["max_error_rate"])
        ),
        canary_traffic_percent=float(
            canary.get("traffic_percent", profile["canary_traffic_percent"])
        ),
        canary_soak_minutes=int(
            canary.get("soak_minutes", profile["canary_soak_minutes"])
        ),
        min_quality=(
            float(quality["min_quality"])
            if quality.get("min_quality") is not None
            else None
        ),
    )
    goal.compute_digest()
    return goal
