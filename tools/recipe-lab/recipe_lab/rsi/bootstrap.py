"""BootstrapRecipe generator -> Version 0."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import IntentSpec, InventorySnapshot, ResolvedGoal, Version


def rank_by_prior_cost(
    models: list[str], cost_order: list[str] | None = None
) -> list[str]:
    if not cost_order:
        return list(models)
    rank = {m: i for i, m in enumerate(cost_order)}
    return sorted(models, key=lambda m: rank.get(m, len(rank)))


def render_learning_block(intent: IntentSpec) -> dict[str, Any]:
    sl = intent.short_loop
    return {
        "enabled": sl.enabled,
        "adaptation": {
            "enabled": True,
            "strategy": sl.strategy,
            "candidate_set": sl.candidate_set,
        },
        "protection": {
            "enabled": True,
            "scope": "conversation",
        },
    }


def build_bootstrap_document(
    intent: IntentSpec,
    inventory: InventorySnapshot,
) -> dict[str, Any]:
    models = inventory.eligible(intent.redlines.never_route)
    if not models:
        raise ValueError("cannot bootstrap: no eligible models after denylist")
    ordered = rank_by_prior_cost(models, inventory.cost_order or models)
    model_refs = [{"model": m} for m in ordered]
    providers = []
    for p in intent.providers:
        providers.append(
            {
                "name": p.name,
                "base_url": p.base_url,
            }
        )
    decision: dict[str, Any] = {
        "name": "default",
        "priority": 0,
        "modelRefs": model_refs,
        # score-based choice among all eligible models; the loop specializes it
        "algorithm": {
            "type": "multi_factor",
            "multi_factor": {"weights": {"quality": 0.5, "cost": 0.5}},
        },
        "adaptations": {
            "mode": intent.short_loop.default_adaptation_mode,
        },
    }
    for t in intent.long_loop.tunables:
        node = decision
        keys = str(t["param"]).split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = float(t.get("init", (float(t["lo"]) + float(t["hi"])) / 2))
    # Minimal v0.5-ish shape: one recipe, one decision, learning on.
    doc: dict[str, Any] = {
        "global": {
            "router": {
                "learning": render_learning_block(intent),
            }
        },
        "providers": providers,
        "recipes": [
            {
                "name": "rsi_bootstrap",
                "public_models": ["vllm-sr/rsi-auto"],
                "decisions": [decision],
            }
        ],
        "metadata": {
            "rsi": {
                "kind": "BootstrapRecipe",
                "inventory_models": ordered,
                "tunables": [
                    {"param": t["param"], "lo": float(t["lo"]), "hi": float(t["hi"])}
                    for t in intent.long_loop.tunables
                ],
            }
        },
    }
    return doc


def bootstrap_version(
    intent: IntentSpec,
    inventory: InventorySnapshot,
    goal: ResolvedGoal,
) -> Version:
    document = build_bootstrap_document(intent, inventory)
    version = Version(
        id=new_id("ver"),
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest=goal.digest,
        document=document,
        traffic_mode="full",
        traffic_percent=100.0,
        rollback_target=None,
    )
    from recipe_lab.rsi.models import _stable_digest

    version.config_digest = _stable_digest(document)
    return version
