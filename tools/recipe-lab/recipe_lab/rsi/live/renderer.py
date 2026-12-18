"""Embed the evolved recipe into the operator's own router config.

RSI only evolves the recipe. Listeners, providers, pricing and global settings
stay exactly as the operator wrote them, so the written file is a complete
router config. Without a base config the recipe document is written as is.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

RECIPE_NAME = "rsi"
CANARY_RECIPE = "rsi~canary"


INTERNAL_RECIPE = "rsi-internal"
INTERNAL_ALIAS = "vllm-sr/rsi-internal"


def rank_internal(
    models: list[str],
    records: list[dict[str, Any]],
    *,
    min_n: int = 4,
    floor: float = 0.6,
) -> list[str]:
    """Preference order for the internal recipe, learned from its own labeled calls.

    ``models`` is cheapest first. Without evidence the strongest goes first.
    Once a model has ``min_n`` labeled calls with a good_fit rate of at least
    ``floor``, the cheapest such model goes first and the rest follow strongest
    first as fallbacks.
    """
    from recipe_lab.rsi.live.canary import served_quality

    stats: dict[str, list[float]] = {}
    for r in records:
        q = served_quality(r)
        if q is not None and r.get("selected_model") in models:
            stats.setdefault(r["selected_model"], []).append(q)
    for m in models:
        ys = stats.get(m, [])
        if len(ys) >= min_n and sum(ys) / len(ys) >= floor:
            return [m] + [x for x in reversed(models) if x != m]
    return list(reversed(models))


def internal_recipe(models: list[str], *, explore: float = 0.3) -> dict[str, Any]:
    """The recipe RSI's own language-model calls use: preference order + shadow explore.

    It is a separate recipe, so the evolved document never rewrites it. The first
    modelRef is the preferred one (cold start: strongest; later: cheapest that
    has proven itself). Shadow copies sample the remaining models so the
    preference order keeps getting labeled evidence.
    """
    models = list(models)
    plugin: dict[str, Any] = {
        "type": "router_replay",
        "configuration": {"enabled": True},
    }
    if len(models) > 1 and explore > 0:
        plugin["configuration"]["shadow"] = {
            "models": models[1 : 1 + 8],
            "sample_rate": float(explore),
            "budget": {"max_estimated_tokens": 4000},
        }
    return {
        "name": INTERNAL_RECIPE,
        "decisions": [
            {
                "name": "default",
                "priority": 0,
                # preference order, first wins; cold start is the strongest model
                "modelRefs": [{"model": m} for m in models],
                "algorithm": {"type": "static"},
                "plugins": [plugin],
            }
        ],
    }


def _sanitize_live_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Normalize RSI recipe fields to strict live Go router schema before apply."""
    rec = copy.deepcopy(recipe)
    for d in rec.get("decisions") or []:
        if not isinstance(d, dict):
            continue
        algo = d.get("algorithm")
        if not isinstance(algo, dict):
            continue
        kind = str(algo.get("type") or "")
        if kind == "escalate":
            esc = algo.setdefault("escalate", {})
            if esc.get("order") not in ("size", "cost"):
                esc["order"] = "size"
            acc = esc.setdefault("accept", {})
            if isinstance(acc, dict) and "systemone" in acc:
                s1 = acc.pop("systemone") or {}
                gte = float(s1.get("gte", 0.72)) if isinstance(s1, dict) else 0.72
                acc.setdefault("confidence", {"method": "hybrid", "gte": gte})
                if isinstance(acc.get("confidence"), dict):
                    acc["confidence"].setdefault("method", "hybrid")
                    acc["confidence"]["gte"] = gte
            # Ensure escalate has at least 2 candidates if minimum_candidates is set.
            if len(d.get("modelRefs") or []) < 2:
                algo["type"] = "static"
                algo.pop("escalate", None)
                algo.pop("minimum_candidates", None)
        if kind == "systemone":
            s1 = algo.get("systemone")
            if isinstance(s1, dict):
                s1.pop("accept", None)
            if not isinstance(s1, dict) or not s1.get("instructions"):
                algo["type"] = "static"
                algo.pop("systemone", None)
        if kind in ("static", "multi_factor"):
            d.pop("output_contract_spec", None)
            d.pop("output_contract", None)
            d.pop("candidateIterations", None)
        d.pop("selection", None)
    return rec


def render_router_config(
    base: dict[str, Any],
    document: dict[str, Any],
    internal_models: Any = None,
    *,
    explore: float = 0.3,
    canary_document: dict[str, Any] | None = None,
    canary_percent: float = 0.0,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    src = (document.get("recipes") or [{}])[0]
    recipe = _sanitize_live_recipe(
        {k: v for k, v in src.items() if k not in ("name", "public_models")}
    )
    recipe["name"] = RECIPE_NAME
    recipes = [
        r
        for r in cfg.get("recipes", [])
        if r.get("name") not in (RECIPE_NAME, CANARY_RECIPE)
    ]
    cfg["recipes"] = [*recipes, recipe]
    eps = cfg.setdefault("entrypoints", [])
    chat_eps = [
        e for e in eps if isinstance(e, dict) and e.get("api") in (None, "", "chat")
    ]
    non_internal_chat = [
        e
        for e in chat_eps
        if e.get("recipe") != INTERNAL_RECIPE
        and INTERNAL_ALIAS not in (e.get("model_names") or [])
    ]
    ep = next(
        (
            e
            for e in chat_eps
            if e.get("recipe") == RECIPE_NAME
            or any(
                isinstance(t, dict) and t.get("recipe") == RECIPE_NAME
                for t in (e.get("targets") or [])
            )
        ),
        None,
    )
    if ep is None:
        ep = next((e for e in non_internal_chat if e.get("default") is True), None)
    if ep is None:
        ep = next(
            (
                e
                for e in non_internal_chat
                if "vllm-sr/auto" in (e.get("model_names") or [])
            ),
            None,
        )
    if ep is None and len(non_internal_chat) == 1:
        ep = non_internal_chat[0]
    if ep is None:
        ep = {"model_names": ["vllm-sr/auto"], "recipe": RECIPE_NAME}
        eps.append(ep)
    if not any(isinstance(e, dict) and e.get("default") is True for e in eps):
        ep["default"] = True
    if canary_document is not None and canary_percent > 0:
        c_src = (canary_document.get("recipes") or [{}])[0]
        canary_rec = _sanitize_live_recipe(
            {k: v for k, v in c_src.items() if k not in ("name", "public_models")}
        )
        canary_rec["name"] = CANARY_RECIPE
        cfg["recipes"].append(canary_rec)
        w = max(1, min(99, round(canary_percent)))
        base_w = 100 - w
        ep.pop("recipe", None)
        ep["targets"] = [
            {"recipe": RECIPE_NAME, "weight": base_w},
            {"recipe": CANARY_RECIPE, "weight": w},
        ]
    else:
        ep.pop("targets", None)
        ep["recipe"] = RECIPE_NAME
    if callable(internal_models):
        internal_models = internal_models()
    elif internal_models:
        internal_models = list(reversed(internal_models))  # given cheapest first
    if internal_models:
        cfg["recipes"] = [
            r for r in cfg["recipes"] if r.get("name") != INTERNAL_RECIPE
        ] + [internal_recipe(internal_models, explore=explore)]
        if not any(INTERNAL_ALIAS in (e.get("model_names") or []) for e in eps):
            eps.append({"model_names": [INTERNAL_ALIAS], "recipe": INTERNAL_RECIPE})
    return cfg


def load_base(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
