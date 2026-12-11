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


INTERNAL_RECIPE = "rsi-internal"
INTERNAL_ALIAS = "vllm-sr/rsi-internal"


def internal_recipe(models: list[str]) -> dict[str, Any]:
    """The recipe RSI's own language-model calls use: strongest declared model first.

    It is a separate recipe, so the evolved document never rewrites it; the
    router's own online learning picks among the models from the outcomes of
    that traffic.
    """
    return {
        "name": INTERNAL_RECIPE,
        "decisions": [{
            "name": "default", "priority": 0,
            # cold start: the strongest model (declared cheapest first, so the last)
            "modelRefs": [{"model": m} for m in reversed(models)],
            "algorithm": {"type": "static"},
            "plugins": [{"type": "router_replay", "configuration": {"enabled": True}}],
        }],
    }


def render_router_config(
    base: dict[str, Any], document: dict[str, Any], internal_models: list[str] | None = None
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    src = (document.get("recipes") or [{}])[0]
    recipe = {k: v for k, v in src.items() if k not in ("name", "public_models")}
    recipe["name"] = RECIPE_NAME
    recipes = [r for r in cfg.get("recipes", []) if r.get("name") != RECIPE_NAME]
    cfg["recipes"] = recipes + [recipe]
    eps = cfg.setdefault("entrypoints", [])
    if not any(e.get("recipe") == RECIPE_NAME for e in eps):
        eps.append({"model_names": ["vllm-sr/auto"], "recipe": RECIPE_NAME, "default": True})
    if internal_models:
        cfg["recipes"] = [r for r in cfg["recipes"] if r.get("name") != INTERNAL_RECIPE] + [
            internal_recipe(internal_models)
        ]
        if not any(INTERNAL_ALIAS in (e.get("model_names") or []) for e in eps):
            eps.append({"model_names": [INTERNAL_ALIAS], "recipe": INTERNAL_RECIPE})
    return cfg


def load_base(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
