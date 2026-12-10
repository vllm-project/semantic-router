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


def render_router_config(base: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    src = (document.get("recipes") or [{}])[0]
    recipe = {k: v for k, v in src.items() if k not in ("name", "public_models")}
    recipe["name"] = RECIPE_NAME
    recipes = [r for r in cfg.get("recipes", []) if r.get("name") != RECIPE_NAME]
    cfg["recipes"] = recipes + [recipe]
    eps = cfg.setdefault("entrypoints", [])
    if not any(e.get("recipe") == RECIPE_NAME for e in eps):
        eps.append({"model_names": ["vllm-sr/auto"], "recipe": RECIPE_NAME, "default": True})
    return cfg


def load_base(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
