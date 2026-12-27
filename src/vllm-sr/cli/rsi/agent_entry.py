"""Prepare an optimizer-gateway config that publishes vllm-sr/rsi-agent."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from cli.config_recipe_scopes import DEFAULT_ENTRYPOINT_MODEL, add_recipe
from cli.config_yaml import safe_load_router_config
from cli.parser import parse_user_config_data
from cli.validator import validate_user_config

RSI_AGENT_MODEL = "vllm-sr/rsi-agent"
RSI_AGENT_RECIPE = "rsi-agent"


def prepare_agent_config(source: Path, destination: Path) -> dict[str, Any]:
    document = safe_load_router_config(source.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise ValueError("config root must be a mapping")
    updated = copy.deepcopy(document)
    _ensure_agent_recipe(updated)
    _ensure_agent_entrypoint(updated)
    parsed = parse_user_config_data(updated, log_summary=False)
    errors = validate_user_config(parsed, log_summary=False)
    if errors:
        raise ValueError("; ".join(error.message for error in errors))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(updated, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return {
        "model": RSI_AGENT_MODEL,
        "recipe": RSI_AGENT_RECIPE,
        "config_path": str(destination.resolve()),
        "default_entrypoint": DEFAULT_ENTRYPOINT_MODEL,
    }


def _ensure_agent_recipe(document: dict[str, Any]) -> None:
    recipes = document.setdefault("recipes", [])
    if any(
        isinstance(recipe, dict) and recipe.get("name") == RSI_AGENT_RECIPE
        for recipe in recipes
    ):
        return
    template = _default_recipe(recipes)
    recipe = copy.deepcopy(template)
    recipe["name"] = RSI_AGENT_RECIPE
    add_recipe(document, recipe)


def _ensure_agent_entrypoint(document: dict[str, Any]) -> None:
    entrypoints = document.setdefault("entrypoints", [])
    for entry in entrypoints:
        if not isinstance(entry, dict):
            continue
        names = entry.get("model_names") or []
        if RSI_AGENT_MODEL in names:
            entry["recipe"] = RSI_AGENT_RECIPE
            return
    entrypoints.append(
        {
            "model_names": [RSI_AGENT_MODEL],
            "recipe": RSI_AGENT_RECIPE,
        }
    )


def _default_recipe(recipes: list[Any]) -> dict[str, Any]:
    for recipe in recipes:
        if isinstance(recipe, dict) and recipe.get("name") == "default":
            return recipe
    for recipe in recipes:
        if isinstance(recipe, dict):
            return recipe
    raise ValueError("config has no recipe to clone for rsi-agent")
