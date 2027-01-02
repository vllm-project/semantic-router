"""Layer freeze policy for recipe, system, and model RSI campaigns."""

from __future__ import annotations

from typing import Any

from cli.rsi.planes import plane_for_layer

LAYERS = ("recipe", "system", "model")

_MUTABLE = {
    "recipe": ("config",),
    "system": ("source",),
    "model": ("adapter",),
}
_FROZEN = {
    "recipe": ("source", "model", "adapter", "data", "measure"),
    "system": ("config", "model", "adapter", "data", "measure"),
    "model": ("source", "config", "data", "measure"),
}


def normalize_layer(layer: str) -> str:
    value = (layer or "system").strip().lower()
    if value not in LAYERS:
        raise ValueError("layer must be recipe, system, or model")
    return value


def declare_scope(layer: str, identity: dict[str, Any]) -> dict[str, Any]:
    chosen = normalize_layer(layer)
    frozen = {
        name: identity.get(f"{name}_digest") or identity.get(_digest_key(name), "")
        for name in _FROZEN[chosen]
    }
    return {
        "layer": chosen,
        "plane": plane_for_layer(chosen),
        "mutable": list(_MUTABLE[chosen]),
        "frozen": list(_FROZEN[chosen]),
        "frozen_digests": frozen,
    }


def enforce_scope(scope: dict[str, Any], identity: dict[str, Any]) -> None:
    layer = normalize_layer(str(scope.get("layer") or "system"))
    expected = scope.get("frozen_digests") or {}
    for name in _FROZEN[layer]:
        current = identity.get(_digest_key(name), "")
        previous = expected.get(name, "")
        if previous and current != previous:
            raise ValueError(f"{layer} layer froze {name}, but its digest changed")


def _digest_key(name: str) -> str:
    return {
        "source": "source_digest",
        "config": "config_digest",
        "model": "model_digest",
        "adapter": "adapter_digest",
        "data": "data_digest",
        "measure": "measure_digest",
    }[name]
