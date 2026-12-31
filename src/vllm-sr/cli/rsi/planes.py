"""Three RSI planes and the campaign layer each plane owns."""

from __future__ import annotations

from typing import Any

LAYERS = ("recipe", "system", "model")
PLANES = ("routing", "system", "model")

_LAYER_PLANE = {
    "recipe": "routing",
    "system": "system",
    "model": "model",
}
_PLANE_LAYER = {plane: layer for layer, plane in _LAYER_PLANE.items()}
_PLANE_OWNER = {
    "routing": "recipe-lab",
    "system": "vllm-sr rsi",
    "model": "vllm-sr rsi",
}
_PLANE_CADENCE = {
    "routing": "continuous",
    "system": "episodic",
    "model": "episodic",
}


def normalize_layer_name(layer: str) -> str:
    value = (layer or "system").strip().lower()
    if value not in LAYERS:
        raise ValueError("layer must be recipe, system, or model")
    return value


def plane_for_layer(layer: str) -> str:
    return _LAYER_PLANE[normalize_layer_name(layer)]


def layer_for_plane(plane: str) -> str:
    value = (plane or "").strip().lower()
    if value not in PLANES:
        raise ValueError("plane must be routing, system, or model")
    return _PLANE_LAYER[value]


def describe_layer(layer: str) -> dict[str, Any]:
    chosen = normalize_layer_name(layer)
    plane = plane_for_layer(chosen)
    return {
        "layer": chosen,
        "plane": plane,
        "owner": _PLANE_OWNER[plane],
        "cadence": _PLANE_CADENCE[plane],
        "layers": list(LAYERS),
        "planes": list(PLANES),
    }


def describe_plane(plane: str) -> dict[str, Any]:
    return describe_layer(layer_for_plane(plane))
