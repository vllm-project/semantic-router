"""Handoff between inner campaigns and Routing RSI."""

from __future__ import annotations

from typing import Any

from cli.rsi.planes import describe_layer, plane_for_layer

ROUTING_COMMAND = (
    "python -m recipe_lab.rsi.cli autotune "
    "--intent .vllm-sr/rsi/intent.yaml --workdir .vllm-sr/rsi --rounds 32"
)


def routing_handoff(layer: str, *, reason: str) -> dict[str, Any]:
    described = describe_layer(layer)
    return {
        "from_plane": described["plane"],
        "from_layer": described["layer"],
        "to_plane": "routing",
        "to_layer": "recipe",
        "owner": "recipe-lab",
        "reason": reason,
        "next_command": ROUTING_COMMAND,
    }


def inner_handoff(layer: str, *, reason: str) -> dict[str, Any]:
    described = describe_layer(layer)
    return {
        "from_plane": "routing",
        "from_layer": "recipe",
        "to_plane": described["plane"],
        "to_layer": described["layer"],
        "owner": described["owner"],
        "reason": reason,
        "next_command": (
            f"vllm-sr rsi init --output intent.yaml --layer {described['layer']}"
        ),
    }


def final_handoff(layer: str) -> dict[str, Any] | None:
    if plane_for_layer(layer) == "routing":
        return None
    return routing_handoff(
        layer,
        reason=(
            "inner campaign finished; resume recipe evolution on the new incumbent"
        ),
    )
