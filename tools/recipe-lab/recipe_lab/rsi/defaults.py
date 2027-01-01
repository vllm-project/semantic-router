"""Built-in DefaultGoal profiles for RSI."""

from __future__ import annotations

from typing import Any

PROFILES: dict[str, dict[str, Any]] = {
    "quality_then_cost": {
        "description": "Feasibility first, then minimize cost, then latency",
        "non_inferior_delta": 0.01,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 60,
        "rank": ["quality", "cost", "latency", "stability"],
    },
    "cost_saver": {
        "description": "Non-inferior quality, minimize cost",
        "non_inferior_delta": 0.01,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 60,
        "rank": ["cost", "quality", "latency", "stability"],
    },
    "quality_first": {
        "description": "Maximize quality under cost/latency caps",
        "non_inferior_delta": 0.005,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 90,
        "rank": ["quality", "stability", "latency", "cost"],
    },
    "agent_stable": {
        "description": "Session/tool-loop stability first",
        "non_inferior_delta": 0.01,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 120,
        "rank": ["stability", "quality", "cost", "latency"],
    },
    "pareto_qc": {
        "description": "Bi-objective Pareto: improve quality and/or cost without regressing either",
        "non_inferior_delta": 0.005,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 60,
        "rank": ["quality", "cost", "latency", "stability"],
    },
    "balanced": {
        "description": "Balanced quality/cost Pareto under latency and reliability caps",
        "non_inferior_delta": 0.005,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 60,
        "rank": ["quality", "cost", "latency", "stability"],
    },
    "latency_first": {
        "description": "Minimize P95 latency subject to quality floor and cost cap",
        "non_inferior_delta": 0.01,
        "max_error_rate": 0.02,
        "canary_traffic_percent": 5.0,
        "canary_soak_minutes": 60,
        "rank": ["latency", "quality", "cost", "stability"],
    },
}


def get_profile(name: str) -> dict[str, Any]:
    if name not in PROFILES:
        raise ValueError(
            f"unknown RSI profile {name!r}; choose one of {sorted(PROFILES)}"
        )
    return dict(PROFILES[name])
