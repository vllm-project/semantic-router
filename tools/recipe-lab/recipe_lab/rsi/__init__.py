"""RSI control plane: unified router self-improvement orchestration.

Implements the ports/adapters control loop described in
https://github.com/vllm-project/semantic-router/issues/8428.
"""

from __future__ import annotations

from recipe_lab.rsi.models import (
    API_VERSION,
    AutonomyMode,
    Candidate,
    Finding,
    IntentSpec,
    ResolvedGoal,
    Verdict,
    Version,
)

__all__ = [
    "API_VERSION",
    "AutonomyMode",
    "Candidate",
    "Finding",
    "IntentSpec",
    "ResolvedGoal",
    "Verdict",
    "Version",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "RSIOrchestrator":
        from recipe_lab.rsi.orchestrator import RSIOrchestrator

        return RSIOrchestrator
    if name == "resolve_goal":
        from recipe_lab.rsi.resolve import resolve_goal

        return resolve_goal
    if name == "check_graduation":
        from recipe_lab.rsi.graduation import check_graduation

        return check_graduation
    raise AttributeError(name)
