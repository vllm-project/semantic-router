"""Scalarization of replay metrics into a single search objective."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from recipe_lab.rsi.models import CaseResult, ResolvedGoal

Metrics = Mapping[str, float]


def summarize(results: Sequence[CaseResult]) -> dict[str, float]:
    n = len(results)
    if n == 0:
        return {"quality": 0.0, "cost": 0.0, "p95_ms": 0.0, "error_rate": 0.0, "n": 0.0}
    lat = sorted(r.latency_ms for r in results)
    return {
        "quality": sum(r.correct for r in results) / n,
        "cost": sum(r.cost for r in results) / n,
        "p95_ms": lat[min(n - 1, int(0.95 * n))],
        "error_rate": 0.0,
        "n": float(n),
    }


def in_recovery(goal: ResolvedGoal, quality: float) -> bool:
    """True when an absolute quality floor is set and the current recipe is below it."""
    return goal.min_quality is not None and quality < goal.min_quality


def make_objective(
    goal: ResolvedGoal,
    reference: Metrics,
    *,
    penalty: float = 60.0,
) -> Callable[[Metrics], float]:
    """Return ``f(metrics) -> float`` (higher is better) for the goal's profile.

    ``quality_then_cost`` / ``cost_saver``: minimize cost subject to
    quality >= ref - delta (soft, linear penalty). ``quality_first`` /
    ``agent_stable``: maximize quality with a tiny cost tiebreak.
    """
    q_ref = float(reference.get("quality", 0.0))
    delta = goal.non_inferior_delta

    if in_recovery(goal, q_ref):
        return lambda m: float(m["quality"]) - 0.02 * float(m["cost"])

    if goal.profile in {"quality_first", "agent_stable"}:
        return lambda m: float(m["quality"]) - 0.05 * float(m["cost"])

    def cost_first(m: Metrics) -> float:
        shortfall = max(0.0, q_ref - delta - float(m["quality"]))
        return -float(m["cost"]) - penalty * shortfall

    return cost_first
