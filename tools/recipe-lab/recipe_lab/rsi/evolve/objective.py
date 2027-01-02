"""Scalarization of replay metrics into a single search objective."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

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
        "error_rate": sum(r.error for r in results) / n,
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
    c_ref = float(reference.get("cost", 0.0)) or 1.0  # cost is scale-free
    delta = goal.non_inferior_delta

    margin = float(((goal.constraints or {}).get("quality") or {}).get("margin", 0.01))
    target = None if goal.min_quality is None else float(goal.min_quality) + margin
    if in_recovery(goal, q_ref):
        floor = float(target)  # search aims above the floor: measurement noise

        def recovery(m: Metrics) -> float:
            q, c = float(m["quality"]), float(m["cost"]) / c_ref
            if q >= floor:  # any restored recipe beats any unrestored one
                return -0.01 * math.log1p(c)
            return -0.1 - 10.0 * (floor - q) - 0.001 * c

        return recovery

    if goal.profile in {"quality_first", "agent_stable"}:
        return lambda m: float(m["quality"]) - 0.05 * float(m["cost"]) / c_ref

    if goal.profile == "latency_first":
        l_ref = float(reference.get("p95_ms", 0.0)) or 1000.0

        def latency_scalar(m: Metrics) -> float:
            q = float(m["quality"])
            lat = float(m.get("p95_ms", 0.0)) / l_ref
            thr = q_ref - delta if target is None else max(q_ref - delta, target)
            shortfall = max(0.0, thr - q)
            return -lat - 0.05 * float(m["cost"]) / c_ref - penalty * shortfall

        return latency_scalar

    if goal.profile in {"pareto_qc", "balanced"}:
        # Balanced scalar for archives/cold-start; NSGA still optimizes (q, -c).
        def pareto_scalar(m: Metrics) -> float:
            q = float(m["quality"])
            c = float(m["cost"]) / c_ref
            shortfall = max(0.0, (q_ref - delta) - q)
            return q - 0.25 * c - penalty * shortfall

        return pareto_scalar

    def cost_first(m: Metrics) -> float:
        thr = q_ref - delta if target is None else max(q_ref - delta, target)
        shortfall = max(0.0, thr - float(m["quality"]))
        return -float(m["cost"]) / c_ref - penalty * shortfall

    return cost_first
