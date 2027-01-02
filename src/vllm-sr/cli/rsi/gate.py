"""Accept or reject a candidate after the frozen measurement."""

from __future__ import annotations

from typing import Any


def accepts(
    intent: dict[str, Any],
    incumbent: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[bool, str]:
    blocked = _constraint_failure(intent, candidate)
    if blocked:
        return False, blocked
    objective = intent.get("objective") or {}
    metric = str(objective.get("metric") or "latency_p50_s")
    current = candidate.get(metric)
    previous = incumbent.get(metric)
    if not _number(current):
        return False, f"candidate is missing {metric}"
    if not _number(previous):
        return True, "no incumbent metric"
    slack = _slack_failure(objective, incumbent, candidate)
    if slack:
        return False, slack
    improved, reason = _primary_improvement(objective, float(previous), float(current))
    if improved:
        return True, reason
    if objective.get("pareto") and _pareto_gain(objective, incumbent, candidate):
        return True, "pareto composite improved"
    return False, reason


def _primary_improvement(
    objective: dict[str, Any], previous: float, current: float
) -> tuple[bool, str]:
    metric = str(objective.get("metric") or "latency_p50_s")
    direction = str(objective.get("direction") or "minimize")
    improvement = _improvement_pct(previous, current, direction)
    min_pct = objective.get("min_improvement_pct")
    min_pp = objective.get("min_improvement_pp")
    if _number(min_pp) and direction == "maximize":
        delta_pp = (current - previous) * 100.0
        if delta_pp >= float(min_pp):
            return True, f"{metric} improved by {delta_pp:.2f}pp"
        return (
            False,
            f"{metric} improved by {delta_pp:.2f}pp below min {float(min_pp):.2f}pp",
        )
    if _number(min_pct):
        if improvement >= float(min_pct):
            return True, f"{metric} improved by {improvement:.2f}%"
        return False, (
            f"{metric} improved by {improvement:.2f}% below min {float(min_pct):.2f}%"
        )
    if direction == "maximize":
        if current > previous:
            return True, f"{metric} improved"
        return False, f"{metric} did not improve"
    if current < previous:
        return True, f"{metric} improved"
    return False, f"{metric} did not improve"


def _pareto_gain(
    objective: dict[str, Any],
    incumbent: dict[str, Any],
    candidate: dict[str, Any],
) -> bool:
    """Accept a non-primary gain only when the other axis does not regress."""

    if not (
        _number(incumbent.get("accuracy"))
        and _number(candidate.get("accuracy"))
        and _number(incumbent.get("latency_p50_s"))
        and _number(candidate.get("latency_p50_s"))
    ):
        return False
    acc_delta = float(candidate["accuracy"]) - float(incumbent["accuracy"])
    lat_prev = float(incumbent["latency_p50_s"])
    lat_now = float(candidate["latency_p50_s"])
    lat_gain = 0.0 if lat_prev == 0 else (lat_prev - lat_now) / lat_prev
    min_pp = float(objective.get("min_improvement_pp") or 0.0)
    min_pct = float(objective.get("min_improvement_pct") or 0.0)
    accuracy_ok = acc_delta * 100.0 >= max(min_pp, 0.5)
    latency_ok = lat_gain * 100.0 >= max(min_pct, 3.0)
    no_acc_loss = acc_delta >= -float(objective.get("accuracy_slack_pp") or 0.0) / 100.0
    no_lat_loss = lat_now <= lat_prev * (
        1.0 + float(objective.get("latency_slack_pct") or 0.0) / 100.0
    )
    return (accuracy_ok and no_lat_loss) or (latency_ok and no_acc_loss)


def _slack_failure(
    objective: dict[str, Any],
    incumbent: dict[str, Any],
    candidate: dict[str, Any],
) -> str:
    slack_pp = objective.get("accuracy_slack_pp")
    if (
        _number(slack_pp)
        and _number(incumbent.get("accuracy"))
        and _number(candidate.get("accuracy"))
    ):
        drop_pp = (float(incumbent["accuracy"]) - float(candidate["accuracy"])) * 100.0
        if drop_pp > float(slack_pp):
            return (
                f"accuracy dropped {drop_pp:.2f}pp beyond slack {float(slack_pp):.2f}pp"
            )
    slack_pct = objective.get("latency_slack_pct")
    if (
        _number(slack_pct)
        and _number(incumbent.get("latency_p50_s"))
        and _number(candidate.get("latency_p50_s"))
        and float(incumbent["latency_p50_s"]) > 0
    ):
        rise = (
            float(candidate["latency_p50_s"]) / float(incumbent["latency_p50_s"]) - 1.0
        ) * 100.0
        if rise > float(slack_pct):
            return (
                f"latency_p50_s rose {rise:.2f}% beyond slack {float(slack_pct):.2f}%"
            )
    return ""


def _constraint_failure(intent: dict[str, Any], candidate: dict[str, Any]) -> str:
    constraints = intent.get("constraints") or {}
    quality = constraints.get("quality") or {}
    reliability = constraints.get("reliability") or {}
    min_accuracy = quality.get("min_accuracy")
    if _number(min_accuracy):
        accuracy = candidate.get("accuracy")
        if not _number(accuracy):
            return "candidate is missing accuracy"
        if float(accuracy) < float(min_accuracy):
            return f"accuracy {accuracy} is below min_accuracy {min_accuracy}"
    max_error_rate = reliability.get("max_error_rate")
    if _number(max_error_rate):
        error_rate = candidate.get("error_rate")
        if not _number(error_rate):
            return "candidate is missing error_rate"
        if float(error_rate) > float(max_error_rate):
            return f"error_rate {error_rate} exceeds max_error_rate {max_error_rate}"
    return ""


def _improvement_pct(baseline: float, candidate: float, direction: str) -> float:
    if direction == "minimize":
        if baseline == 0:
            return 0.0 if candidate == 0 else -100.0
        return (baseline - candidate) / baseline * 100.0
    if baseline == 0:
        return 0.0 if candidate == 0 else 100.0
    return (candidate - baseline) / baseline * 100.0


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
