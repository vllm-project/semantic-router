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
    direction = str(objective.get("direction") or "minimize")
    current = candidate.get(metric)
    previous = incumbent.get(metric)
    if not _number(current):
        return False, f"candidate is missing {metric}"
    if not _number(previous):
        return True, "no incumbent metric"
    if direction == "maximize":
        if current > previous:
            return True, f"{metric} improved"
        return False, f"{metric} did not improve"
    if current < previous:
        return True, f"{metric} improved"
    return False, f"{metric} did not improve"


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


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
