"""Opt-in control for callers that own individual turns, tool dispatch and receipts."""

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    action: str
    request_class: str | None
    timeout_seconds: float


@dataclass(frozen=True)
class Feedback:
    """Client observation after closing a turn. Unknown effects forbid recovery."""

    event: str
    retry_safe: bool = False


_RECOVER = {
    "repeated_text": "replan",
    "truncated_tool_arguments": "split_tool",
    "reasoning_without_answer": "answer_now",
}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def run_turns(execute, *, steps, seconds, recovery_limit=1, clock=time.monotonic):
    """Call execute(Turn) once per step. The caller enforces the timeout.

    The callback builds a fresh request for each corrective action, excludes
    partial output and retains its own transcript. Exceptions propagate.
    Only a confirmed receipt may be reported as submitted.
    """
    if type(steps) is not int or steps < 1 or not _positive(seconds):
        raise ValueError("expected positive task budgets")
    if type(recovery_limit) is not int or recovery_limit < 0:
        raise ValueError("expected a non-negative recovery limit")
    deadline = clock() + seconds
    action = "work"
    for _ in range(steps):
        remaining = deadline - clock()
        if remaining <= 0:
            return "deadline"
        purpose = None if action == "work" else "recovery"
        result = execute(Turn(action, purpose, remaining))
        if result.event == "continue":
            action = "work"
        elif (
            result.event in _RECOVER
            and result.retry_safe is True
            and recovery_limit > 0
        ):
            action = _RECOVER[result.event]
            recovery_limit -= 1
        else:
            return result.event
    return "step_limit"
