"""Opt-in control for callers that own individual turns, tool dispatch and receipts."""

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    action: str
    request_class: str | None
    timeout_seconds: float
    checkpoint: str | None = None


@dataclass(frozen=True)
class Feedback:
    """Client observation after closing a turn. Unknown effects forbid recovery."""

    event: str
    retry_safe: bool = False
    verified_checkpoint: str | None = None

    def __post_init__(self):
        value = self.verified_checkpoint
        if value is not None and not (
            isinstance(value, str)
            and value.strip()
            and self.event in ("continue", "ready")
        ):
            raise ValueError("expected a verified checkpoint identifier")


_MIN_FINAL_STEPS = 2  # verification and explicit delivery
_RECOVER = {
    "repeated_text": "replan",
    "truncated_tool_arguments": "split_tool",
    "reasoning_without_answer": "answer_now",
}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _close(execute, slots, checkpoint, deadline, clock):
    """Reserve one last turn for an explicit handoff after verification."""
    for left in range(slots, 1, -1):
        remaining = deadline - clock()
        if remaining <= 0:
            return "deadline"
        result = execute(Turn("verify", "finalization", remaining / left, checkpoint))
        if result.event == "continue":
            checkpoint = result.verified_checkpoint or checkpoint
            continue
        if result.event != "ready":
            return result.event
        if not result.verified_checkpoint:
            return "unverified"
        remaining = deadline - clock()
        if remaining <= 0:
            return "deadline"
        final = execute(
            Turn("finalize", "finalization", remaining, result.verified_checkpoint)
        )
        if final.event in ("continue", "ready"):
            return "unconfirmed"
        return final.event
    return "unverified"


def run_turns(
    execute,
    *,
    steps,
    seconds,
    recovery_limit=1,
    reserve_steps=0,
    reserve_seconds=0,
    clock=time.monotonic,
):
    """Call execute(Turn) once per step. The caller enforces the timeout.

    The callback builds a fresh request for each corrective action, excludes
    partial output and retains its own transcript. Exceptions propagate.
    Only a confirmed receipt may be reported as submitted.
    """
    if type(steps) is not int or steps < 1 or not _positive(seconds):
        raise ValueError("expected positive task budgets")
    if type(recovery_limit) is not int or recovery_limit < 0:
        raise ValueError("expected a non-negative recovery limit")
    if not (
        type(reserve_steps) is int
        and (reserve_steps == 0 or _MIN_FINAL_STEPS <= reserve_steps <= steps)
        and type(reserve_seconds) in (int, float)
        and (reserve_seconds == 0 or (reserve_steps and 0 < reserve_seconds <= seconds))
    ):
        raise ValueError("reserve at least two steps within the task budgets")
    deadline = clock() + seconds
    action = "work"
    checkpoint = None
    for left in range(steps, 0, -1):
        remaining = deadline - clock()
        if remaining <= 0:
            return "deadline"
        if left <= reserve_steps or remaining <= reserve_seconds:
            return _close(execute, reserve_steps, checkpoint, deadline, clock)
        purpose = None if action == "work" else "recovery"
        result = execute(Turn(action, purpose, remaining - reserve_seconds))
        if result.event == "continue":
            checkpoint = result.verified_checkpoint or checkpoint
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
