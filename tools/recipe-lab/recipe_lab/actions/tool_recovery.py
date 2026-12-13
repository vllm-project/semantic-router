"""Opt-in recovery recipe using observable tool progress, without model locks."""

import copy

from recipe_lab.core.layout import select_recipe

FAILURE_QUESTION = (
    "Does the latest evidence show an unresolved task-behavior failure that now "
    "requires diagnosis or a repair decision? Compare observed behavior with the "
    "user's stated expectation, even when the command exited successfully. "
    "Use active_tool_failures and the paired recent_tool_calls. A recovered "
    "failure must not be reopened just because the user described the original bug. "
    "The problem statement alone, without an observed contradictory result, "
    "does not establish an active failure. A recovered "
    "operation, confirmed expected XFail, warning, or failure quoted in source "
    "code is not an active product failure. A missing tool argument with a known "
    "correction, or executing an already specified check, does not by itself "
    "require diagnosis. A timeout is inconclusive, not proof of recovery. "
    "Passing one check resolves only that check; retain other unresolved failures."
)


def recovery_recipe(
    source,
    *,
    recipe_name=None,
    strong_decision="swe_hard_strong",
    failure_signal="swe_failure_present",
    repeat_limit=9,
    rescue_calls=3,
):
    """Build a reviewable copy; never deploy it or silently enable learning.

    The budget bounds further identical-read continuations, not all strong
    calls. A block response is an explicit unsuccessful stop, never a synthetic
    successful answer. The old single-turn metadata adapter is not needed.
    """
    if type(repeat_limit) is not int or repeat_limit <= 1:
        raise ValueError("repeat_limit must be an integer >= 2")
    if type(rescue_calls) is not int or rescue_calls < 1:
        raise ValueError("rescue_calls must be a positive integer")
    doc = copy.deepcopy(source)
    learning = doc.get("global", {}).get("router", {}).get("learning", {})
    if learning.get("enabled") and learning.get("protection", {}).get("enabled", True):
        raise ValueError("tool recovery requires session protection to be disabled")
    recipe = select_recipe(doc, recipe=recipe_name).get(doc)
    decisions = recipe["decisions"]
    strong = _named(decisions, strong_decision)
    if not strong.get("modelRefs"):
        raise ValueError("strong decision must admit at least one model")
    # The example changes the strong lane's trigger. Refuse to jump above a
    # safety/action decision whose precedence requires an operator decision.
    for decision in decisions:
        if decision.get("action") or any(
            p.get("type") in ("fast_response", "response_guard")
            for p in decision.get("plugins", [])
        ):
            raise ValueError(
                "review recovery precedence against existing action/guard decisions"
            )
    signals = recipe.setdefault("signals", {})
    failure = _named(signals.get("systemone", []), failure_signal)
    question = failure.get("question", {})
    if question.get("type") != "noul":
        raise ValueError("failure signal must use the existing noul question contract")
    question["instructions"] = FAILURE_QUESTION
    for choice in question.get("choices", []):
        if choice.get("key") == "true":
            choice["description"] = (
                "An unresolved task failure requires diagnosis or a repair decision."
            )
        elif choice.get("key") == "false":
            choice["description"] = (
                "No such blocker; observations are recovered, expected, or a known execution step."
            )
    failure["description"] = (
        "Unresolved task failure requiring a diagnosis or repair decision."
    )
    failure["input"] = {
        "request": True,
        "history": True,
        "recent_tool_calls": 2,
        "active_tool_failures": True,
    }
    conversation = signals.setdefault("conversation", [])
    for name, source_type, limit in (
        ("tool_recovery_stalled", "repeated_tool_read", repeat_limit),
        ("tool_recovery_exhausted", "repeated_tool_read", repeat_limit + rescue_calls),
        ("tool_recovery_test_open", "unresolved_test_failure", 1),
    ):
        if any(s.get("name") == name for s in conversation):
            raise ValueError(f"recovery signal already exists: {name}")
        conversation.append(
            {
                "name": name,
                "feature": {"type": "count", "source": {"type": source_type}},
                "predicate": {"gte": limit},
            }
        )
    priority = max(d.get("priority", 0) for d in decisions) + 1
    strong["priority"] = priority
    strong["rules"] = {
        "operator": "OR",
        "conditions": [
            {"type": "conversation", "name": "tool_recovery_stalled"},
            {"type": "conversation", "name": "tool_recovery_test_open"},
            {"type": "systemone", "name": failure_signal},
        ],
    }
    decisions.insert(
        0,
        {
            "name": "tool_recovery_budget_exhausted",
            "priority": priority + 1,
            "rules": {
                "operator": "AND",
                "conditions": [
                    {"type": "conversation", "name": "tool_recovery_exhausted"},
                ],
            },
            "plugins": [
                {
                    "type": "fast_response",
                    "configuration": {
                        "block": True,
                        "message": "tool_recovery_budget_exhausted: repeated reads still show no new evidence",
                    },
                }
            ],
        },
    )
    return doc


def _named(items, name):
    matches = [item for item in items if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {name}")
    return matches[0]
