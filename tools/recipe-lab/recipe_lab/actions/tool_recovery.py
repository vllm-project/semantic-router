"""Opt-in recovery recipe using observable tool progress, without model locks."""

import copy

from recipe_lab.core.layout import select_recipe

MIN_TASK_TOOL_CALLS = 2
MAX_TASK_TOOL_CALLS = 32

FAILURE_QUESTION = (
    "Does the observed task behavior or implementation still require a substantive "
    "correction to satisfy the user's request? Read task_tool_calls in time order: "
    "early executions preserve reproductions, later entries show changes and checks. "
    "Use recent_tool_calls and active_tool_failures for the current state. "
    "A successful process exit can still print behavior contradicting the expected "
    "result. Reading unrelated files, fixing a tool argument, adding an import, or "
    "passing an unrelated test does not resolve that contradiction or implement "
    "the missing behavior. Later matching behavior or checks can establish recovery. "
    "An expected XFail, warning, setup error, or error quoted in source is not an "
    "unresolved product defect. The problem statement alone is not a new observation. "
    "A timeout leaves the checked behavior unverified. This question asks about "
    "remaining task work, not which model should perform the next step."
)

DECISION_QUESTION = (
    "Does choosing the next useful action require a new diagnosis or designing or "
    "revising the substantive solution? Use the task observations, latest results "
    "and any already stated plan. Answer yes when a cause, algorithm, grammar, "
    "boundary condition, or concrete repair still has to be worked out. Answer no "
    "when the next operation is already determined: retrieve specified source, "
    "execute a specified command or patch, run the remaining checks, review the "
    "diff, or correct known tool metadata. An unresolved task by itself does not "
    "make every intervening read or check a new repair decision. Recent clean "
    "file searches do not establish that an earlier reproduced task problem has "
    "been solved or that its repair has already been designed."
)


def recovery_recipe(
    source,
    *,
    recipe_name=None,
    strong_decision="swe_hard_strong",
    failure_signal="swe_failure_present",
    repeat_limit=9,
    rescue_calls=3,
    task_tool_calls=12,
    argument_repeat_limit=2,
):
    """Build a reviewable copy; never deploy it or silently enable learning.

    The budgets bound identical-read and known-argument-error continuations,
    not all strong calls. A block response is an explicit unsuccessful stop,
    never a synthetic successful answer. The old single-turn metadata adapter
    is not needed.
    """
    if type(repeat_limit) is not int or repeat_limit <= 1:
        raise ValueError("repeat_limit must be an integer >= 2")
    if type(rescue_calls) is not int or rescue_calls < 1:
        raise ValueError("rescue_calls must be a positive integer")
    if type(argument_repeat_limit) is not int or argument_repeat_limit <= 1:
        raise ValueError("argument_repeat_limit must be an integer >= 2")
    if (
        type(task_tool_calls) is not int
        or not MIN_TASK_TOOL_CALLS <= task_tool_calls <= MAX_TASK_TOOL_CALLS
    ):
        raise ValueError("task_tool_calls must be an integer within [2, 32]")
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
                "Observed behavior or the inspected implementation still needs a substantive correction."
            )
        elif choice.get("key") == "false":
            choice["description"] = (
                "No observed substantive defect remains; errors are recovered, expected, or operational."
            )
    failure["description"] = (
        "Observed task behavior or implementation still requiring correction."
    )
    failure["input"] = {
        "request": True,
        "history": True,
        "recent_tool_calls": 2,
        "active_tool_failures": True,
        "task_tool_calls": task_tool_calls,
    }
    decision_signal = "tool_recovery_decision_needed"
    if any(s.get("name") == decision_signal for s in signals["systemone"]):
        raise ValueError(f"recovery signal already exists: {decision_signal}")
    decision = copy.deepcopy(failure)
    decision["name"] = decision_signal
    decision["description"] = (
        "The next step requires a new diagnosis or solution decision."
    )
    decision["question"] = {
        "type": "noul",
        "instructions": DECISION_QUESTION,
        "choices": [
            {
                "key": "false",
                "description": "Execute an already determined operation or check.",
            },
            {
                "key": "true",
                "description": "Choose a diagnosis or design/revise the substantive fix.",
            },
        ],
    }
    decision["predicate"] = {"gte": 0.5}
    signals["systemone"].append(decision)
    conversation = signals.setdefault("conversation", [])
    for name, source_type, limit in (
        ("tool_recovery_stalled", "repeated_tool_read", repeat_limit),
        ("tool_recovery_exhausted", "repeated_tool_read", repeat_limit + rescue_calls),
        ("tool_recovery_test_open", "unresolved_test_failure", 1),
        ("tool_recovery_observed", "completed_tool_call", 1),
        ("tool_recovery_argument_fix", "tool_argument_repair", 1),
        (
            "tool_recovery_argument_stalled",
            "tool_argument_repair",
            argument_repeat_limit,
        ),
        (
            "tool_recovery_argument_exhausted",
            "tool_argument_repair",
            argument_repeat_limit + rescue_calls,
        ),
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
    strong["description"] = (
        "Escalate repeated tool stalls or a new repair decision supported by task evidence."
    )
    strong["rules"] = {
        "operator": "OR",
        "conditions": [
            {"type": "conversation", "name": "tool_recovery_stalled"},
            {"type": "conversation", "name": "tool_recovery_argument_stalled"},
            {
                "operator": "AND",
                "conditions": [
                    {"type": "conversation", "name": "tool_recovery_observed"},
                    {
                        "operator": "NOT",
                        "conditions": [
                            {
                                "type": "conversation",
                                "name": "tool_recovery_argument_fix",
                            }
                        ],
                    },
                    {"type": "systemone", "name": decision_signal},
                    {
                        "operator": "OR",
                        "conditions": [
                            {"type": "conversation", "name": "tool_recovery_test_open"},
                            {"type": "systemone", "name": failure_signal},
                        ],
                    },
                ],
            },
        ],
    }
    decisions.insert(
        0,
        {
            "name": "tool_recovery_budget_exhausted",
            "priority": priority + 1,
            "rules": {
                "operator": "OR",
                "conditions": [
                    {"type": "conversation", "name": "tool_recovery_exhausted"},
                    {
                        "type": "conversation",
                        "name": "tool_recovery_argument_exhausted",
                    },
                ],
            },
            "plugins": [
                {
                    "type": "fast_response",
                    "configuration": {
                        "block": True,
                        "message": "tool_recovery_budget_exhausted: repeated tool operations still show no progress",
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
