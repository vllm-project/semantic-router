"""Opt-in recovery recipe using observable tool progress, without model locks."""

import copy
import warnings

from recipe_lab.core.layout import select_recipe

MIN_TASK_TOOL_CALLS = 2
MAX_TASK_TOOL_CALLS = 32

FAILURE_QUESTION = (
    "Does this tool result explicitly report an actual execution or check failure? "
    "Use the operation and its result. An expected XFail, warning, or error quoted "
    "in source or documentation is not an actual failure. Do not infer whether "
    "the whole task is solved or which model should act next."
)


def recovery_recipe(
    source,
    *,
    recipe_name=None,
    strong_decision="swe_hard_strong",
    failure_signal="swe_failure_present",
    repeat_limit=9,
    rescue_calls=3,
    task_tool_calls=None,
    argument_repeat_limit=2,
    probe_limit=4,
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
    if type(probe_limit) is not int or probe_limit <= 1:
        raise ValueError("probe_limit must be an integer >= 2")
    if task_tool_calls is not None:
        if (
            type(task_tool_calls) is not int
            or not MIN_TASK_TOOL_CALLS <= task_tool_calls <= MAX_TASK_TOOL_CALLS
        ):
            raise ValueError("task_tool_calls must be an integer within [2, 32]")
        warnings.warn(
            "task_tool_calls is deprecated: recovery now reads only a local tool event",
            DeprecationWarning,
            stacklevel=2,
        )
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
                "The result reports an actual execution or check failure."
            )
        elif choice.get("key") == "false":
            choice["description"] = (
                "The excerpt does not establish an actual failure, or only quotes one."
            )
    failure["description"] = (
        "Local classification of an otherwise unclassified repair result."
    )
    failure["input"] = {
        "request": False,
        "tool_failure_review": True,
    }
    conversation = signals.setdefault("conversation", [])
    for name, source_type, limit in (
        ("tool_recovery_stalled", "repeated_tool_read", repeat_limit),
        ("tool_recovery_exhausted", "repeated_tool_read", repeat_limit + rescue_calls),
        ("tool_recovery_repair_failed", "tool_repair_failure", 1),
        ("tool_recovery_timeout", "tool_timeout", 1),
        ("tool_recovery_probe", "pre_edit_repeated_output", probe_limit),
        ("tool_recovery_review", "tool_failure_review", 1),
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
        predicate = {"gte": limit}
        if source_type == "pre_edit_repeated_output":
            # Equal output across distinct probes is weaker evidence than
            # repeating an identical read. Offer help without blocking.
            predicate["lt"] = limit + rescue_calls
        conversation.append(
            {
                "name": name,
                "feature": {"type": "count", "source": {"type": source_type}},
                "predicate": predicate,
            }
        )
    priority = max(d.get("priority", 0) for d in decisions) + 1
    strong["priority"] = priority
    strong["description"] = (
        "Escalate stalls, timeouts and new repair failures. Review only local ambiguity."
    )
    strong["rules"] = {
        "operator": "OR",
        "on_unknown": "no_match",
        "conditions": [
            {"type": "conversation", "name": "tool_recovery_stalled"},
            {"type": "conversation", "name": "tool_recovery_argument_stalled"},
            {"type": "conversation", "name": "tool_recovery_repair_failed"},
            {"type": "conversation", "name": "tool_recovery_timeout"},
            {"type": "conversation", "name": "tool_recovery_probe"},
            {
                "operator": "AND",
                "conditions": [
                    {"type": "conversation", "name": "tool_recovery_review"},
                    {"type": "systemone", "name": failure_signal},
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
