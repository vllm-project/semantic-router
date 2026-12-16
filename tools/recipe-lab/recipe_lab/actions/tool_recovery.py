"""Opt-in recovery recipe using observable tool progress, without model locks."""

import copy

from recipe_lab.core.layout import select_recipe

MAX_HOLD_STEPS = 32

FAILURE_QUESTION = (
    "Does this tool result explicitly report an actual execution or check failure? "
    "Use the operation and its result. An expected XFail, warning, or error quoted "
    "in source or documentation is not an actual failure. Do not infer whether "
    "the whole task is solved or which model should act next."
)


CONFIRM_QUESTION = (
    "Do both tool results explicitly report the same failure? "
    "Unrelated errors, expected negative checks and quoted text do not count. "
    "If the connection is unclear, answer no."
)


def recovery_recipe(
    source,
    *,
    strong_decision,
    repeat_limit,
    recipe_name=None,
    failure_signal=None,
    confirm_failure_signal=None,
    hold_steps=None,
    hold_exit="failure_clear",
):
    """Add explicit branches to a named decision without rewriting its parent."""
    if type(repeat_limit) is not int or repeat_limit < 1:
        raise ValueError("repeat_limit must be a positive number of repeats")
    if hold_steps is not None and (
        type(hold_steps) is not int or not 1 <= hold_steps <= MAX_HOLD_STEPS
    ):
        raise ValueError(f"hold_steps must be within [1, {MAX_HOLD_STEPS}]")
    if hold_exit not in ("failure_clear", "repair") or (
        hold_steps is None and hold_exit != "failure_clear"
    ):
        raise ValueError("hold_exit requires a valid hold")
    doc = copy.deepcopy(source)
    recipe = select_recipe(doc, recipe=recipe_name).get(doc)
    strong = _named(recipe["decisions"], strong_decision)
    if (
        not strong.get("modelRefs")
        or strong.get("action")
        or any(
            plugin.get("type") in ("fast_response", "response_guard")
            for plugin in strong.get("plugins", [])
        )
    ):
        raise ValueError("choose a model decision without an action or guard")
    original = strong.get("rules")
    if not original or not (original.get("conditions") or original.get("type")):
        raise ValueError("cannot extend a catch-all decision")
    if strong.get("tool_turn_hold") is not None:
        raise ValueError("review the existing tool_turn_hold before adding recovery")
    if hold_steps is not None:
        learning = doc.get("global", {}).get("router", {}).get("learning", {})
        if learning.get("enabled") and learning.get("protection", {}).get(
            "enabled", True
        ):
            raise ValueError("review session protection before enabling a hold")
        strong["tool_turn_hold"] = {"steps": hold_steps, "exit": hold_exit}
    signals = recipe.setdefault("signals", {})
    conversation = signals.setdefault("conversation", [])
    branches = [original]
    for source_type, minimum in (
        ("repeated_tool_result", repeat_limit),
        ("tool_repair_failure", 1),
        ("tool_timeout", 1),
    ):
        name = "recovery_" + source_type
        if any(rule["name"] == name for rule in conversation):
            raise ValueError(f"signal already declared: {name}")
        conversation.append(
            {
                "name": name,
                "feature": {"type": "count", "source": {"type": source_type}},
                "predicate": {"gte": minimum},
            }
        )
        branches.append({"type": "conversation", "name": name})
    if failure_signal is not None and confirm_failure_signal is not None:
        raise ValueError("choose either repeated or confirmed failure review")
    if confirm_failure_signal is not None:
        branches.append(_confirmed_review(signals, confirm_failure_signal))
    if failure_signal is not None:
        questions = signals.get("systemone", [])
        review = copy.deepcopy(_named(questions, failure_signal))
        if review.get("question", {}).get("type") != "noul":
            raise ValueError("failure signal must be a noul question")
        name = "recovery_local_review"
        if any(rule["name"] == name for rule in questions):
            raise ValueError(f"signal already declared: {name}")
        review.update(
            name=name,
            description="Review one repeated ambiguous tool result.",
            input={"request": False, "tool_failure_review": True},
            question={"type": "noul", "instructions": FAILURE_QUESTION},
        )
        questions.append(review)
        branches.append({"type": "systemone", "name": name})
    # The Router accepts on_unknown only at the root. Preserve the parent's
    # policy when nesting its conditions in the extended rule.
    policy = original.pop("on_unknown", None)
    review_enabled = failure_signal is not None or confirm_failure_signal is not None
    if review_enabled and policy not in (None, "no_match"):
        raise ValueError("local review requires a no_match root on_unknown policy")
    root = {"operator": "OR", "conditions": branches}
    if policy is not None or review_enabled:
        root["on_unknown"] = policy or "no_match"
    strong["rules"] = root
    return doc


def _confirmed_review(signals, template_name):
    questions = signals.get("systemone", [])
    template = _named(questions, template_name)
    if template.get("question", {}).get("type") != "noul":
        raise ValueError("failure signal must be a noul question")
    if template.get("stage", "request") != "request":
        raise ValueError("confirmation needs a request-stage signal")
    predicate = template.get("predicate")
    if predicate and not set(predicate) <= {"gt", "gte"}:
        raise ValueError("confirmation needs a positive failure threshold")
    if template.get("on_unscanned") == "match":
        raise ValueError("unscanned content cannot confirm a failure")
    conditions = []
    for part, instructions in (
        ("initial", FAILURE_QUESTION),
        ("retry", FAILURE_QUESTION),
        ("follow_up", CONFIRM_QUESTION),
    ):
        name = "recovery_probe_" + part
        if any(rule["name"] == name for rule in questions):
            raise ValueError(f"signal already declared: {name}")
        review = copy.deepcopy(template)
        review.update(
            name=name,
            description=instructions,
            input={"request": False, "tool_failure_probe": part},
            question={"type": "noul", "instructions": instructions},
        )
        questions.append(review)
        conditions.append({"type": "systemone", "name": name})
    initial, retry, follow_up = conditions
    return {
        "operator": "AND",
        "conditions": [
            initial,
            {"operator": "OR", "conditions": [retry, follow_up]},
        ],
    }


def _named(items, name):
    found = [item for item in items if item.get("name") == name]
    if not name or len(found) != 1:
        raise ValueError(f"expected exactly one entry named {name!r}")
    return found[0]
