"""Reorder one rule-bearing decision inside a priority recipe."""

if __package__:
    from .loop_evidence import check, require_isolated, sha
    from .window_action import named, space_mapping
else:
    from loop_evidence import check, require_isolated, sha
    from window_action import named, space_mapping


def _catch_all(recipe):
    return [
        lane
        for lane in recipe.get("decisions", [])
        if not lane.get("rules")
        or (isinstance(lane["rules"], dict) and not lane["rules"].get("conditions"))
    ]


def _slots(recipe, lane, catch_all):
    """The first free rank that crosses each neighbouring decision."""
    used = {item["priority"] for item in recipe["decisions"]}
    floor = catch_all["priority"]
    higher = min((p for p in used if p > lane["priority"]), default=None)
    lower = max(
        (
            item["priority"]
            for item in recipe["decisions"]
            if item is not catch_all and item["priority"] < lane["priority"]
        ),
        default=None,
    )
    values = []
    if higher is not None and higher + 1 not in used:
        values.append({"priority": higher + 1, "crosses": _name_at(recipe, higher)})
    if lower is not None and lower - 1 > floor and lower - 1 not in used:
        values.append({"priority": lower - 1, "crosses": _name_at(recipe, lower)})
    return sorted(values, key=lambda item: item["priority"])


def _name_at(recipe, priority):
    return next(
        item["name"] for item in recipe["decisions"] if item["priority"] == priority
    )


def targets(recipe):
    """Every rule-bearing decision with a free integer rank that crosses a neighbour."""
    catch_all = _catch_all(recipe)
    if len(catch_all) != 1:
        return []
    lanes = recipe.get("decisions", [])
    if (
        len({lane.get("name") for lane in lanes}) != len(lanes)
        or any(type(lane.get("priority")) is not int for lane in lanes)
        or len({lane.get("priority") for lane in lanes}) != len(lanes)
    ):
        return []
    result = []
    for lane in lanes:
        if lane is catch_all[0]:
            continue
        classes = _slots(recipe, lane, catch_all[0])
        result.append(
            {
                "decision": lane["name"],
                "current": lane["priority"],
                "classes": classes,
                "editable": bool(classes),
                "reason": (
                    None
                    if classes
                    else "no free integer rank crosses a neighbouring decision"
                ),
            }
        )
    return result


def apply_priority(doc, raw, *, public_model, config_sha256, priority):
    space = space_mapping(raw)
    identity = ("public_model", "recipe", "decision")
    allowed = space.get("allowed_priorities")
    check(
        set(space)
        == {
            "schema",
            "action",
            "base_config_sha256",
            *identity,
            "allowed_priorities",
        }
        and space["schema"] == "recipe-lab-priority-space-v1"
        and space["action"] == "decision_priority",
        "expected a decision-priority action declaration",
    )
    check(
        sha(space["base_config_sha256"]) == config_sha256
        and space["public_model"] == public_model,
        "priority space differs from the parent",
    )
    check(
        all(isinstance(space[k], str) and space[k].strip() for k in identity),
        "expected named priority targets",
    )
    check(
        isinstance(allowed, list)
        and allowed
        and all(type(value) is int and 0 <= value < 2**31 for value in allowed)
        and len(set(allowed)) == len(allowed),
        "allowed_priorities must contain unique nonnegative integers",
    )
    recipe = require_isolated(doc, public_model)
    check(recipe["name"] == space["recipe"], "priority space points to another recipe")
    decision = named(recipe["decisions"], space["decision"], "decision")
    check(decision.get("rules"), "the rule-less catch-all has no rank to explore")
    before = decision.get("priority")
    check(type(before) is int, "the decision needs an integer priority")
    check(
        type(priority) is int and priority in allowed and priority != before,
        "choose another declared priority",
    )
    check(
        all(type(lane.get("priority")) is int for lane in recipe["decisions"]),
        "every decision needs an integer priority",
    )
    check(
        all(
            lane.get("priority") != priority
            for lane in recipe["decisions"]
            if lane is not decision
        ),
        "priority is already used by another decision",
    )
    catch_all = _catch_all(recipe)
    check(len(catch_all) == 1, "expected exactly one catch-all decision")
    check(
        priority > catch_all[0]["priority"],
        "the decision must stay above the catch-all",
    )
    changed = {**decision, "priority": priority}
    replacement = {
        **recipe,
        "decisions": [
            changed if lane is decision else lane for lane in recipe["decisions"]
        ],
    }
    return {
        **doc,
        "recipes": [replacement if item is recipe else item for item in doc["recipes"]],
    }, {
        "action": space["action"],
        "decision": space["decision"],
        "before_priority": before,
        "after_priority": priority,
        "request_scope": "requests matching this decision and any decision whose rank crosses it",
    }
