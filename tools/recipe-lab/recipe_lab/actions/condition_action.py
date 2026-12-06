"""Toggle a declared conversation condition on one decision lane.

The recipe already supports ``count``/``exists`` conversation signals with a
``message`` source and a role. This editor only adds or removes the ``NOT``
guard that consumes one such signal, so the router contract does not change.
"""

from __future__ import annotations

from recipe_lab.actions.window_action import named, space_mapping
from recipe_lab.core.loop_evidence import check, sha, target

SCHEMA = "recipe-lab-condition-space-v1"
ACTION = "toggle_conversation_condition"


def load_space(raw):
    space = space_mapping(raw)
    fields = {
        "schema",
        "action",
        "base_config_sha256",
        "public_model",
        "recipe",
        "decision",
        "condition",
        "allowed_states",
    }
    check(
        set(space) == fields,
        f"unexpected or missing space fields: {set(space) ^ fields}",
    )
    check(space["schema"] == SCHEMA, "unsupported condition space schema")
    check(space["action"] == ACTION, "unsupported condition edit action")
    sha(space["base_config_sha256"])
    for key in ("public_model", "recipe", "decision"):
        check(isinstance(space[key], str) and space[key].strip(), f"invalid {key}")
    condition = space["condition"]
    check(
        isinstance(condition, dict) and set(condition) == {"signal", "negated"},
        "condition must declare signal and negated",
    )
    check(
        isinstance(condition["signal"], str) and condition["signal"].strip(),
        "condition signal must be a name",
    )
    check(
        condition["negated"] is True,
        "only a negated conversation condition can be toggled",
    )
    states = space["allowed_states"]
    check(
        isinstance(states, list)
        and states
        and all(type(value) is bool for value in states)
        and len(set(states)) == len(states),
        "allowed_states must contain unique booleans",
    )
    return space


def _condition_ref(space):
    return {"type": "conversation", "name": space["condition"]["signal"]}


def _matches(ref, leaf):
    return (
        isinstance(leaf, dict)
        and leaf.get("type") == "conversation"
        and leaf.get("name") == ref["name"]
    )


def condition_state(recipe, space):
    """Whether the lane already carries the negated condition."""
    decision = named(recipe["decisions"], space["decision"], "decision")
    rules = decision.get("rules") or {}
    check(rules.get("operator") == "AND", "condition edit needs a top-level AND")
    ref = _condition_ref(space)
    signal = next(
        (
            item
            for item in (recipe.get("signals") or {}).get("conversation") or []
            if item.get("name") == ref["name"]
        ),
        None,
    )
    check(signal is not None, "condition signal is not declared")
    source = (signal.get("feature") or {}).get("source") or {}
    check(source.get("type") == "message", "condition signal must read messages")
    check(
        source.get("role")
        in ("assistant", "user", "system", "developer", "tool", "non_user"),
        "condition signal needs a message role",
    )
    check(
        (signal.get("feature") or {}).get("type") == "count",
        "condition signal must be a count",
    )
    present = any(
        item.get("operator") == "NOT"
        and len(item.get("conditions") or []) == 1
        and _matches(ref, item["conditions"][0])
        for item in rules.get("conditions") or []
    )
    return present


def apply_condition(doc, raw, *, present, public_model, config_sha256):
    """Return one candidate config with the guard added or removed."""
    space = load_space(raw)
    check(
        public_model == space["public_model"],
        "space public model differs from the parent",
    )
    check(
        config_sha256 == space["base_config_sha256"],
        "space baseline fingerprint mismatch",
    )
    check(
        present is True or present is False,
        "condition state must be a boolean",
    )
    check(present in space["allowed_states"], "state outside declared space")
    recipe = target(doc, public_model)
    check(recipe["name"] == space["recipe"], "space points to another recipe")
    check(
        condition_state(recipe, space) != present,
        "condition state did not change",
    )
    ref = _condition_ref(space)
    guard = {"operator": "NOT", "conditions": [ref]}
    decisions = []
    for lane in recipe["decisions"]:
        if lane.get("name") != space["decision"]:
            decisions.append(lane)
            continue
        rules = {**(lane.get("rules") or {})}
        conditions = list(rules.get("conditions") or [])
        if present:
            conditions.append(guard)
        else:
            conditions = [
                item
                for item in conditions
                if not (
                    isinstance(item, dict)
                    and item.get("operator") == "NOT"
                    and len(item.get("conditions") or []) == 1
                    and _matches(ref, item["conditions"][0])
                )
            ]
        check(bool(conditions), "removing the condition leaves an empty conjunction")
        rules["conditions"] = conditions
        decisions.append({**lane, "rules": rules})
    changed_recipe = {**recipe, "decisions": decisions}
    changed = {
        **doc,
        "recipes": [
            changed_recipe if item is recipe else item for item in doc["recipes"]
        ],
    }
    return changed, {
        "action": ACTION,
        "decision": space["decision"],
        "signal": space["condition"]["signal"],
        "before": not present,
        "after": present,
    }
