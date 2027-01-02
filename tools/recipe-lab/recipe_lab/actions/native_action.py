"""Materialize an exact value in one parent-bound native edit space."""

import json
from functools import partial

import yaml

from recipe_lab.actions import (
    condition_action,
    generation,
    maintained,
    rule_branch_action,
)
from recipe_lab.actions.choice_action import apply_choice
from recipe_lab.actions.first_tool_action import first_tool_edit
from recipe_lab.actions.priority_action import apply_priority
from recipe_lab.actions.projection_action import apply_projection
from recipe_lab.actions.semantic_space import apply_semantic
from recipe_lab.actions.window_action import apply_window, load_space, space_mapping
from recipe_lab.core.loop_evidence import check, digest, require_isolated, target
from recipe_lab.core.routing_semantics import requires_router


def parameter(space):
    """Identify the concrete configuration field addressed by a native action."""
    members = {
        generation.ACTION: ("decision", "field"),
        "decision_priority": ("decision",),
        "first_tool_model": ("decision",),
        "choice_label": ("decision", "signal"),
        "semantic_cutoff": ("signal",),
        "projection_boundary": ("mapping", "upper_band", "lower_band"),
        "tool_result_window_upper": ("decision", "lower_signal", "upper_signal"),
        "toggle_conversation_condition": ("decision", "condition"),
        "remove_rule_branch": ("decision", "branch"),
    }
    action = space.get("action")
    check(action in members, "a joint edit requires two single native edits")
    return (
        action,
        *(json.dumps(space.get(k), sort_keys=True) for k in members[action]),
    )


def apply(doc, raw, value, *, public_model, config_sha256):
    _, edit = bind(doc, raw, public_model=public_model, config_sha256=config_sha256)
    return edit(value)


def bind(doc, raw, *, public_model, config_sha256):
    """Parse a declaration once and reuse the same editor across its values."""
    space = space_mapping(raw)
    return space, partial(
        _apply, doc, raw, space, public_model=public_model, config_sha256=config_sha256
    )


def _apply(doc, raw, space, value, *, public_model, config_sha256):
    action = space["action"]
    args = {"public_model": public_model, "config_sha256": config_sha256}
    if action in maintained.ACTIONS:
        return maintained.apply(doc, space, value, **args)
    if action == generation.ACTION:
        return generation.apply(doc, space, value, **args)
    if action == "joint_edit":
        check(
            not requires_router(target(doc, public_model), doc),
            "joint edits require a statically replayable deployment",
        )
        check(
            set(space)
            == {
                "schema",
                "action",
                "base_config_sha256",
                "public_model",
                "recipe",
                "steps",
            }
            and space["schema"] == "recipe-lab-joint-space-v1"
            and space["public_model"] == public_model
            and space["base_config_sha256"] == config_sha256
            and space["recipe"] == require_isolated(doc, public_model)["name"]
            and isinstance(space["steps"], list)
            and len(space["steps"]) == 2  # noqa: PLR2004
            and value == "apply",
            "invalid parent-bound joint edit",
        )
        draft, components = doc, []
        fields = set()
        for step in space["steps"]:
            check(
                isinstance(step, dict)
                and set(step) == {"space", "value"}
                and isinstance(step["space"], dict)
                and step["space"].get("action") != "joint_edit",
                "a joint edit requires two single native edits",
            )
            field = parameter(step["space"])
            check(field not in fields, "joint components edit the same parameter")
            fields.add(field)
            raw_step = json.dumps(step["space"]).encode()
            if components:
                apply(doc, raw_step, step["value"], **args)
            draft, edit = apply(draft, raw_step, step["value"], **args)
            components.append(edit)
        return draft, {
            "action": action,
            "components": components,
            "config_sha256": config_hash(draft),
        }
    if action == "tool_result_window_upper":
        return apply_window(doc, load_space(raw), upper=value, **args)
    if action == "first_tool_model":
        return first_tool_edit(doc, raw, model=value, **args)
    if action == "decision_priority":
        return apply_priority(doc, raw, priority=value, **args)
    if action == "choice_label":
        return apply_choice(doc, raw, label=value, **args)
    if action == "semantic_cutoff":
        return apply_semantic(doc, raw, cutoff=value, **args)
    if action == "toggle_conversation_condition":
        return condition_action.apply_condition(doc, raw, present=value, **args)
    if action == "remove_rule_branch":
        return rule_branch_action.apply_branch(doc, raw, value=value, **args)
    if action == "projection_boundary":
        return apply_projection(doc, raw, value=value, **args)
    raise ValueError(f"unsupported native edit action: {action}")


def config_hash(doc):
    return digest(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).encode())
