"""Materialize an exact value in one parent-bound native edit space."""

from recipe_lab.actions import condition_action, rule_branch_action
from recipe_lab.actions.choice_action import apply_choice
from recipe_lab.actions.first_tool_action import first_tool_edit
from recipe_lab.actions.priority_action import apply_priority
from recipe_lab.actions.projection_action import apply_projection
from recipe_lab.actions.semantic_space import apply_semantic
from recipe_lab.actions.window_action import apply_window, load_space, space_mapping


def apply(doc, raw, value, *, public_model, config_sha256):
    action = space_mapping(raw)["action"]
    args = {"public_model": public_model, "config_sha256": config_sha256}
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
