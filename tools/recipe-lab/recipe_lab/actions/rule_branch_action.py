"""Remove one declared SystemOne branch from a decision's disjunction.

A decision such as a strong-lane gate may require any one of several semantic
conditions. Dropping one branch makes the gate narrower, so the requests that
only satisfied that branch fall through to the next matching decision. This
editor only deletes a leaf the space names; it never adds a condition or
changes a signal's own predicate.
"""

from __future__ import annotations

from recipe_lab.actions.window_action import named, space_mapping
from recipe_lab.core.loop_evidence import check, sha, target

SCHEMA = "recipe-lab-rule-branch-space-v1"
ACTION = "remove_rule_branch"
REF_FIELDS = {"type", "name", "label"}


def load_space(raw):
    space = space_mapping(raw)
    fields = {
        "schema",
        "action",
        "base_config_sha256",
        "public_model",
        "recipe",
        "decision",
        "branch",
    }
    check(
        set(space) == fields,
        f"unexpected or missing space fields: {set(space) ^ fields}",
    )
    check(space["schema"] == SCHEMA, "unsupported rule-branch space schema")
    check(space["action"] == ACTION, "unsupported rule-branch edit action")
    sha(space["base_config_sha256"])
    for key in ("public_model", "recipe", "decision"):
        check(isinstance(space[key], str) and space[key].strip(), f"invalid {key}")
    branch = space["branch"]
    check(
        isinstance(branch, dict) and branch and set(branch) <= REF_FIELDS,
        "branch must declare only type, name and an optional label",
    )
    check(
        branch.get("type") == "systemone",
        "only a declared SystemOne branch can be removed",
    )
    check("name" in branch, "branch must declare a name")
    for key in ("name", "label"):
        if key in branch:
            check(
                isinstance(branch[key], str) and branch[key].strip(),
                f"branch {key} must be a name",
            )
    return space


def branch_ref(space):
    """The exact leaf the space removes."""
    branch = space["branch"]
    return {
        "type": branch["type"],
        "name": branch["name"],
        "label": branch.get("label"),
    }


def branch_key(ref):
    """A stable class suffix for one declared leaf."""
    key = f"{ref['type']}:{ref['name']}"
    if ref.get("label") is not None:
        key += f":{ref['label']}"
    return key


def _matches(leaf, ref):
    return (
        isinstance(leaf, dict)
        and leaf.get("type") == ref["type"]
        and leaf.get("name") == ref["name"]
        and leaf.get("label") == ref["label"]
        and set(leaf) <= {"type", "name", "label", "predicate"}
    )


def _remove(node, ref, hits):
    if not isinstance(node, dict):
        return node
    conditions = node.get("conditions")
    if not isinstance(conditions, list):
        return node
    kept = []
    for item in conditions:
        if node.get("operator") == "OR" and _matches(item, ref):
            hits.append(len(conditions))
        else:
            kept.append(_remove(item, ref, hits))
    return {**node, "conditions": kept}


def branch_state(recipe, space):
    """Validate that the declared branch is one child of exactly one OR node."""
    decision = named(recipe["decisions"], space["decision"], "decision")
    rules = decision.get("rules")
    check(isinstance(rules, dict), "rule-branch edit needs decision rules")
    ref = branch_ref(space)
    hits = []
    _remove(rules, ref, hits)
    check(
        len(hits) == 1,
        "the declared branch must be one direct child of exactly one OR node",
    )
    check(
        hits[0] >= 3,  # noqa: PLR2004
        "removing this branch would leave a one-condition disjunction",
    )
    return True


def discover(recipe):
    """Enumerate direct disjuncts and explain why a particular leaf cannot be removed."""

    def leaves(node):
        for child in node.get("conditions") or []:
            if "conditions" in child:
                yield from leaves(child)
            elif node.get("operator") == "OR":
                yield child

    for lane in recipe.get("decisions") or []:
        seen = set()
        for leaf in leaves(lane.get("rules") or {}):
            if not leaf.get("name"):
                continue
            ref = {k: leaf[k] for k in ("type", "name", "label") if k in leaf}
            key = branch_key(ref)
            if key in seen:
                continue
            seen.add(key)
            site = {"decision": lane["name"], "branch": ref}
            if leaf.get("type") != "systemone":
                yield {
                    **site,
                    "editable": False,
                    "reason": "only SystemOne OR branches support removal",
                }
                continue
            try:
                branch_state(recipe, site)
            except ValueError as error:
                yield {**site, "editable": False, "reason": str(error)}
            else:
                yield {**site, "editable": True}


def apply_branch(doc, raw, *, public_model, config_sha256, value=None):
    """Return the candidate config with the declared branch removed."""
    space = load_space(raw)
    check(
        public_model == space["public_model"],
        "space public model differs from the parent",
    )
    check(
        config_sha256 == space["base_config_sha256"],
        "space baseline fingerprint mismatch",
    )
    recipe = target(doc, public_model)
    check(recipe["name"] == space["recipe"], "space points to another recipe")
    ref = branch_ref(space)
    key = branch_key(ref)
    check(value is None or value == key, "value differs from the declared branch")
    branch_state(recipe, space)
    decisions = []
    for lane in recipe["decisions"]:
        if lane.get("name") != space["decision"]:
            decisions.append(lane)
            continue
        hits = []
        decisions.append({**lane, "rules": _remove(lane.get("rules"), ref, hits)})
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
        "type": ref["type"],
        "name": ref["name"],
        "label": ref["label"],
        "before": True,
        "after": False,
    }
