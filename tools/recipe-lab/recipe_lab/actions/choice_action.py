"""Change which declared choice label one decision reads."""

from recipe_lab.actions.window_action import named, space_mapping
from recipe_lab.core.loop_evidence import check, require_isolated, sha


def _matches(tree, leaf):
    return (
        isinstance(tree, dict)
        and tree.get("type") == leaf["type"]
        and tree.get("name") == leaf["name"]
        and tree.get("label") == leaf["label"]
    )


def _count(tree, leaf):
    if isinstance(tree, list):
        return sum(_count(item, leaf) for item in tree)
    if isinstance(tree, dict):
        return int(_matches(tree, leaf)) + sum(
            _count(value, leaf) for value in tree.values()
        )
    return 0


def _replace(tree, before, after):
    if isinstance(tree, list):
        return [_replace(item, before, after) for item in tree]
    if not isinstance(tree, dict):
        return tree
    if _matches(tree, before):
        # Keep condition-level predicates and any other leaf fields.
        return {**tree, "label": after["label"]}
    return {key: _replace(value, before, after) for key, value in tree.items()}


def _choices(signal):
    question = signal.get("question") or {}
    if question.get("type") != "choice":
        return None
    keys = [
        choice.get("key")
        for choice in question.get("choices") or []
        if isinstance(choice, dict)
    ]
    if len(keys) < 2 or len(set(keys)) != len(keys):  # noqa: PLR2004
        return None
    return keys


def targets(recipe):
    """Every single-label SystemOne reference on one static decision."""
    signals = recipe.get("signals", {}).get("systemone") or []
    by_name = {
        signal.get("name"): signal for signal in signals if isinstance(signal, dict)
    }
    result = []
    for lane in recipe.get("decisions", []):
        algorithm = lane.get("algorithm") or {}
        if algorithm.get("type") != "static":
            continue
        counts = {}
        for leaf in _walk(lane.get("rules") or {}):
            if leaf.get("type") == "systemone" and "label" in leaf:
                key = (leaf["name"], leaf["label"])
                counts[key] = counts.get(key, 0) + 1
        for (name, label), count in sorted(counts.items()):
            signal = by_name.get(name)
            keys = _choices(signal) if signal else None
            if not keys or label not in keys:
                continue
            alternatives = [key for key in keys if key != label]
            result.append(
                {
                    "decision": lane["name"],
                    "signal": name,
                    "current_label": label,
                    "classes": alternatives,
                    "editable": count == 1,
                    "reason": (
                        None
                        if count == 1
                        else "the decision references this label more than once"
                    ),
                }
            )
    return result


def _walk(tree):
    if isinstance(tree, list):
        for item in tree:
            yield from _walk(item)
    elif isinstance(tree, dict):
        if "type" in tree and "name" in tree:
            yield tree
        for value in tree.values():
            yield from _walk(value)


def apply_choice(doc, raw, *, public_model, config_sha256, label):
    space = space_mapping(raw)
    identity = ("public_model", "recipe", "decision", "signal")
    allowed = space.get("allowed_labels")
    check(
        set(space)
        == {
            "schema",
            "action",
            "base_config_sha256",
            *identity,
            "before_label",
            "allowed_labels",
        }
        and space["schema"] == "recipe-lab-choice-space-v1"
        and space["action"] == "choice_label",
        "expected a choice-label action declaration",
    )
    check(
        sha(space["base_config_sha256"]) == config_sha256
        and space["public_model"] == public_model,
        "choice space differs from the parent",
    )
    check(
        all(isinstance(space[k], str) and space[k].strip() for k in identity)
        and isinstance(space["before_label"], str)
        and space["before_label"].strip(),
        "expected named choice targets",
    )
    check(
        isinstance(allowed, list)
        and allowed
        and all(isinstance(value, str) and value.strip() for value in allowed)
        and len(set(allowed)) == len(allowed),
        "allowed_labels must contain unique choice keys",
    )
    recipe = require_isolated(doc, public_model)
    check(recipe["name"] == space["recipe"], "choice space points to another recipe")
    signal = named(
        recipe.get("signals", {}).get("systemone") or [],
        space["signal"],
        "systemone signal",
    )
    keys = _choices(signal)
    check(keys is not None, "choice edits require a choice question with unique keys")
    check(space["before_label"] in keys, "the before label is not declared")
    check(
        label in allowed and label in keys and label != space["before_label"],
        "choose another declared label",
    )
    decision = named(recipe["decisions"], space["decision"], "decision")
    check(
        (decision.get("algorithm") or {}).get("type") == "static",
        "choice edits require a static decision",
    )
    before = {
        "type": "systemone",
        "name": space["signal"],
        "label": space["before_label"],
    }
    check(
        _count(decision.get("rules") or {}, before) == 1,
        "the decision must reference the declared label exactly once",
    )
    after = {**before, "label": label}
    changed = {
        **decision,
        "rules": _replace(decision["rules"], before, after),
    }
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
        "signal": space["signal"],
        "before_label": space["before_label"],
        "after_label": label,
        "request_scope": "requests whose answer to this question changes from the before label to the after label",
    }
