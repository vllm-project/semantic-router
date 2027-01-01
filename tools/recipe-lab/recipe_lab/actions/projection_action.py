"""Move one shared boundary between two projection threshold bands."""

from recipe_lab.actions.window_action import named, space_mapping
from recipe_lab.core.loop_evidence import check, is_number, require_isolated, sha


def _shifted(floor, before, ceiling):
    """One deterministic interior value on each side of the shared boundary."""
    values = []
    if is_number(floor) and before > floor:
        values.append((floor + before) / 2)
    elif floor is None:
        values.append(before / 2)
    if is_number(ceiling) and ceiling > before:
        values.append((before + ceiling) / 2)
    result = []
    for raw_value in values:
        value = round(raw_value, 6)
        if value == before:
            continue
        if is_number(floor) and value <= floor:
            continue
        if is_number(ceiling) and value >= ceiling:
            continue
        result.append(value)
    return sorted(set(result))


def _bands(mapping):
    outputs = mapping.get("outputs")
    if not isinstance(outputs, list) or len(outputs) < 2:  # noqa: PLR2004
        return None
    if any(not isinstance(output, dict) for output in outputs):
        return None
    names = [output.get("name") for output in outputs]
    if any(not isinstance(name, str) for name in names) or len(set(names)) != len(
        names
    ):
        return None
    return outputs


def targets(recipe):
    """Every shared gte/lt boundary between adjacent threshold bands."""
    projections = recipe.get("projections")
    if not isinstance(projections, dict):
        return []
    result = []
    for mapping in projections.get("mappings") or []:
        if not isinstance(mapping, dict) or mapping.get("method") != "threshold_bands":
            continue
        outputs = _bands(mapping)
        if outputs is None:
            continue
        for index in range(len(outputs) - 1):
            upper, lower = outputs[index], outputs[index + 1]
            before = upper.get("lt")
            if not is_number(before) or lower.get("gte") != before:
                continue
            floor = upper.get("gte")
            if floor is not None and not is_number(floor):
                floor = None
            ceiling = lower.get("lt")
            if ceiling is not None and not is_number(ceiling):
                ceiling = None
            classes = _shifted(floor, before, ceiling)
            result.append(
                {
                    "mapping": mapping["name"],
                    "upper_band": upper["name"],
                    "lower_band": lower["name"],
                    "current": before,
                    "classes": classes,
                    "editable": bool(classes),
                    "reason": (
                        None
                        if classes
                        else "no interior score lies beside this boundary"
                    ),
                }
            )
    return result


def edit_space(target, recipe_name, base_sha, public):
    return {
        "schema": "recipe-lab-projection-space-v1",
        "action": "projection_boundary",
        "base_config_sha256": base_sha,
        "public_model": public,
        "recipe": recipe_name,
        "mapping": target["mapping"],
        "upper_band": target["upper_band"],
        "lower_band": target["lower_band"],
        "before": target["current"],
        "allowed_values": target["classes"],
    }


def class_id(target, value, boundaries):
    """Keep single-boundary IDs stable and distinguish edits to adjacent cuts."""
    mapping = target["mapping"]
    if sum(item["mapping"] == mapping for item in boundaries) > 1:
        mapping = f"{mapping}:{target['upper_band']}:{target['lower_band']}"
    return f"projection:{mapping}:{float(value)!r}"


def apply_projection(doc, raw, *, public_model, config_sha256, value):
    space = space_mapping(raw)
    identity = ("public_model", "recipe", "mapping", "upper_band", "lower_band")
    allowed = space.get("allowed_values")
    check(
        set(space)
        == {
            "schema",
            "action",
            "base_config_sha256",
            *identity,
            "before",
            "allowed_values",
        }
        and space["schema"] == "recipe-lab-projection-space-v1"
        and space["action"] == "projection_boundary",
        "expected a projection-boundary action declaration",
    )
    check(
        sha(space["base_config_sha256"]) == config_sha256
        and space["public_model"] == public_model,
        "projection space differs from the parent",
    )
    check(
        all(isinstance(space[k], str) and space[k].strip() for k in identity)
        and is_number(space["before"]),
        "expected named projection targets and the current boundary",
    )
    check(
        isinstance(allowed, list)
        and allowed
        and all(is_number(item) for item in allowed)
        and len(set(allowed)) == len(allowed),
        "allowed_values must contain unique finite numbers",
    )
    recipe = require_isolated(doc, public_model)
    check(
        recipe["name"] == space["recipe"], "projection space points to another recipe"
    )
    projections = recipe.get("projections")
    check(isinstance(projections, dict), "the recipe declares no projections")
    mapping = named(
        projections.get("mappings") or [], space["mapping"], "projection mapping"
    )
    check(
        mapping.get("method") == "threshold_bands",
        "projection boundaries require threshold_bands",
    )
    outputs = _bands(mapping)
    check(outputs is not None, "the mapping needs named threshold bands")
    names = [output["name"] for output in outputs]
    check(
        space["upper_band"] in names and space["lower_band"] in names,
        "the declared bands are not in this mapping",
    )
    index = names.index(space["upper_band"])
    check(
        names.index(space["lower_band"]) == index + 1,
        "the two bands must be adjacent",
    )
    upper, lower = outputs[index], outputs[index + 1]
    before = space["before"]
    check(
        upper.get("lt") == before and lower.get("gte") == before,
        "the declared boundary does not match the parent",
    )
    check(
        is_number(value) and value in allowed and value != before,
        "choose another declared boundary",
    )
    floor = upper.get("gte")
    if is_number(floor):
        check(value > floor, "the boundary must stay above the previous band")
    ceiling = lower.get("lt")
    if is_number(ceiling):
        check(value < ceiling, "the boundary must stay inside the lower band")
    changed = [
        (
            {**output, "lt": value}
            if output is upper
            else {**output, "gte": value} if output is lower else output
        )
        for output in outputs
    ]
    changed_mapping = {**mapping, "outputs": changed}
    replacement = {
        **recipe,
        "projections": {
            **projections,
            "mappings": [
                changed_mapping if item is mapping else item
                for item in projections.get("mappings") or []
            ],
        },
    }
    return {
        **doc,
        "recipes": [replacement if item is recipe else item for item in doc["recipes"]],
    }, {
        "action": space["action"],
        "mapping": space["mapping"],
        "upper_band": space["upper_band"],
        "lower_band": space["lower_band"],
        "before_boundary": before,
        "after_boundary": value,
        "request_scope": "requests whose projection score crosses the moved boundary",
    }
