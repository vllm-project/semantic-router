"""Root-local parameter coordinates for behavior classes and their aliases."""

from urllib.parse import quote

from recipe_lab.actions import generation, maintained, projection_action

ACTION_FAMILY = {
    **{action: action for action in maintained.ACTIONS},
    generation.ACTION: generation.ACTION,
    "tool_result_window_upper": "trigger",
    "toggle_conversation_condition": "condition",
    "remove_rule_branch": "branch",
    "semantic_cutoff": "semantic",
    "choice_label": "choice",
    "projection_boundary": "projection",
    "decision_priority": "priority",
    "first_tool_model": "binding",
    "joint_edit": "joint",
}


def window_sites(inventory):
    return inventory["families"]["trigger"]["tool_result_window_upper"]["targets"]


def window_key(target, lower):
    fields = (
        target.get("decision"),
        target.get("lower_signal"),
        target.get("upper_signal"),
    )
    if not all(isinstance(field, str) and field for field in fields):
        return None
    return "window:" + ":".join(quote(field, safe="") for field in fields) + f":{lower}"


def window_class(target, lower, upper, sites):
    # Preserve enrolled class IDs when the legacy lower bound names one site.
    prefix = f"window:{lower}"
    if sum(item["current_lower"] == lower for item in sites) > 1:
        key = window_key(target, lower)
        if not key and target.get("signal"):
            # Older evidence records the upper signal without the lower name.
            matches = [
                site
                for site in sites
                if site["current_lower"] == lower
                and site.get("decision") == target.get("decision")
                and site.get("upper_signal") == target["signal"]
            ]
            if len(matches) == 1:
                key = window_key(matches[0], lower)
        prefix = key or prefix
    return f"{prefix}:{'open' if upper is None else upper}"


def priority_order(node, ranks):
    """A single rank edit preserves every rule and delivery setting."""
    if node.get("family") != "priority" or not ranks or len(ranks) < 2:  # noqa: PLR2004
        return None
    decision, _, value = node["class_id"].removeprefix("priority:").rpartition(":")
    if decision not in ranks or not value.isdigit():
        return None
    changed = {**ranks, decision: int(value)}
    if len(set(changed.values())) != len(changed):
        return None
    return tuple(sorted(changed, key=changed.get, reverse=True))


def edit_class(family, edit, boundaries=(), windows=()):
    if family in maintained.ACTIONS:
        return ":".join(
            [
                family,
                *(quote(str(field), safe="") for field in edit["target"]),
                quote(str(edit["after"]), safe=""),
            ]
        )
    if family == generation.ACTION:
        return ":".join(quote(str(edit[k]), safe="") for k in generation.CLASS_FIELDS)
    if family == "joint":
        return f"joint:{edit['config_sha256']}"
    if family == "trigger":
        return window_class(edit, edit["lower"], edit["after_upper"], windows)
    if family == "condition":
        return f"condition:{edit['decision']}:{edit['signal']}:negated"
    if family == "branch":
        key = f"{edit['type']}:{edit['name']}"
        if edit.get("label") is not None:
            key += f":{edit['label']}"
        return f"branch:{edit['decision']}:{key}"
    if family == "semantic":
        return (
            f"semantic:{edit['signal']}:direct_predicate:"
            f"{float(edit['after_cutoff'])!r}"
        )
    if family == "choice":
        return f"choice:{edit['decision']}:{edit['signal']}:{edit['after_label']}"
    if family == "projection":
        return projection_action.class_id(edit, edit["after_boundary"], boundaries)
    if family == "priority":
        return f"priority:{edit['decision']}:{edit['after_priority']}"
    return f"first_tool:{edit['decision']}:{edit['after_model']}"


def matching_windows(class_id, sites):
    prefix, _, _ = class_id.rpartition(":")
    if len(prefix.split(":")) == 2:  # noqa: PLR2004
        return [site for site in sites if f"window:{site['current_lower']}" == prefix]
    return [site for site in sites if window_key(site, site["current_lower"]) == prefix]


def parameter_key(class_id, inventory=None):
    """Identify the edited field. Unknown/ambiguous legacy IDs stay explorable."""
    parts = class_id.split(":")
    head = parts[0]
    prefix = class_id.rpartition(":")[0]
    if head in maintained.ACTIONS:
        return prefix if ":" in prefix else None
    if head == generation.ACTION:
        if len(parts) != len(generation.CLASS_FIELDS):
            return None
        return class_id if parts[-1] == generation.INHERIT else prefix
    if head == "window":
        if not inventory:
            return prefix if len(parts) in (3, 6) else None
        sites = matching_windows(class_id, window_sites(inventory))
        if len(sites) == 1:
            site = sites[0]
            return window_key(site, site["current_lower"])
        return None
    if head == "projection" and inventory:
        matches = [
            item
            for item in inventory["projection_boundaries"]
            if parts[1:-1]
            in (
                [item["mapping"]],
                [item["mapping"], item["upper_band"], item["lower_band"]],
            )
        ]
        if len(matches) != 1:
            return None
        site = matches[0]
        return ":".join(
            ("projection", site["mapping"], site["upper_band"], site["lower_band"])
        )
    if (
        head == "semantic"
        and len(parts) in (3, 4)
        and parts[2] in ("direct_predicate", "ordered_fallback")
    ):
        return ":".join(parts[:3])
    if head in ("branch", "joint"):
        return class_id
    if (
        head in ("priority", "first_tool", "choice", "condition", "projection")
        and len(parts) >= 3  # noqa: PLR2004
    ):
        return prefix
    if head == "handoff":
        return class_id
    return None


def coordinate(node):
    class_id = node["class_id"]
    return {
        "class_id": class_id,
        "parameter_key": (
            node["parameter_key"]
            if "parameter_key" in node
            else parameter_key(class_id)
        ),
        "value": node.get("representative"),
        "config_sha256": node.get("config_sha256"),
        **({"proposal": node["proposal"]} if node.get("proposal") else {}),
        **({"delivery": node["delivery"]} if node.get("delivery") else {}),
        **(
            {"window_summary": node["window_summary"]}
            if "window_summary" in node
            else {}
        ),
        "partial": node.get("partial", False),
        "direction": node.get("direction"),
        "magnitude": node.get("magnitude"),
    }


def coordinates(node):
    return node.get("coordinates") or [coordinate(node)]


def measured_coordinate(node, study):
    coords = coordinates(node)
    actual = study.get("class_id")
    if actual:
        return next((coord for coord in coords if coord["class_id"] == actual), None)
    # Old merged receipts do not prove which alias the operator executed.
    return coords[0] if len(coords) == 1 and not node.get("merged_from") else None
