"""Derive a read-only search tree from the ledger and completed studies.

The tree is a pure projection of the evidence bundle: the parent measurement,
the planning-space inventory of its recipe, the completed schedule cards and
optional signal evidence. It never writes to the ledger and never dispatches.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from recipe_lab.actions import edit_spaces as space_inputs
from recipe_lab.actions import generation, projection_action, semantic_space
from recipe_lab.actions.window_action import space_mapping, window_bounds
from recipe_lab.core import workset
from recipe_lab.core.loop_evidence import check, digest, is_number
from recipe_lab.evidence import decision_summary
from recipe_lab.planning.planning_space import build_space, native_edits
from recipe_lab.search import (
    baselines,
    control_map,
    coverage,
    delivery_search,
    exposure,
    interactions,
    legacy_comparisons,
    parameter_space,
)
from recipe_lab.search.allocator import MECHANISMS
from recipe_lab.search.interventions import Interventions

SCHEMA = "recipe-lab-search-tree-v1"
FAMILIES = control_map.FAMILIES
# Design A1: an elapsed-only advance is worth at most one unit at this fraction.
REWARD_THETA = 0.10
EXTERNAL_UNMATCHED = (
    "study parent is outside the evidence bundle",
    "comparison baseline is outside the evidence bundle",
)


def local_studies(tree):
    """Studies that belong to this root: its classes and its ancestry path.

    A study whose baseline is outside the root's ancestry measures another
    branch, so it is reported as unmatched and never feeds the mode history.
    """
    rows = [
        study
        for family in tree["root"]["families"]
        for item in family["classes"]
        for study in item["trials"]
    ]
    # Replay can prune a class with only deferred or invalid (unscored) trials.
    rows.extend(
        study
        for item in tree["root"].get("excluded_classes", [])
        for study in item.get("trials", [])
    )
    rows.extend(
        study
        for study in tree["root"].get("unmatched_studies") or []
        if study.get("unmatched_reason") not in EXTERNAL_UNMATCHED
    )
    for entry in tree["root"].get("ancestry") or []:
        rows.extend(entry.get("studies") or [])
    return rows


def _loop():
    from recipe_lab import loop  # noqa: PLC0415

    return loop


def _number(value):
    return str(value) if isinstance(value, int) else repr(float(value))


def _semantic_direction(site, after, strong, fast):
    if site.get("shape") == "ordered_fallback":
        return "toward_fast"
    before = site.get("before")
    models = site.get("models") or []
    if (
        len(models) != 1
        or not is_number(before)
        or not is_number(after)
        or after == before
    ):
        return "ambiguous"
    if models[0] == fast:
        return "toward_fast" if after < before else "toward_strong"
    if models[0] == strong:
        return "toward_fast" if after > before else "toward_strong"
    return "ambiguous"


def _window_bounds(inventory, class_id):
    sites = parameter_space.matching_windows(
        class_id, parameter_space.window_sites(inventory)
    )
    if len(sites) != 1:
        return None
    upper = class_id.rsplit(":", 1)[-1]
    return sites[0].get("current_upper"), None if upper == "open" else float(upper)


def _class_direction(family, class_id, inventory, control, strong, fast):
    if family == "binding":
        return _direction(control, [class_id.split(":", 2)[-1]], strong, fast)
    if family in ("priority", "choice"):
        decision = class_id.split(":", 2)[1]
        models = _lane(inventory, decision).get("models") or []
        return _direction(control, models, strong, fast)
    if family == "trigger":
        return _direction(
            control, [], strong, fast, bounds=_window_bounds(inventory, class_id)
        )
    if family == "condition":
        decision = class_id.split(":", 2)[1]
        return _direction(
            control, _lane(inventory, decision).get("models") or [], strong, fast
        )
    if family == "semantic":
        parts = class_id.split(":")
        site = next(
            (
                item
                for item in inventory.get("semantic_thresholds") or []
                if item.get("signal") == parts[1]
            ),
            None,
        )
        after = None
        if len(parts) >= 4 and parts[2] == "direct_predicate":  # noqa: PLR2004
            try:
                after = float(parts[3])
            except ValueError:
                after = None
        return (
            _semantic_direction(site, after, strong, fast)
            if site is not None
            else "ambiguous"
        )
    return _direction(control, [], strong, fast)


def _representative(family, class_id, action):
    if family == "trigger":
        upper = action.get("after_upper")
        if upper is not None:
            return upper
        parts = class_id.split(":")
        if parts[0] == "window":
            return None if parts[-1] == "open" else int(parts[-1])
        return None
    if family == "priority":
        try:
            return int(class_id.rsplit(":", 1)[1])
        except ValueError:
            return None
    if family in ("projection", "semantic"):
        try:
            return float(class_id.rsplit(":", 1)[1])
        except ValueError:
            return (action.get("predicate") or {}).get("after")
    if family in ("choice", "binding"):
        return class_id.rsplit(":", 1)[1]
    return (action.get("predicate") or {}).get("after")


def _space_target(path, card, action, doc=None, boundaries=(), windows=()):
    """Recover a native-edit class from the card's pinned edit space."""
    candidate = (action or {}).get("candidate")
    name = card.get("space")
    if not isinstance(candidate, str) or not isinstance(name, str) or not name:
        return None, None
    try:
        raw = (path.parent / name).read_bytes()
        space = space_mapping(raw)
    except (OSError, ValueError):
        return None, None
    prefix = f"edit-{digest(raw)[:12]}-"
    if not candidate.startswith(prefix):
        return None, None
    value = candidate[len(prefix) :]
    try:
        kind = space["action"]
        if kind == "decision_priority":
            return "priority", f"priority:{space['decision']}:{_number(int(value))}"
        if kind == "choice_label":
            return "choice", f"choice:{space['decision']}:{space['signal']}:{value}"
        if kind == "projection_boundary":
            return (
                "projection",
                projection_action.class_id(space, value, boundaries),
            )
        if kind == "first_tool_model":
            return "binding", f"first_tool:{space['decision']}:{value}"
        if kind == "semantic_cutoff":
            return (
                "semantic",
                f"semantic:{space['signal']}:direct_predicate:{_number(float(value))}",
            )
        if kind == "toggle_conversation_condition":
            return (
                "condition",
                f"condition:{space['decision']}:{space['condition']['signal']}:negated",
            )
        if kind == "remove_rule_branch":
            return (
                "branch",
                _branch_class(
                    {
                        "decision": space["decision"],
                        "type": space["branch"]["type"],
                        "name": space["branch"]["name"],
                        "label": space["branch"].get("label"),
                    }
                ),
            )
        if kind == "tool_result_window_upper":
            lower = action.get("lower")
            if not isinstance(lower, int) or isinstance(lower, bool):
                if doc is None:
                    return None, None
                lower, _ = window_bounds(doc, space)
            return "trigger", parameter_space.window_class(
                space, lower, int(value), windows
            )
    except (KeyError, TypeError, ValueError):
        return None, None
    return None, None


def _lane(inventory, name):
    return next(
        (lane for lane in inventory.get("decisions") or [] if lane["name"] == name),
        {},
    )


def _direction(control, models, strong, fast, *, bounds=None):
    rule = control["direction"]
    if rule == "window":
        if not bounds:
            return "ambiguous"
        before, after = bounds
        if after is None:
            return "ambiguous" if before is None else "toward_fast"
        if before is None:
            return "toward_strong"
        if after > before:
            return "toward_fast"
        if after < before:
            return "toward_strong"
        return "ambiguous"
    if rule.startswith("fixed:"):
        return rule.split(":", 1)[1]
    if not models:
        return "ambiguous"
    if models[0] == fast:
        return "toward_fast"
    if models[0] == strong:
        return "toward_strong"
    return "ambiguous"


def _evidence_card(path):
    raw = Path(path).read_bytes()
    return {"path": str(Path(path).resolve()), "card_sha256": digest(raw)}


def _class(payload):
    return {
        "class_id": payload["class_id"],
        "family": payload["family"],
        "representative": payload["representative"],
        "ordered": payload["ordered"],
        "direction": payload["direction"],
        "editable": payload["editable"],
        "source": payload["source"],
        "parent": bool(payload.get("parent", False)),
        "config_sha256": payload.get("config_sha256"),
        "aliases": [payload["class_id"]],
        "merged_from": [],
        "untried": False,
        "changed_requests": None,
        "exposure_seconds": None,
        "magnitude": None,
        "signature": None,
        "directions": None,
        "mechanisms": {},
        "trials": [],
        "n": 0,
        "reward_sum": 0.0,
        "reward_mean": None,
        "reward_max": None,
    }


def _representative_key(node):
    """Order a class by its representative, falling back to the class id."""
    value = node.get("representative")
    if isinstance(value, bool):
        return (1, 0.0, node["class_id"])
    if isinstance(value, (int, float)):
        return (0, float(value), node["class_id"])
    return (1, 0.0, node["class_id"])


def _priority_order(node, ranks):
    """A single rank edit preserves every rule and delivery setting."""
    if node["family"] != "priority" or not ranks or len(ranks) < 2:  # noqa: PLR2004
        return None
    decision, _, value = node["class_id"].removeprefix("priority:").rpartition(":")
    if decision not in ranks or not value.isdigit():
        return None
    changed = {**ranks, decision: int(value)}
    if len(set(changed.values())) != len(changed):
        return None
    return tuple(sorted(changed, key=changed.get, reverse=True))


def _merge_classes(classes, by_id, families, *, ranks=None, replay=True):
    """Merge identical priority orders even with partial or absent replay.

    Other families need complete evidence with matching destinations. Preserve
    separate studies under the canonical class so repeats still count.
    """
    grouped = {}
    for node in list(classes):
        for study in node.get("trials") or []:
            study.setdefault("class_id", node["class_id"])
        order = _priority_order(node, ranks)
        if order:
            if order == tuple(sorted(ranks, key=ranks.get, reverse=True)):
                node["parent"] = True
            # Lowering a strong lane can send requests to the fast lane.
            # The edited lane alone does not determine the direction.
            counts = node.get("directions") or {}
            observed = [
                key for key in ("toward_fast", "toward_strong") if counts.get(key)
            ]
            node["direction"] = (
                observed[0] if replay and len(observed) == 1 else "ambiguous"
            )
            grouped.setdefault(("priority_order", order), []).append(node)
            continue
        signature = node.get("signature")
        if (
            not replay
            or node.get("stage_exclusion")
            or node.get("partial")
            or node.get("unknown_routes")
            or node.get("unknown_conditions")
            or not signature
        ):
            continue
        family = node["family"]
        # Two different boundaries can move the same rows into different lanes.
        group = node["class_id"].rsplit(":", 1)[0] if family == "projection" else family
        if (
            node.get("route_digest")
            and node.get("delivery")
            and family != generation.ACTION
        ):
            # A complete vector includes destinations, unlike the set of changed IDs.
            group = (
                "native_delivery"
                if node.get("source") == "native_delivery"
                else "static_delivery"
            )
        behavior = node.get("route_digest") or tuple(signature)
        grouped.setdefault((group, behavior), []).append(node)
    for nodes in grouped.values():
        if len(nodes) == 1:
            continue
        observed = [node for node in nodes if node.get("signature") is not None]
        available = observed or nodes
        declared = [node for node in available if node.get("declared")]
        if nodes[0].get("source") == "native_delivery":
            # Keep ordered coordinates addressable and prefer a single edit
            # over a redundant joint one. All other proposals remain aliases.
            declared = [n for n in available if n["ordered"]] or [
                n for n in available if n["family"] != "joint"
            ]
        canonical = min(
            declared or available,
            key=(
                _representative_key
                if nodes[0].get("ordered")
                else lambda node: (2, 0.0, node["class_id"])
            ),
        )
        aliases = sorted(node["class_id"] for node in nodes)
        canonical["coordinates"] = sorted(
            (parameter_space.coordinate(node) for node in nodes),
            key=lambda coord: coord["class_id"],
        )
        canonical["aliases"] = aliases
        canonical["merged_from"] = sorted(
            node["class_id"] for node in nodes if node is not canonical
        )
        canonical["equivalence"] = (
            "priority_order" if _priority_order(canonical, ranks) else "replayed_routes"
        )
        canonical["editable"] = any(node["editable"] for node in nodes)
        canonical["trials"] = sorted(
            (study for node in nodes for study in node["trials"]),
            key=lambda study: study.get("order", 0),
        )
        canonical["untried"] = not canonical["trials"]
        directions = [
            node.get("directions") for node in nodes if node.get("directions")
        ]
        if directions:
            canonical["directions"] = directions[0]
        mechanisms = {}
        for node in nodes:
            for name, count in (node.get("mechanisms") or {}).items():
                mechanisms[name] = mechanisms.get(name, 0) + count
        canonical["mechanisms"] = dict(sorted(mechanisms.items()))
        for node in nodes:
            if node is canonical:
                continue
            classes.remove(node)
            by_id.pop(node["class_id"], None)
        by_id[canonical["class_id"]] = canonical
    for family in families:
        family["classes"] = [
            node["class_id"] for node in classes if node["family"] == family["family"]
        ]


def _edit_space_classes(
    doc,
    spaces,
    parent,
    strong,
    fast,
    controls,
    inventory,
    by_id,
    classes,
    families,
    *,
    automatic=(),
):
    """Add the untried classes a pinned window edit space declares."""
    trigger = next(family for family in families if family["family"] == "trigger")
    condition_family = next(
        family for family in families if family["family"] == "condition"
    )
    branch_family = next(family for family in families if family["family"] == "branch")
    trigger_control = next(
        row for row in controls["families"] if row["name"] == "trigger"
    )
    condition_control = next(
        row for row in controls["families"] if row["name"] == "condition"
    )
    branch_control = next(
        row for row in controls["families"] if row["name"] == "branch"
    )
    proposals = {}
    explicit = set()
    for raw_space in dict.fromkeys([*spaces, *automatic]):
        payload = (
            raw_space if isinstance(raw_space, bytes) else Path(raw_space).read_bytes()
        )
        for candidate, changed in native_edits(
            doc,
            payload,
            base_sha=parent["config_sha256"],
            public_model=parent["public_model"],
            strong=strong,
            fast=fast,
        ):
            edit = candidate.get("edit") or {}
            config_sha256 = digest(
                yaml.safe_dump(changed, sort_keys=False, allow_unicode=True).encode()
            )
            family = parameter_space.ACTION_FAMILY[edit["action"]]
            class_id = parameter_space.edit_class(
                family,
                edit,
                inventory["projection_boundaries"],
                parameter_space.window_sites(inventory),
            )
            if raw_space in spaces:
                explicit.add(class_id)
            if class_id in proposals:
                check(
                    proposals[class_id][0] == config_sha256,
                    "ambiguous native class on this parent",
                )
                continue
            proposals[class_id] = (
                config_sha256,
                {"space": space_mapping(payload), "value": candidate["value"]},
            )
            if class_id in by_id:
                by_id[class_id]["config_sha256"] = config_sha256
                if family == "priority" and raw_space in spaces:
                    by_id[class_id]["declared"] = True
                continue
            if family == "trigger":
                upper = edit["after_upper"]
                node = _class(
                    {
                        "class_id": class_id,
                        "family": "trigger",
                        "representative": upper,
                        "ordered": trigger_control["ordered"],
                        "direction": _direction(
                            trigger_control,
                            [],
                            strong,
                            fast,
                            bounds=(edit.get("before_upper"), upper),
                        ),
                        "editable": True,
                        "source": "declared_edit_space",
                        "config_sha256": config_sha256,
                    }
                )
                classes.append(node)
                by_id[class_id] = node
                trigger["classes"].append(class_id)
            elif family == generation.ACTION:
                group = next((f for f in families if f["family"] == family), None)
                if group is None:
                    group = {
                        "family": family,
                        "classes": [],
                        "editable": True,
                        "ordered": control_map.row(controls, family)["ordered"],
                        "reason": None,
                    }
                    families.append(group)
                node = _class(
                    {
                        "class_id": class_id,
                        "family": family,
                        "ordered": group["ordered"]
                        and edit["after"] != generation.INHERIT,
                        "representative": edit["after"],
                        "editable": True,
                        "direction": "ambiguous",
                        "source": "declared_edit_space",
                        "config_sha256": config_sha256,
                    }
                )
                classes.append(node)
                by_id[class_id] = node
                group["classes"].append(class_id)
            elif edit.get("action") == "toggle_conversation_condition":
                node = _class(
                    {
                        "class_id": class_id,
                        "family": "condition",
                        "representative": "present" if edit["after"] else "absent",
                        "ordered": condition_control["ordered"],
                        "direction": _direction(
                            condition_control,
                            _lane(inventory, edit["decision"]).get("models") or [],
                            strong,
                            fast,
                        ),
                        "editable": True,
                        "source": "declared_edit_space",
                        "config_sha256": config_sha256,
                    }
                )
                classes.append(node)
                by_id[class_id] = node
                condition_family["classes"].append(class_id)
            elif edit.get("action") == "remove_rule_branch":
                node = _class(
                    {
                        "class_id": class_id,
                        "family": "branch",
                        "representative": None,
                        "ordered": branch_control["ordered"],
                        "direction": _direction(branch_control, [], strong, fast),
                        "editable": True,
                        "source": "declared_edit_space",
                        "config_sha256": config_sha256,
                    }
                )
                classes.append(node)
                by_id[class_id] = node
                branch_family["classes"].append(class_id)
                branch_family["editable"] = True
    for class_id, (_, proposal) in proposals.items():
        if class_id in by_id:
            by_id[class_id]["proposal"] = proposal
            if (
                by_id[class_id]["source"] == "declared_edit_space"
                and class_id not in explicit
            ):
                by_id[class_id]["source"] = "discovered_edit_space"
    return proposals


def _inventory_classes(inventory, strong, fast, controls):
    """Declared classes and the report-only targets of this parent."""
    classes, excluded, families = [], [], {}

    def add(family, items):
        bucket = families.setdefault(
            family,
            {
                "family": family,
                "ordered": controls[family]["ordered"],
                "editable": False,
                "classes": [],
                "reason": None,
            },
        )
        bucket["classes"].extend(item["class_id"] for item in items)
        bucket["editable"] = bucket["editable"] or any(
            item["editable"] for item in items
        )
        classes.extend(items)

    def make(family, **fields):
        return _class(
            {
                "family": family,
                "ordered": controls[family]["ordered"],
                **fields,
            }
        )

    trigger = []
    families["trigger"] = {
        "family": "trigger",
        "ordered": controls["trigger"]["ordered"],
        "editable": False,
        "classes": [],
        "reason": None,
    }
    late = inventory["families"]["trigger"]["late_tool_results"]
    if late.get("parent_compatible"):
        trigger.append(
            make(
                "trigger",
                class_id="handoff:late_tool_results",
                representative="declared",
                direction="toward_fast",
                editable=True,
                source="decision.plugins.request_params",
            )
        )
    window = inventory["families"]["trigger"]["tool_result_window_upper"]
    for item in window.get("targets") or []:
        lower, upper = item["current_lower"], item["current_upper"]
        trigger.append(
            make(
                "trigger",
                class_id=parameter_space.window_class(
                    item, lower, upper, window["targets"]
                ),
                representative=upper,
                direction="ambiguous",
                editable=item["editable"],
                source=item.get("decision", "decision.rules"),
                parent=True,
            )
        )
    add("trigger", trigger)
    families["trigger"]["reason"] = window.get("reason")
    families["trigger"]["editable"] = any(item["editable"] for item in trigger)

    binding = []
    for item in inventory["families"]["binding"]["first_tool_model"]["targets"]:
        for model in item.get("allowed_models") or []:
            if model == item.get("current_model"):
                continue
            binding.append(
                make(
                    "binding",
                    class_id=f"first_tool:{item['decision']}:{model}",
                    representative=model,
                    direction=_direction(controls["binding"], [model], strong, fast),
                    editable=item["editable"],
                    source=item["decision"],
                )
            )
    add("binding", binding)

    priority = []
    for item in inventory["decision_priorities"]:
        models = _lane(inventory, item["decision"]).get("models") or []
        for value in item.get("classes") or []:
            priority.append(
                make(
                    "priority",
                    class_id=f"priority:{item['decision']}:"
                    f"{_number(value['priority'])}",
                    representative=value["priority"],
                    direction=_direction(controls["priority"], models, strong, fast),
                    editable=item["editable"],
                    source=item["decision"],
                )
            )
    add("priority", priority)

    choice = []
    for item in inventory["choice_labels"]:
        models = _lane(inventory, item["decision"]).get("models") or []
        for label in item.get("classes") or []:
            choice.append(
                make(
                    "choice",
                    class_id=f"choice:{item['decision']}:{item['signal']}:{label}",
                    representative=label,
                    direction=_direction(controls["choice"], models, strong, fast),
                    editable=item["editable"],
                    source=item["decision"],
                )
            )
    add("choice", choice)

    consumers = {
        ref["name"]
        for lane in inventory.get("decisions") or []
        for ref in lane.get("dependencies") or []
        if ref["type"] == "projection"
    }
    projection = []
    for item in inventory["projection_boundaries"]:
        for value in item.get("classes") or []:
            node = make(
                "projection",
                class_id=projection_action.class_id(
                    item, value, inventory["projection_boundaries"]
                ),
                representative=value,
                direction=_direction(controls["projection"], [], strong, fast),
                editable=item["editable"],
                source=item["mapping"],
            )
            node["consumed"] = bool(
                consumers & {item["upper_band"], item["lower_band"]}
            )
            projection.append(node)
    add("projection", projection)

    semantic = []
    for item in inventory.get("semantic_thresholds") or []:
        source = item.get("decision", item.get("primary", "signals.systemone"))
        if item.get("shape") == "direct_predicate" and item.get("editable"):
            for cutoff in item.get("classes") or []:
                semantic.append(
                    make(
                        "semantic",
                        class_id=f"semantic:{item['signal']}:direct_predicate:"
                        f"{_number(cutoff)}",
                        representative=cutoff,
                        direction=_semantic_direction(item, cutoff, strong, fast),
                        editable=True,
                        source=source,
                    )
                )
            continue
        entry = make(
            "semantic",
            class_id=f"semantic:{item['signal']}:{item['shape']}",
            # An ordered-fallback target needs prefix evidence to propose its
            # new cutoff. Its current value is not an executable neighbor.
            representative=(
                None if item["shape"] == "ordered_fallback" else item["before"]
            ),
            direction=_semantic_direction(item, item["before"], strong, fast),
            editable=bool(item.get("editable")),
            source=source,
        )
        if entry["editable"]:
            semantic.append(entry)
        else:
            entry["reason"] = item.get("reason")
            excluded.append(entry)
    add("semantic", semantic)
    add("condition", [])
    add("branch", [])
    if "joint" in controls:
        add("joint", [])

    family_list = []
    for name in FAMILIES:
        if name not in families:
            continue
        family = families[name]
        if not family["classes"]:
            if name == "semantic" and any(
                item["family"] == "semantic" for item in excluded
            ):
                family["reason"] = "direct predicates are report-only on this parent"
            else:
                family["reason"] = family.get("reason") or (
                    "no declared classes on this parent"
                )
        family_list.append(family)
    return classes, excluded, family_list


def _study_predicate(action):
    predicate = action.get("predicate") if isinstance(action, dict) else None
    if isinstance(predicate, dict):
        return predicate
    if isinstance(action, dict) and action.get("action") == "remove_rule_branch":
        return {
            "feature": "rule_branch",
            "decision": action["decision"],
            "type": action["type"],
            "name": action["name"],
            "label": action.get("label"),
        }
    if isinstance(action, dict) and {"lower", "after_upper"} <= set(action):
        return {
            "feature": "tool_results",
            **action,
            "upper": action["after_upper"],
        }
    return {}


def _locate(predicate, windows=()):
    feature = predicate.get("feature")
    if feature == "tool_results":
        lower, upper = predicate.get("lower"), predicate.get("upper")
        return (
            "trigger",
            parameter_space.window_class(predicate, lower, upper, windows),
        )
    if feature == "conversation_condition":
        return (
            "condition",
            f"condition:{predicate.get('decision')}:{predicate.get('signal')}:negated",
        )
    if feature == "rule_branch":
        return "branch", _branch_class(predicate)
    if feature == "semantic_depth":
        shape = "ordered_fallback" if "bindings" in predicate else "direct_predicate"
        class_id = f"semantic:{predicate.get('signal')}:{shape}"
        if is_number(predicate.get("after")):
            class_id += f":{_number(predicate['after'])}"
        return "semantic", class_id
    return None, None


def _study_location(path, card, action, doc, inventory):
    """Prefer the actual native edit or pinned declaration to the probe's scope."""
    windows = parameter_space.window_sites(inventory)
    boundaries = inventory["projection_boundaries"]
    family = parameter_space.ACTION_FAMILY.get(action.get("action"))
    if family:
        try:
            return family, parameter_space.edit_class(
                family, action, boundaries, windows
            )
        except KeyError:
            # Old signatures can name the action without its target or value.
            pass
    pinned = _space_target(path, card, action, doc, boundaries, windows)
    if pinned[0] is not None:
        return pinned
    return _locate(_study_predicate(action), windows)


def _reward(summary, parent):
    if summary.get("within_noise"):
        return None
    if "objective_reward" in summary:
        return summary["objective_reward"]
    status = summary["decision"]
    if status == "revise":
        return 0.0
    if status == "drop":
        return -1.0
    if status != "advance":
        return None
    acceptance = summary.get("baseline_acceptance")
    if acceptance == "not_met":
        return 0.0
    if acceptance == "insufficient_evidence":
        return None
    gains, saved = 0, 0.0
    for stats in (summary.get("by_task") or {}).values():
        attempts = stats.get("attempts") or []
        gains += sum(
            1
            for row in attempts
            if row.get("role") == "candidate" and row.get("strict") is True
        ) - sum(
            1
            for row in attempts
            if row.get("role") == "baseline" and row.get("strict") is True
        )
        paired = stats.get("paired") or {}
        saved += paired.get("joint_seconds_saved") or 0.0
    if gains > 0:
        return 1.0
    total = sum(
        float(parent["cases"][task]["seconds"])
        for task in (summary["guard_task"], summary["target_task"])
        if task in parent["cases"]
    )
    if saved > 0 and total > 0:
        return round(min(1.0, saved / (REWARD_THETA * total)), 6)
    return 0.0


def _explanation(summary):
    return decision_summary.explanation_class(summary)


def _seconds_saved(summary):
    return round(
        sum(
            (stats.get("paired") or {}).get("joint_seconds_saved") or 0.0
            for stats in (summary.get("by_task") or {}).values()
        ),
        6,
    )


def _rules_out(card):
    value = card.get("rules_out")
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, str) and item.strip() for item in value)
    ):
        return [item.strip() for item in value]
    return None


def _reopen_if(card, summary):
    value = card.get("reopen_if")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return summary.get("reopen_when")


def _study(summary, card):
    status = summary["decision"]
    counted = status in ("advance", "revise", "drop") and not summary.get(
        "within_noise"
    )
    cost = summary.get("cost") or {}
    guard = (summary.get("by_task") or {}).get(summary.get("guard_task") or "", {})
    attempts = guard.get("attempts") or []
    paired = guard.get("paired") or {}
    if "paired_regressions" in paired:
        guard_regressed = paired["paired_regressions"] > 0
    else:
        valid = {
            (a.get("repeat", 1), a["role"]): a.get("strict")
            for a in attempts
            if a.get("valid", True)
        }
        guard_regressed = any(
            passed and role == "baseline" and valid.get((rep, "candidate")) is False
            for (rep, role), passed in valid.items()
        )
    mechanism = card.get("mechanism")
    return {
        "study": summary["study"],
        "parent": summary["parent"],
        **(
            {
                "search_study": summary["search_study"],
                "baseline_feedback": summary["baseline_feedback"],
                **(
                    {"baseline_acceptance": summary["baseline_acceptance"]}
                    if "baseline_acceptance" in summary
                    else {}
                ),
            }
            if "baseline_feedback" in summary
            else {}
        ),
        "execution_mode": (summary.get("allocator_receipt") or {}).get(
            "effective_mode", summary.get("mode")
        ),
        "card_sha256": summary["card_sha256"],
        "decision": status,
        "complete": bool(summary["complete"]),
        "counted": counted,
        "order": None,
        "reward": None,
        "guard_task": summary["guard_task"],
        "target_task": summary["target_task"],
        "guard_regressed": guard_regressed and "objective_reward" not in summary,
        **(
            {"measurement_cases": list(summary["task_controls_sha256"])}
            if len(summary.get("task_controls_sha256", {})) > 2  # noqa: PLR2004
            else {}
        ),
        "mechanism": mechanism if mechanism in MECHANISMS else None,
        "candidate_sha256": summary["candidate_sha256"],
        "reflection": {
            "predicted_change": summary["prediction"],
            "hypotheses": summary["hypotheses"],
            "observed_change": {
                "spent_episodes": cost.get("spent_episodes"),
                "invalid_attempts": cost.get("invalid_attempts"),
                "seconds_saved": _seconds_saved(summary),
            },
            "outcome": {"decision": status, "reason": summary.get("reason")},
            "explanation_class": _explanation(summary),
            "rules_out": _rules_out(card),
            "reopen_if": _reopen_if(card, summary),
        },
    }


def _stats(studies):
    counted = [study for study in studies if study["counted"]]
    rewards = [study["reward"] for study in counted if study["reward"] is not None]
    return {
        "n": len(counted),
        "reward_sum": round(sum(rewards), 6),
        "reward_mean": round(sum(rewards) / len(rewards), 6) if rewards else None,
        "reward_max": max(rewards) if rewards else None,
    }


def _aggregate(node):
    counted = [study for study in node["trials"] if study["counted"]]
    rewards = [study["reward"] for study in counted if study["reward"] is not None]
    node["n"] = len(counted)
    node["reward_sum"] = round(sum(rewards), 6)
    node["reward_mean"] = round(sum(rewards) / len(rewards), 6) if rewards else None
    node["reward_max"] = max(rewards) if rewards else None
    mechanisms = {}
    for study in node["trials"]:
        name = (study.get("reflection") or {}).get("explanation_class")
        if name:
            mechanisms[name] = mechanisms.get(name, 0) + 1
    node["mechanisms"] = dict(sorted(mechanisms.items()))


def _correctness_headroom(parent, studies):
    """Whether a quality gain is still possible on this parent's cases.

    When every measured case passes, another route cannot improve the strict
    pass count on these cases. Its latency still needs to be measured.
    """
    flags = [case.get("correct") for case in (parent.get("cases") or {}).values()]
    known = bool(flags) and all(isinstance(flag, bool) for flag in flags)
    passes = sum(1 for flag in flags if flag is True)
    regressions = sum(
        1 for study in studies if study.get("counted") and study.get("guard_regressed")
    )
    return {
        "parent_cases": len(flags),
        "parent_strict_passes": passes,
        "guard_regressions": regressions,
        "no_correctness_headroom": known and passes == len(flags) and regressions == 0,
    }


def _exposure_sufficiency(
    *, parent_requests, parent_rows, scope_requests, rows, mismatches, evaluated
):
    """Whether one packet can prove a class inert on this parent.

    The parent measurement must contribute its own request scope, the packet
    must cover that scope, the recorded routing must agree with the parent, and
    enough requests must survive to make a zero count meaningful.
    """
    if parent_requests <= 0:
        return False, "parent measurement contributes no request scope"
    if parent_rows / parent_requests < exposure.MIN_SCOPE_COVERAGE:
        return False, (
            f"signal evidence covers {parent_rows} of {parent_requests} parent requests"
        )
    if mismatches > 0:
        return (
            False,
            f"{mismatches} of {rows} scoped requests disagree with the parent routing",
        )
    coverage = rows / scope_requests if scope_requests else 0.0
    if coverage < exposure.MIN_SCOPE_COVERAGE:
        return (
            False,
            (
                f"signal evidence covers {rows} of {scope_requests} scoped requests "
                f"({coverage:.0%})"
            ),
        )
    if evaluated < exposure.MIN_EVALUATED_REQUESTS:
        return False, f"only {evaluated} scoped requests were evaluated"
    return True, None


def require_sufficient_evidence(tree):
    """Raise when a tree's packet cannot support an allocation decision."""
    summary = (tree.get("evidence") or {}).get("exposure") or {}
    if summary.get("sufficient") is False:
        raise ValueError(
            "signal evidence is insufficient: "
            + (summary.get("insufficient_reason") or "coverage is unknown")
        )


def _prune_zero_behavior(classes, excluded, by_id, *, evaluated, mismatches, rows=None):
    """Drop untried classes this evidence packet never re-routes.

    A packet that replayed no request, only part of the packet, or one that
    disagrees with the parent routing cannot prove a class is inert. A class
    with an undecided route is also left in place.
    """
    total = evaluated if rows is None else rows
    if evaluated <= 0 or evaluated < total or mismatches > 0:
        return
    for node in list(classes):
        if (
            node["changed_requests"] != 0
            or node.get("partial")
            or node.get("unknown_routes")
            or node.get("unknown_conditions")
        ):
            continue
        if node["n"] == 0:
            node["pruned"] = True
            node["reason"] = "zero behavior on this evidence packet"
            excluded.append(node)
            classes.remove(node)
            by_id.pop(node["class_id"], None)
        else:
            node["zero_behavior_on_current_packet"] = True


def _ancestor_entry(node, fast):
    return {
        "node_id": f"root:{node['config_sha256']}",
        "record_id": node["record_id"],
        "config_sha256": node["config_sha256"],
        "public_model": node["public_model"],
        "strong": node["strong_model"],
        "fast": fast,
        "based_on": node.get("based_on"),
        "verification": "ok",
        "warnings": [],
        "studies": [],
        "stats": _stats([]),
    }


def _ancestry(ledger, parent, fast):
    """Follow the recorded based_on chain; the oldest root comes first."""
    loop = _loop()
    chain, seen = [], {parent["record_id"]}
    node = parent
    while isinstance(node.get("based_on"), str) and node["based_on"]:
        ident = node["based_on"]
        if ident in seen:
            break
        try:
            row = ledger.measure(ident)
        except ValueError:
            break
        check(
            row["split"] == "dev",
            "search-tree ancestry requires development parents",
        )
        loop.verify_evidence(row)
        entry = _ancestor_entry(row, fast)
        entry["warnings"] = [str(error) for error in loop.history_warnings(row)]
        if entry["warnings"]:
            entry["verification"] = "warning"
        chain.append(entry)
        seen.add(ident)
        node = row
    return list(reversed(chain))


def _branch_class(payload):
    key = f"{payload['type']}:{payload['name']}"
    if payload.get("label") is not None:
        key += f":{payload['label']}"
    return f"branch:{payload['decision']}:{key}"


def _exposure_class(entry, boundaries=(), windows=()):
    name = entry["family"]
    if name == generation.ACTION:
        return parameter_space.edit_class(
            name, {**entry, "action": name, "after": entry["class"]}
        )
    if name == "decision_priority":
        return f"priority:{entry['decision']}:{_number(entry['class'])}"
    if name == "choice_label":
        return f"choice:{entry['decision']}:{entry['signal']}:{entry['class']}"
    if name == "projection_boundary":
        return projection_action.class_id(entry, entry["class"], boundaries)
    if name == "semantic_cutoff":
        return f"semantic:{entry['signal']}:direct_predicate:{_number(entry['class'])}"
    if name == "tool_result_window_upper":
        return parameter_space.window_class(
            entry, entry["lower"], entry["class"], windows
        )
    if name == "conversation_condition":
        return f"condition:{entry['decision']}:{entry['signal']}:negated"
    if name == "rule_branch":
        return _branch_class(entry)
    return f"first_tool:{entry['decision']}:{entry['class']}"


def _attach_legacy(
    legacy,
    studies,
    parent_id,
    ancestry_by_id,
    by_id,
    classes,
    families,
    inventory,
    controls,
    strong,
    fast,
    unmatched,
):
    """Attach read-only legacy studies to the tree's classes."""
    for study in legacy:
        family, class_id = study["family"], study["class_id"]
        if study["parent"] in ancestry_by_id:
            ancestry_by_id[study["parent"]]["studies"].append(study)
            continue
        if study["parent"] != parent_id:
            study["unmatched_reason"] = (
                "comparison baseline is outside the evidence bundle"
            )
            unmatched.append(study)
            continue
        node = by_id.get(class_id)
        if node is None:
            control = next(row for row in controls["families"] if row["name"] == family)
            node = _class(
                {
                    "class_id": class_id,
                    "family": family,
                    "representative": _representative(family, class_id, {}),
                    "ordered": control["ordered"],
                    "direction": _class_direction(
                        family, class_id, inventory, control, strong, fast
                    ),
                    "editable": True,
                    "source": "legacy-comparison",
                }
            )
            classes.append(node)
            by_id[class_id] = node
            next(item for item in families if item["family"] == family)[
                "classes"
            ].append(class_id)
        node["trials"].append(study)
        studies.append(study)


def delivery_preview(config, packet, *, public, strong, fast):
    """Preview the allocator without inventing a measurement or a decision receipt."""
    from recipe_lab.search import allocator  # noqa: PLC0415

    data = Path(config).read_bytes()
    doc = yaml.safe_load(data)
    result, classes, families = delivery_search.project(
        doc,
        packet,
        public=public,
        strong=strong,
        fast=fast,
        base=digest(data),
        controls=control_map.load()[0],
        make_class=_class,
    )
    by_id = {node["class_id"]: node for node in classes}
    report = {
        "scope": "development_prefixes_only",
        "rows": result["rows"],
        "parent": result["parent_diagnostics"]["native_delivery"],
        "opportunities": result["parent_diagnostics"]["opportunities"],
        "inventory": result["parent_diagnostics"]["inventory"],
        "candidates": [
            {
                "class_id": node["class_id"],
                "proposal": node["proposal"],
                "config_sha256": node["config_sha256"],
                "changed_requests": node["changed_requests"],
                "directions": node["directions"],
                "route_digest": node["route_digest"],
                **(
                    {"stage_exclusion": node["stage_exclusion"]}
                    if node.get("stage_exclusion")
                    else {}
                ),
                **node["window_summary"],
            }
            for node in classes
        ],
    }
    enough = result["rows"] >= exposure.MIN_EVALUATED_REQUESTS
    excluded = []
    if enough:
        _merge_classes(classes, by_id, families)
        _prune_zero_behavior(
            classes, excluded, by_id, evaluated=result["rows"], mismatches=0
        )
    for family in families:
        family["classes"] = [by_id[key] for key in family["classes"] if key in by_id]
    tree = {
        "root": {"record_id": "offline-preview", "families": families},
        "evidence": {
            "exposure": {**result, "sufficient": enough},
            "signal_evidence_sha256": result["packet_sha256"],
        },
    }
    selection = allocator.select(tree, {}, {"mode": "EXPLORE"})
    return {
        **report,
        "sufficient": enough,
        "unchanged": [node["class_id"] for node in excluded],
        "behaviors": (
            {node["class_id"]: node["aliases"] for node in classes} if enough else {}
        ),
        "exploration_preview": selection["selected"],
    }


@workset.operation("tree")
def build(
    ledger,
    parent_id,
    *,
    fast,
    cards=(),
    signal_evidence=None,
    headroom=None,
    edit_spaces=(),
    legacy=False,
    include_trial_prefixes=True,
    prior_configs=(),
    acceptance_baselines=None,
    balance_quality=False,
):
    """Project the evidence bundle into one deterministic search tree."""
    loop = _loop()
    parent = ledger.measure(parent_id)
    check(parent["split"] == "dev", "search trees require a development parent")
    loop.verify_evidence(parent)
    parent_warnings = [str(error) for error in loop.history_warnings(parent)]
    paths = [Path(path) for path in cards]
    summaries = [decision_summary.summarize(ledger, path) for path in paths]
    loop.check_visible([parent], loop.released_from_summaries(summaries))
    scoped_measurements = [parent]
    prefix_cards = paths if include_trial_prefixes else ()
    for card_path in prefix_cards:
        card = json.loads(card_path.read_text(encoding="utf-8"))
        study = card.get("study") if isinstance(card, dict) else None
        if not isinstance(study, str) or not study:
            continue
        state_path = ledger.path.parent / "schedules" / study / "state.json"
        if not state_path.is_file():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for attempt in state.get("attempts") or []:
            if attempt.get("role") != "baseline":
                continue
            measurement = (attempt.get("evidence") or {}).get("measurement")
            if isinstance(measurement, str) and measurement:
                baseline = ledger.measure(measurement)
                if (
                    baseline.get("split") == "dev"
                    and baseline.get("config_sha256") == parent["config_sha256"]
                ):
                    scoped_measurements.append(baseline)
    controls, control_sha = control_map.load()
    doc = loop.baseline_config(parent)
    public, strong = parent["public_model"], parent["strong_model"]
    files, declared = space_inputs.resolve(edit_spaces)
    edit_spaces = [raw for _, raw in files]
    scores = None
    native_delivery = delivery_search.present(signal_evidence)
    allowed_edits = None
    if native_delivery:
        check(
            not legacy, "native delivery replay cannot be mixed with legacy comparisons"
        )
        if edit_spaces or declared["pinned"]:
            allowed_edits = [space_mapping(raw) for raw in edit_spaces]
            edit_spaces = []
    if signal_evidence is not None:
        parent_scope = exposure.request_scope(parent)
        scope = exposure.request_scope_many(scoped_measurements[1:])
        scope.update(parent_scope)
        scores = semantic_space.read_scores(signal_evidence, scope=scope)
    joint_spaces = [
        space_mapping(raw)
        for raw in edit_spaces
        if space_mapping(raw).get("action") == "joint_edit"
    ]
    edit_spaces = [
        raw for raw in edit_spaces if space_mapping(raw).get("action") != "joint_edit"
    ]
    space = build_space(
        doc, public_model=public, strong=strong, fast=fast, semantic_scores=scores
    )
    interventions = (
        Interventions(parent, parent_scope, doc)
        if signal_evidence is not None and parent_scope and scope == parent_scope
        else None
    )
    quality_goal = {} if balance_quality else None
    if native_delivery:
        result, classes, families = delivery_search.project(
            doc,
            signal_evidence,
            public=public,
            strong=strong,
            fast=fast,
            base=parent["config_sha256"],
            controls=controls,
            make_class=_class,
            scope=scope,
            parent_scope=parent_scope,
            allowed_spaces=allowed_edits,
            interventions=interventions,
        )
        excluded = []
    elif signal_evidence is not None:
        result = exposure.annotate(
            doc,
            space,
            signal_evidence,
            public=public,
            strong=strong,
            fast=fast,
            base_sha=parent["config_sha256"],
            edit_spaces=edit_spaces,
            scope=scope,
            parent_scope=parent_scope,
            frozen=declared["pinned"],
            interventions=interventions,
        )
    else:
        exposure.include_declared(
            doc,
            space["inventory"],
            edit_spaces,
            base_sha=parent["config_sha256"],
            public=public,
            strong=strong,
            fast=fast,
        )
    inventory = space["inventory"]
    if not native_delivery:
        classes, excluded, families = _inventory_classes(
            inventory, strong, fast, {row["name"]: row for row in controls["families"]}
        )
    by_id = {item["class_id"]: item for item in classes}
    excluded_ids = {item["class_id"] for item in excluded}
    ancestry = _ancestry(ledger, parent, fast)
    ancestry_by_id = {entry["record_id"]: entry for entry in ancestry}
    studies, unmatched = [], []
    seen_cards = set()
    ledger_order = {}
    scheduled_baselines = {}

    for index, (path, summary) in enumerate(zip(paths, summaries, strict=True)):
        check(summary["complete"], f"incomplete schedule card: {path}")
        card = json.loads(path.read_bytes())
        study = _study(summary, card)
        check(study["study"] not in seen_cards, "duplicate development schedule")
        seen_cards.add(study["study"])
        by_role = {"baseline": set(), "candidate": set()}
        for task in (summary.get("by_task") or {}).values():
            for attempt in task.get("attempts") or []:
                if attempt.get("measurement"):
                    by_role[attempt["role"]].add(attempt["measurement"])
        measurements = by_role["baseline"] | by_role["candidate"]
        for candidate in by_role["candidate"]:
            scheduled_baselines.setdefault(candidate, set()).update(
                by_role["baseline"] | {study["parent"]}
            )
        cursor = summary.get("completed_after_record")
        if (measurements or cursor) and not ledger_order:
            ledger_order = {row["record_id"]: i for i, row in enumerate(ledger.rows())}
        if measurements:
            check(
                measurements <= set(ledger_order),
                "scheduled measurements are absent from the ledger",
            )
        if cursor is not None:
            check(
                cursor in ledger_order,
                "schedule completion record is absent from the ledger",
            )
            study["order"] = ledger_order[cursor]
            study["completed_at_ns"] = summary["completed_at_ns"]
            study["order_source"] = "schedule_completion"
        elif measurements:
            study["order"] = max(ledger_order[ref] for ref in measurements)
            study["order_source"] = "ledger_measurement"
        else:
            study["order"] = index
            study["order_source"] = "inferred_card_order"
        action = summary.get("action") or {}
        family, class_id = _study_location(path, card, action, doc, inventory)
        study["family"] = family
        study["class_id"] = class_id
        receipt = card.get("allocator_receipt") or {}
        issued = (
            receipt.get("selected")
            or (receipt.get("measurement") or {}).get("target")
            or {}
        )
        issued_sha = issued.get("config_sha256") or issued.get("candidate_sha256")
        if (
            issued.get("class_id") == class_id
            and issued_sha == summary["candidate_sha256"]
            and issued.get("proposal")
        ):
            study["proposal"] = issued["proposal"]
        if summary["parent"] in ancestry_by_id:
            study["reward"] = _reward(summary, ledger.measure(summary["parent"]))
            ancestry_by_id[summary["parent"]]["studies"].append(study)
            continue
        if summary["parent"] != parent_id:
            study["reward"] = None
            study["unmatched_reason"] = "study parent is outside the evidence bundle"
            unmatched.append(study)
            continue
        if family is None:
            study["unmatched_reason"] = "unrecognized edit action"
            unmatched.append(study)
            continue
        if class_id in excluded_ids:
            study["unmatched_reason"] = "edit targets a report-only class"
            unmatched.append(study)
            continue
        study["reward"] = _reward(summary, parent)
        node = by_id.get(class_id)
        if node is None and (native_delivery or family == generation.ACTION):
            study["unmatched_reason"] = "outside replayed delivery space"
            unmatched.append(study)
            continue
        if node is None:
            representative = _representative(
                family, class_id, summary.get("action") or {}
            )
            control = next(row for row in controls["families"] if row["name"] == family)
            node = _class(
                {
                    "class_id": class_id,
                    "family": family,
                    "representative": representative,
                    "ordered": control["ordered"],
                    "direction": _class_direction(
                        family, class_id, inventory, control, strong, fast
                    ),
                    "editable": True,
                    "source": f"study:{summary['study']}",
                }
            )
            classes.append(node)
            by_id[class_id] = node
            next(
                family_node
                for family_node in families
                if family_node["family"] == family
            )["classes"].append(class_id)
        node["trials"].append(study)
        studies.append(study)

    proposals = (
        {}
        if native_delivery
        else _edit_space_classes(
            doc,
            edit_spaces,
            parent,
            strong,
            fast,
            controls,
            inventory,
            by_id,
            classes,
            families,
            automatic=(
                ()
                if declared["pinned"]
                else exposure.automatic_spaces(
                    inventory, parent["config_sha256"], public
                )
            ),
        )
    )
    joint_report = {
        "status": "insufficient_evidence",
        "reason": "no development prefix packet",
    }
    if native_delivery:
        joint_report = {
            "status": "native_delivery",
            "evaluated": sum(n["family"] == "joint" for n in classes),
        }
    if signal_evidence is not None and parent_scope and (proposals or joint_spaces):
        _, packet_rows = exposure.load(
            signal_evidence, expected_config=parent["config_sha256"]
        )
        # A generation change is eligible by itself, never as a route interaction.
        route_proposals = {
            k: v
            for k, v in proposals.items()
            if v[1]["space"]["action"] != generation.ACTION
        }
        joints, joint_report = interactions.discover(
            doc,
            route_proposals,
            packet_rows,
            parent_scope,
            public=public,
            strong=strong,
            fast=fast,
            base_sha=parent["config_sha256"],
            declared=joint_spaces,
            pinned=declared["pinned"],
            interventions=interventions,
        )
        for fingerprint, joint in joints.items():
            class_id = f"joint:{fingerprint}"
            node = by_id.get(class_id)
            if node is None:
                node = _class(
                    {
                        "class_id": class_id,
                        "family": "joint",
                        "representative": None,
                        "editable": True,
                        "ordered": False,
                        "direction": "ambiguous",
                        "source": "four_way_replay",
                        "config_sha256": fingerprint,
                    }
                )
                by_id[class_id] = node
                classes.append(node)
            family = next(f for f in families if f["family"] == "joint")
            family["editable"], family["reason"] = True, None
            node.update(
                {
                    k: v
                    for k, v in joint.items()
                    if k
                    not in {
                        "changed_rows",
                        "witnesses",
                        "witness_count",
                        "paths",
                        "consumers",
                    }
                }
            )
            node["interaction"] = {
                k: joint[k]
                for k in ("paths", "consumers", "witness_count", "witnesses")
            }
            node["magnitude"] = node["exposure_seconds"]
            directions = [k for k, v in node["directions"].items() if v]
            node["direction"] = (
                directions[0]
                if len(directions) == 1 and directions[0] != "other"
                else "ambiguous"
            )
            proposals[class_id] = (fingerprint, joint["proposal"])
    if declared["pinned"] and not native_delivery:
        for node in list(classes):
            if node["class_id"] not in proposals and not node["parent"]:
                node.update(editable=False, reason="outside frozen edit space")
                classes.remove(node)
                excluded.append(node)
                by_id.pop(node["class_id"], None)
    legacy_report = None
    if legacy:
        legacy_studies, legacy_report = legacy_comparisons.normalize(
            ledger, parent_id, scheduled_baselines=scheduled_baselines
        )
        _attach_legacy(
            legacy_studies,
            studies,
            parent_id,
            ancestry_by_id,
            by_id,
            classes,
            families,
            inventory,
            controls,
            strong,
            fast,
            unmatched,
        )
    for node in classes + excluded:
        key = parameter_space.parameter_key(node["class_id"], inventory)
        node["parameter_key"] = key
        if key is None:
            node["parameter_reason"] = (
                "parameter cannot be identified uniquely on this parent"
            )
        for trial in node["trials"]:
            trial["parameter_key"] = key
            trial["parameter_value"] = node["representative"]
        node["untried"] = not node["trials"]

    if signal_evidence is not None:
        for entry in result["entries"]:
            node = by_id.get(
                _exposure_class(
                    entry,
                    inventory["projection_boundaries"],
                    parameter_space.window_sites(inventory),
                )
            )
            if node is None:
                continue
            for key in (
                "changed_requests",
                "exposure_seconds",
                "signature",
                "directions",
                "partial",
                "unreplayable",
                "route_digest",
                "delivery",
                "by_task",
                "reason",
                "unknown_routes",
                "unknown_conditions",
                "undecidable_requests",
                "unscored_requests",
            ):
                if key in entry:
                    node[key] = entry[key]
            node["magnitude"] = (node.get("delivery") or {}).get(
                "exposure_seconds", node["exposure_seconds"]
            )
        packet_sha = result["packet_sha256"]
        exposure_summary = {
            key: result[key]
            for key in (
                "rows",
                "evaluated_requests",
                "stateful_unknown_requests",
                "parent_mismatches",
                "parent_rows",
                "parent_choice_profile",
                "unknown_conditions",
                "scope",
            )
            if key in result
        }
        projection_spaces = [
            target["edit_space"]
            for target in inventory["projection_boundaries"]
            if "edit_space" in target
        ]
        if projection_spaces:
            exposure_summary["projection_edit_spaces"] = projection_spaces
        exposure_summary["parent_scope_requests"] = len(parent_scope)
        sufficient, reason = _exposure_sufficiency(
            parent_requests=len(parent_scope),
            parent_rows=result.get("parent_rows", 0),
            scope_requests=len(scope or {}),
            rows=result.get("rows") or 0,
            mismatches=result.get("parent_mismatches") or 0,
            evaluated=result.get("evaluated_requests") or 0,
        )
        if result.get("stateful_unknown_requests"):
            sufficient = False
            reason = (inventory.get("validation") or {}).get(
                "reason"
            ) or "native_replay_required"
        exposure_summary["sufficient"] = sufficient
        exposure_summary["insufficient_reason"] = reason
    else:
        packet_sha, exposure_summary = None, None

    ranks = {}
    defaults = (doc.get("global") or {}).get("router") or {}
    strategy = inventory.get("strategy") or defaults.get("strategy") or "priority"
    if strategy == "priority" and all(
        type(item.get("priority")) is int for item in inventory["decisions"]
    ):
        ranks = {item["name"]: item["priority"] for item in inventory["decisions"]}
    _merge_classes(
        classes,
        by_id,
        families,
        ranks=ranks,
        replay=bool((exposure_summary or {}).get("sufficient")),
    )

    for node in classes:
        _aggregate(node)
        if prior_configs:
            matches = sorted(
                {
                    c["config_sha256"]
                    for c in parameter_space.coordinates(node)
                    if c.get("config_sha256") in prior_configs
                }
            )
            if matches:
                # A historical observation supplies coverage but no new visit,
                # reward, direction bias, parameter cap or losing streak.
                node["prior_behavior"] = matches
    if (exposure_summary or {}).get("sufficient"):
        _prune_zero_behavior(
            classes,
            excluded,
            by_id,
            evaluated=exposure_summary["evaluated_requests"],
            mismatches=exposure_summary["parent_mismatches"],
            rows=exposure_summary.get("rows") or 0,
        )
        if (
            scope == parent_scope
            and exposure_summary["evaluated_requests"] == len(parent_scope)
            and not exposure_summary.get("unknown_conditions")
        ):
            coverage.annotate_margins(
                classes,
                parent,
                signal_evidence,
                packet_sha,
                parent_scope,
                profiles=interventions.profiles if interventions else None,
            )
            if interventions and acceptance_baselines:
                interventions.annotate_quality(
                    classes,
                    baselines.quality_gaps(
                        ledger, acceptance_baselines, parent, goal=quality_goal
                    ),
                )
                if quality_goal:
                    quality_goal["requests"] = len(parent_scope)

    for family in families:
        nodes = sorted(
            (by_id[class_id] for class_id in family["classes"] if class_id in by_id),
            key=lambda item: item["class_id"],
        )
        family["n"] = sum(node["n"] for node in nodes)
        family["reward_sum"] = round(sum(node["reward_sum"] for node in nodes), 6)
        family["reward_mean"] = (
            round(family["reward_sum"] / family["n"], 6) if family["n"] else None
        )
        family["classes"] = nodes
        parameters = {}
        for node in nodes:
            for coord in parameter_space.coordinates(node):
                if key := coord["parameter_key"]:
                    parameters.setdefault(key, []).append(
                        {
                            "value": coord["value"],
                            "class_id": coord["class_id"],
                            "behavior_class_id": node["class_id"],
                        }
                    )
        family["parameters"] = parameters
        if not nodes:
            family["reason"] = family.get("reason") or (
                "direct predicates are report-only on this parent"
                if family["family"] == "semantic"
                and any(item["family"] == "semantic" for item in excluded)
                else "no declared classes on this parent"
            )
    for entry in ancestry:
        entry["studies"].sort(key=lambda item: item["order"])
        entry["stats"] = _stats(entry["studies"])
    control_report = control_map.verify(controls, classes)
    control_report["sha256"] = control_sha
    root = {
        "node_id": f"root:{parent['config_sha256']}",
        "record_id": parent_id,
        "config_sha256": parent["config_sha256"],
        "public_model": public,
        "strong": strong,
        "fast": fast,
        "recipe": parent["recipe"],
        "verification": "warning" if parent_warnings else "ok",
        "warnings": parent_warnings,
        "stats": _stats(studies),
        "ancestry": ancestry,
        "families": sorted(families, key=lambda item: FAMILIES.index(item["family"])),
        "excluded_classes": sorted(excluded, key=lambda item: item["class_id"]),
        "unmatched_studies": sorted(unmatched, key=lambda item: item["study"]),
    }
    return {
        "schema": SCHEMA,
        "parent": {
            "record_id": parent_id,
            "config_sha256": parent["config_sha256"],
            "public_model": public,
            "strong": strong,
            "fast": fast,
        },
        "evidence": {
            "ledger": str(ledger.path.resolve()),
            "through": parent_id,
            "cards": [_evidence_card(path) for path in paths],
            "edit_spaces": declared,
            "interactions": {**joint_report, "declared": len(joint_spaces)},
            "unsupported_branches": [
                site
                for site in inventory.get("rule_branches", [])
                if not site["editable"]
            ],
            "signal_evidence_sha256": packet_sha,
            "control_map_sha256": control_sha,
            "headroom_sha256": (
                digest(Path(headroom).read_bytes()) if headroom is not None else None
            ),
            "exposure": exposure_summary,
            "parent_diagnostics": (
                result["parent_diagnostics"]
                if signal_evidence is not None
                else {
                    "status": "insufficient_evidence",
                    "reason": "no signal-evidence packet",
                }
            ),
            "correctness_headroom": _correctness_headroom(parent, studies),
            **({"quality_goal": quality_goal} if quality_goal else {}),
            "legacy_comparisons": legacy_report,
        },
        "control_map": control_report,
        "root": root,
    }
