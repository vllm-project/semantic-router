"""Derive a read-only search tree from the ledger and completed studies.

The tree is a pure projection of the evidence bundle: the parent measurement,
the planning-space inventory of its recipe, the completed schedule cards and
optional signal evidence. It never writes to the ledger and never dispatches.
"""

from __future__ import annotations

import json
from pathlib import Path

from recipe_lab.actions import semantic_space
from recipe_lab.core.loop_evidence import check, digest, is_number
from recipe_lab.evidence import decision_summary
from recipe_lab.planning.planning_space import build_space
from recipe_lab.search import control_map, exposure

SCHEMA = "recipe-lab-search-tree-v1"
FAMILIES = control_map.FAMILIES
# Design A1: an elapsed-only advance is worth at most one unit at this fraction.
REWARD_THETA = 0.10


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
    parts = class_id.split(":")
    if len(parts) != 3 or parts[0] != "window":  # noqa: PLR2004
        return None
    _, lower, upper = parts
    after = None if upper == "open" else float(upper)
    for item in (
        inventory["families"]["trigger"]["tool_result_window_upper"].get("targets")
        or []
    ):
        if _number(item["current_lower"]) == lower:
            return (item.get("current_upper"), after)
    return None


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
        return action.get("after_upper")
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


def _space_target(path, card, action):
    """Recover a native-edit class from the card's pinned edit space."""
    candidate = (action or {}).get("candidate")
    name = card.get("space")
    if not isinstance(candidate, str) or not isinstance(name, str) or not name:
        return None, None
    try:
        raw = (path.parent / name).read_bytes()
        space = json.loads(raw)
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
                f"projection:{space['mapping']}:{_number(float(value))}",
            )
        if kind == "first_tool_model":
            return "binding", f"first_tool:{space['decision']}:{value}"
        if kind == "semantic_cutoff":
            return (
                "semantic",
                f"semantic:{space['signal']}:direct_predicate:"
                f"{_number(float(value))}",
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
                class_id=f"window:{_number(lower)}:"
                + ("open" if upper is None else _number(upper)),
                representative=upper,
                direction="ambiguous",
                editable=item["editable"],
                source=item.get("decision", "decision.rules"),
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

    projection = []
    for item in inventory["projection_boundaries"]:
        for value in item.get("classes") or []:
            projection.append(
                make(
                    "projection",
                    class_id=f"projection:{item['mapping']}:{_number(value)}",
                    representative=value,
                    direction=_direction(controls["projection"], [], strong, fast),
                    editable=item["editable"],
                    source=item["mapping"],
                )
            )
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
            representative=item["before"],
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

    family_list = []
    for name in FAMILIES:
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
    if isinstance(action, dict) and {"lower", "after_upper"} <= set(action):
        return {
            "feature": "tool_results",
            "lower": action["lower"],
            "upper": action["after_upper"],
        }
    return {}


def _locate(predicate):
    feature = predicate.get("feature")
    if feature == "tool_results":
        lower, upper = predicate.get("lower"), predicate.get("upper")
        return (
            "trigger",
            f"window:{_number(lower)}:" + ("open" if upper is None else _number(upper)),
        )
    if feature == "semantic_depth":
        shape = "ordered_fallback" if "bindings" in predicate else "direct_predicate"
        class_id = f"semantic:{predicate.get('signal')}:{shape}"
        if shape == "direct_predicate" and is_number(predicate.get("after")):
            class_id += f":{_number(predicate['after'])}"
        return "semantic", class_id
    return None, None


def _reward(summary, parent):
    status = summary["decision"]
    if status == "revise":
        return 0.0
    if status == "drop":
        return -1.0
    if status != "advance":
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
    status, reason = summary["decision"], summary.get("reason") or ""
    if status == "drop":
        if "guard" in reason:
            return "guard_regression"
        if "target" in reason:
            return "target_regression"
    if status == "defer":
        for prefix, name in (
            ("no observed target predicate change", "no_observed_change"),
            ("episode budget exhausted", "budget_exhausted"),
            ("fresh guard baseline", "guard_not_reproduced"),
            ("opposite paired quality outcomes", "unstable_pairs"),
        ):
            if reason.startswith(prefix):
                return name
    return "other" if status in ("drop", "defer") else None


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
    counted = status in ("advance", "revise", "drop")
    cost = summary.get("cost") or {}
    return {
        "study": summary["study"],
        "card_sha256": summary["card_sha256"],
        "decision": status,
        "complete": bool(summary["complete"]),
        "counted": counted,
        "order": None,
        "reward": None,
        "guard_task": summary["guard_task"],
        "target_task": summary["target_task"],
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


def _exposure_class(entry):
    name = entry["family"]
    if name == "decision_priority":
        return f"priority:{entry['decision']}:{_number(entry['class'])}"
    if name == "choice_label":
        return f"choice:{entry['decision']}:{entry['signal']}:{entry['class']}"
    if name == "projection_boundary":
        return f"projection:{entry['mapping']}:{_number(entry['class'])}"
    if name == "semantic_cutoff":
        return (
            f"semantic:{entry['signal']}:direct_predicate:" f"{_number(entry['class'])}"
        )
    return f"first_tool:{entry['decision']}:{entry['class']}"


def build(ledger, parent_id, *, fast, cards=(), signal_evidence=None, headroom=None):
    """Project the evidence bundle into one deterministic search tree."""
    loop = _loop()
    parent = ledger.measure(parent_id)
    check(parent["split"] == "dev", "search trees require a development parent")
    loop.verify(parent)
    paths = [Path(path) for path in cards]
    loop.check_visible([parent], loop.released_assignments(ledger, paths))
    controls, control_sha = control_map.load()
    doc = loop.baseline_config(parent)
    public, strong = parent["public_model"], parent["strong_model"]
    scores = (
        semantic_space.read_scores(signal_evidence)
        if signal_evidence is not None
        else None
    )
    space = build_space(
        doc, public_model=public, strong=strong, fast=fast, semantic_scores=scores
    )
    inventory = space["inventory"]
    classes, excluded, families = _inventory_classes(
        inventory, strong, fast, {row["name"]: row for row in controls["families"]}
    )
    by_id = {item["class_id"]: item for item in classes}
    excluded_ids = {item["class_id"] for item in excluded}
    ancestry = _ancestry(ledger, parent, fast)
    ancestry_by_id = {entry["record_id"]: entry for entry in ancestry}
    studies, unmatched = [], []
    order = 0

    for path in paths:
        summary = decision_summary.summarize(ledger, path)
        check(summary["complete"], f"incomplete schedule card: {path}")
        card = json.loads(path.read_bytes())
        study = _study(summary, card)
        study["order"] = order
        order += 1
        family, class_id = _locate(_study_predicate(summary.get("action") or {}))
        if family is None:
            family, class_id = _space_target(path, card, summary.get("action") or {})
        study["family"] = family
        study["class_id"] = class_id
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

    if signal_evidence is not None:
        result = exposure.annotate(
            doc,
            space,
            signal_evidence,
            public=public,
            strong=strong,
            fast=fast,
            base_sha=parent["config_sha256"],
        )
        for entry in result["entries"]:
            node = by_id.get(_exposure_class(entry))
            if node is None:
                continue
            for key in (
                "changed_requests",
                "exposure_seconds",
                "signature",
                "directions",
                "partial",
                "unknown_routes",
                "unknown_conditions",
            ):
                if key in entry:
                    node[key] = entry[key]
            node["magnitude"] = node["exposure_seconds"]
        packet_sha = result["packet_sha256"]
        exposure_summary = {
            key: result[key]
            for key in (
                "rows",
                "evaluated_requests",
                "parent_mismatches",
                "unknown_conditions",
            )
        }
    else:
        packet_sha, exposure_summary = None, None

    for node in classes:
        _aggregate(node)
    _prune_zero_behavior(
        classes,
        excluded,
        by_id,
        evaluated=(exposure_summary or {}).get("evaluated_requests") or 0,
        mismatches=(exposure_summary or {}).get("parent_mismatches") or 0,
        rows=(exposure_summary or {}).get("rows") or 0,
    )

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
            "signal_evidence_sha256": packet_sha,
            "control_map_sha256": control_sha,
            "headroom_sha256": (
                digest(Path(headroom).read_bytes()) if headroom is not None else None
            ),
            "exposure": exposure_summary,
        },
        "control_map": control_report,
        "root": root,
    }
