"""Choose the next edit class with PUCT, mode gating, pruning and a cap.

The allocator only proposes a class. It never dispatches a study, changes a
verdict or writes the ledger; the operator still runs ``plan-dev`` and
``schedule`` explicitly.
"""

from __future__ import annotations

import json
import math

from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.search.parameter_space import coordinates, measured_coordinate

SCHEMA = "recipe-lab-allocator-receipt-v1"
MECHANISMS = {
    "high_priority_coverage",
    "post_compaction_count_drop",
    "trajectory_lengthened",
    "task_infeasible",
    "capacity_mismatch",
    "other",
}
DIRECTIONAL = {
    "high_priority_coverage",
    "post_compaction_count_drop",
    "trajectory_lengthened",
}
CAP_STUDIES = 2
# Discount strong-lane exposure when every measured case already passes.
# The uniform exploration term still gives each eligible class a chance.
DIRECTION_FACTOR = 0.2


def _classes(tree):
    return [
        item
        for family in tree["root"]["families"]
        for item in family.get("classes") or []
    ]


def _best(classes):
    scored = [item for item in classes if item.get("n", 0) > 0]
    if not scored:
        return None
    return sorted(
        scored,
        key=lambda item: (
            -(item.get("reward_mean") or 0.0),
            -item.get("n", 0),
            item["class_id"],
        ),
    )[0]


def _adjacent(tree, best):
    """Find immediate distinct values of the parameter(s) actually measured."""
    if best is None:
        return set()
    family = next(
        item for item in tree["root"]["families"] if item["family"] == best["family"]
    )
    if not family.get("ordered"):
        return set()
    by_parameter = {}
    for node in family["classes"]:
        for coord in coordinates(node):
            key, value = coord["parameter_key"], coord["value"]
            if key and type(value) in (int, float):
                by_parameter.setdefault(key, {}).setdefault(value, set()).add(
                    coord["class_id"]
                )
    anchors = [
        measured_coordinate(best, trial)
        for trial in best.get("trials") or []
        if trial.get("counted")
    ]
    if not anchors:
        anchors = [measured_coordinate(best, {})]
    adjacent = set()
    for coord in anchors:
        if not coord:
            continue
        values = by_parameter.get(coord["parameter_key"], {})
        value = coord["value"]
        if value not in values:
            continue
        ordered = sorted(values)
        index = ordered.index(value)
        for neighbor in (
            ordered[max(0, index - 1) : index] + ordered[index + 1 : index + 2]
        ):
            adjacent.update(values[neighbor])
    return adjacent


def _pruning(tree, classes):
    """A regressed edit downweights only comparable edits to the same field."""
    ordered = {
        family["family"] for family in tree["root"]["families"] if family.get("ordered")
    }
    failures = {}
    for node in classes:
        if node["family"] not in ordered:
            continue
        for study in node.get("trials") or []:
            if (
                study.get("mechanism") not in DIRECTIONAL
                or study.get("decision") != "drop"
                or not study.get("guard_regressed")
            ):
                continue
            coord = measured_coordinate(node, study)
            if (
                not coord
                or not coord["parameter_key"]
                or coord["direction"] not in ("toward_fast", "toward_strong")
                or coord["partial"]
                or coord["magnitude"] is None
            ):
                continue
            key = (coord["parameter_key"], coord["direction"])
            failures.setdefault(key, []).append(
                (coord["magnitude"], study["mechanism"])
            )
    pruned = {}
    for node in classes:
        if (node.get("n") or 0) > 0 and (node.get("reward_mean") or 0) > 0:
            continue
        for coord in coordinates(node):
            if coord["partial"]:
                continue
            for magnitude, mechanism in failures.get(
                (coord["parameter_key"], coord["direction"]), []
            ):
                if coord["magnitude"] is not None and coord["magnitude"] > magnitude:
                    pruned[coord["class_id"]] = {
                        "class_id": coord["class_id"],
                        "parameter_key": coord["parameter_key"],
                        "mechanism": mechanism,
                        "factor": 0.2,
                    }
                    break
    return pruned


def _cap(classes):
    """Consecutive measured failures are local; family visit counts are unchanged."""
    history = {}
    for node in classes:
        for study in node.get("trials") or []:
            coord = measured_coordinate(node, study)
            if study.get("counted") and coord and coord["parameter_key"]:
                history.setdefault((node["family"], coord["parameter_key"]), []).append(
                    study
                )
    capped = {}
    for (family, key), studies in history.items():
        recent = sorted(
            studies,
            key=lambda item: (item.get("order", 0), item.get("completed_at_ns", 0)),
        )[-CAP_STUDIES:]
        if len(recent) == CAP_STUDIES and all(
            (item.get("reward") or 0) <= 0 for item in recent
        ):
            capped.setdefault(family, {})[key] = {
                "consecutive_without_gain": CAP_STUDIES
            }
    return capped


def _partition(
    tree, classes, mode, adjacent, capped, zero_reason="zero_behavior_on_packet"
):
    """Split classes into mode-eligible candidates and explained exclusions."""
    families = {item["family"]: item for item in tree["root"]["families"]}
    evidence = tree.get("evidence") or {}
    exposure = evidence.get("exposure") or {}
    complete = (
        evidence.get("signal_evidence_sha256") is not None
        and exposure.get("evaluated_requests", 0) > 0
        and exposure.get("evaluated_requests", 0) >= exposure.get("rows", 0)
        and not exposure.get("parent_mismatches")
        and not exposure.get("unknown_conditions")
    )
    candidates, excluded = [], []
    for node in classes:
        family = families[node["family"]]
        coords = coordinates(node)
        adjacent_coords = [coord for coord in coords if coord["class_id"] in adjacent]
        eligible = coords
        reason = None
        if node.get("stage_exclusion"):
            reason = node["stage_exclusion"]
        elif node.get("parent"):
            reason = "parent_class"
        elif node.get("n", 0) > 0:
            reason = "already_studied"
        elif node.get("consumed") is False:
            reason = "no_decision_consumer"
        elif mode == "EXPLOIT":
            eligible = [
                coord
                for coord in adjacent_coords
                if coord["parameter_key"] not in capped.get(node["family"], {})
            ]
            if not family.get("ordered") or not adjacent_coords:
                reason = "not_adjacent"
            elif not eligible:
                reason = "parameter_cap"
        elif family.get("ordered") and adjacent_coords:
            reason = "adjacent"
        elif not family.get("ordered") and not node.get("untried"):
            reason = "unordered_tried"
        if (
            reason is None
            and (complete or zero_reason == "insufficient_evidence")
            and node.get("changed_requests") == 0
            and not node.get("unknown_routes")
            and not node.get("unknown_conditions")
        ):
            reason = zero_reason
        if (
            reason is None
            and node.get("changed_requests") is None
            and tree["evidence"].get("signal_evidence_sha256") is not None
        ):
            reason = (
                "condition_signal_not_recorded"
                if node["family"] == "condition"
                else "behavior_not_recorded"
            )
        if reason is not None:
            excluded.append({"class_id": node["class_id"], "reason": reason})
            continue
        # Issue one proposal per behavior but identify the executable edit that
        # qualified, even if its canonical representative belongs to another field.
        chosen = next(
            (coord for coord in eligible if coord["class_id"] == node["class_id"]),
            eligible[0],
        )
        candidates.append(
            {
                **node,
                "behavior_class_id": node["class_id"],
                "class_id": chosen["class_id"],
                "parameter_key": chosen["parameter_key"],
                "direction": chosen["direction"],
                "config_sha256": chosen["config_sha256"],
                "proposal": chosen.get("proposal"),
            }
        )
    return candidates, excluded


def _exposure(node):
    return (node.get("delivery") or {}).get(
        "exposure_seconds", node.get("exposure_seconds")
    )


def _score(node, parent_n, mode_size, total_exposure, prior, factor=1.0):
    exposure = _exposure(node)
    p_exp = (
        factor * exposure / total_exposure
        if isinstance(exposure, (int, float)) and total_exposure > 0
        else None
    )
    p_eff = (
        prior * p_exp + (1 - prior) / mode_size if p_exp is not None else 1 / mode_size
    )
    explore = (
        math.sqrt(2) * p_eff * math.sqrt(max(1, parent_n)) / (1 + node.get("n", 0))
    )
    return round((node.get("reward_mean") or 0.0) + explore, 6), {
        "Q": node.get("reward_mean") or 0.0,
        "N": node.get("n", 0),
        "P_exp": None if p_exp is None else round(p_exp, 6),
        "P_eff": round(p_eff, 6),
        "explore": round(explore, 6),
    }


def _scope(tree, classes, status):
    declared = tree.get("evidence", {}).get("edit_spaces") or {}
    unknown = [
        node["class_id"]
        for node in classes
        if node.get("consumed") is not False and node.get("partial")
    ]
    return {
        **declared,
        "status": status,
        "partial_classes": sorted(unknown),
        "equivalent_classes": {
            node["class_id"]: node["merged_from"]
            for node in classes
            if node.get("merged_from")
        },
    }


def _empty_status(tree, excluded):
    if not (tree["evidence"].get("edit_spaces") or {}).get("pinned"):
        return "unconfirmed_edit_space"
    joint_report = tree["evidence"].get("interactions") or {}
    if joint_report.get("insufficient_paths") or (
        joint_report.get("declared")
        and joint_report.get("status") == "insufficient_evidence"
    ):
        return "missing_replay_evidence"
    unknown = {"behavior_not_recorded", "condition_signal_not_recorded"}
    reasons = {item["reason"] for item in excluded}
    if reasons & unknown or any(
        node.get("partial") and node.get("consumed") is not False
        for node in _classes(tree)
    ):
        return "missing_replay_evidence"
    if reasons - {
        "parent_class",
        "already_studied",
        "zero_behavior_on_packet",
        "no_decision_consumer",
    }:
        return "allocation_restricted"
    return "exhausted_on_declared_space"


def select(tree, state, mode):
    """Return one deterministic allocator receipt."""
    check(mode.get("mode") in ("STOP", "MEASURE", "EXPLORE", "EXPLOIT"), "unknown mode")
    current = mode["mode"]
    classes = _classes(tree)
    best = _best(classes)
    adjacent = _adjacent(tree, best)
    pruned = _pruning(tree, classes)
    capped = _cap(classes)
    parent_n = sum(node.get("n", 0) for node in classes)
    total_exposure = sum(_exposure(node) or 0 for node in classes)
    prior = 0.5
    if current in ("STOP", "MEASURE"):
        return {
            "schema": SCHEMA,
            "mode": current,
            "effective_mode": current,
            "parent": tree["root"]["record_id"],
            "reason": mode.get("reason"),
            "measurement": mode.get("measurement"),
            "tree_sha256": digest(
                json.dumps(tree, sort_keys=True, ensure_ascii=False).encode()
            ),
            "selected": None,
            "search_scope": _scope(tree, classes, "mode_gate"),
            "candidates": [],
            "excluded": [],
            "pruning": [],
            "cap": capped,
            "prior_trust": "insufficient_samples",
        }
    evidence = (tree.get("evidence") or {}).get("exposure") or {}
    insufficient = evidence.get("sufficient") is False
    zero_reason = "insufficient_evidence" if insufficient else "zero_behavior_on_packet"
    candidates, excluded = _partition(
        tree, classes, current, adjacent, capped, zero_reason
    )
    if current == "EXPLOIT" and not candidates:
        current = "EXPLORE"
        candidates, excluded = _partition(
            tree, classes, current, adjacent, capped, zero_reason
        )
    elif current == "EXPLORE" and not any(node.get("n", 0) == 0 for node in candidates):
        # Exploration has nothing untried left, so refining an adjacent class is
        # still better than repeating a finished study.
        refined, refined_excluded = _partition(
            tree, classes, "EXPLOIT", adjacent, capped, zero_reason
        )
        if any(node.get("n", 0) == 0 for node in refined):
            current = "EXPLOIT"
            candidates, excluded = refined, refined_excluded
    scored = []
    bias = None
    headroom = (tree.get("evidence") or {}).get("correctness_headroom") or {}
    if headroom.get("no_correctness_headroom") is True:
        strong = [
            node for node in candidates if node.get("direction") == "toward_strong"
        ]
        if strong:
            bias = {
                "no_correctness_headroom": True,
                "excluded": [],
                "factor": DIRECTION_FACTOR,
                "fallback": len(strong) == len(candidates),
            }
    for node in candidates:
        factor = (pruned.get(node["class_id"]) or {}).get("factor", 1.0)
        if bias is not None and node.get("direction") == "toward_strong":
            factor = min(factor, bias["factor"])
        score, parts = _score(
            node, parent_n, max(1, len(candidates)), total_exposure, prior, factor
        )
        scored.append(
            {
                "family": node["family"],
                "class_id": node["class_id"],
                "parameter_key": node["parameter_key"],
                "config_sha256": node["config_sha256"],
                "proposal": node.get("proposal"),
                **(
                    {"interaction": node["interaction"]}
                    if node.get("interaction")
                    else {}
                ),
                "behavior_class_id": node["behavior_class_id"],
                "score": score,
                "delivery": node.get("delivery"),
                "eligible": True,
                "reason": None,
                **parts,
            }
        )
    scored.sort(key=lambda item: (-item["score"], item["class_id"]))
    selected = scored[0] if scored else None
    if insufficient:
        # A packet that does not cover the measured traffic cannot rank
        # classes; fail closed instead of promoting a class on 32 requests.
        selected = None
    receipt = {
        "schema": SCHEMA,
        "mode": mode["mode"],
        "effective_mode": current,
        "parent": tree["root"]["record_id"],
        "tree_sha256": digest(
            json.dumps(tree, sort_keys=True, ensure_ascii=False).encode()
        ),
        "state_sha256": digest(
            json.dumps(state, sort_keys=True, ensure_ascii=False).encode()
        ),
        "selected": (
            {
                "family": selected["family"],
                "class_id": selected["class_id"],
                "score": selected["score"],
                "parameter_key": selected["parameter_key"],
                "config_sha256": selected["config_sha256"],
                **(
                    {"proposal": selected["proposal"]}
                    if selected.get("proposal")
                    else {}
                ),
                "behavior_class_id": selected["behavior_class_id"],
                **(
                    {"interaction": selected["interaction"]}
                    if selected.get("interaction")
                    else {}
                ),
            }
            if selected
            else None
        ),
        "candidates": scored,
        "excluded": excluded,
        "pruning": sorted(pruned.values(), key=lambda item: item["class_id"]),
        "direction_bias": bias,
        "cap": capped,
        "prior_trust": "insufficient_samples",
        "deterministic": True,
    }
    if insufficient:
        receipt["blocked"] = "insufficient_evidence"
        receipt["evidence_reason"] = evidence.get("insufficient_reason")
    status = "candidate_available" if selected else _empty_status(tree, excluded)
    receipt["search_scope"] = _scope(tree, classes, receipt.get("blocked", status))
    return receipt
