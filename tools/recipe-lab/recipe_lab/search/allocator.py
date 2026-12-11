"""Choose the next edit class with PUCT, mode gating, pruning and a cap.

The allocator only proposes a class. It never dispatches a study, changes a
verdict or writes the ledger; the operator still runs ``plan-dev`` and
``schedule`` explicitly.
"""

from __future__ import annotations

import json
import math

from recipe_lab.core.loop_evidence import check, digest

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


def _ordered(family):
    return bool((family or {}).get("ordered"))


def _rank(node):
    value = node.get("representative")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _adjacent(tree, best):
    """Class ids adjacent to the best node inside its ordered family."""
    if best is None or _rank(best) is None:
        return set()
    family = next(
        (item for item in tree["root"]["families"] if item["family"] == best["family"]),
        None,
    )
    if family is None or not family.get("ordered"):
        return set()
    ordered = sorted(
        (item for item in family.get("classes") or [] if _rank(item) is not None),
        key=_representative,
    )
    ids = [item["class_id"] for item in ordered]
    if best["class_id"] not in ids:
        return set()
    index = ids.index(best["class_id"])
    return {
        ids[position] for position in (index - 1, index + 1) if 0 <= position < len(ids)
    }


def _representative(node):
    value = node.get("representative")
    if isinstance(value, bool):
        return (1, 0.0, node["class_id"])
    if isinstance(value, (int, float)):
        return (0, float(value), node["class_id"])
    return (1, 0.0, node["class_id"])


def _mechanism(node):
    for study in node.get("trials") or []:
        name = study.get("mechanism")
        if (
            name in DIRECTIONAL
            and study.get("decision") == "drop"
            and study.get("guard_regressed")
        ):
            return name
    return None


def _pruning(tree, classes):
    """Downweight classes more aggressive than a guard-regressed drop."""
    ordered = {
        family["family"]: bool(family.get("ordered"))
        for family in tree["root"]["families"]
    }
    pruned = {}
    for node in classes:
        mechanism = _mechanism(node)
        if mechanism is None or not ordered.get(node["family"]):
            continue
        for other in classes:
            if other["family"] != node["family"]:
                continue
            if other.get("direction") != node.get("direction"):
                continue
            if (other.get("magnitude") or 0) <= (node.get("magnitude") or 0):
                continue
            # A more aggressive class that already paid off proves the
            # direction is not wrong; the drop was noise, capacity or the task.
            if (other.get("n") or 0) > 0 and (other.get("reward_mean") or 0) > 0:
                continue
            pruned[other["class_id"]] = {
                "class_id": other["class_id"],
                "mechanism": mechanism,
                "factor": 0.2,
            }
    return pruned


def _cap(classes):
    """Families whose last two counted studies both lacked a positive reward."""
    history = {}
    for node in classes:
        for study in node.get("trials") or []:
            if study.get("counted"):
                history.setdefault(node["family"], []).append(study)
    capped = {}
    for family, studies in history.items():
        ordered = sorted(studies, key=lambda item: item.get("order", 0))[-CAP_STUDIES:]
        if len(ordered) == CAP_STUDIES and all(
            (item.get("reward") or 0) <= 0 for item in ordered
        ):
            capped[family] = {
                "family": family,
                "consecutive_without_gain": CAP_STUDIES,
            }
    return capped


def _partition(
    tree, classes, mode, adjacent, capped, zero_reason="zero_behavior_on_packet"
):
    """Split classes into mode-eligible candidates and explained exclusions."""
    families = {item["family"]: item for item in tree["root"]["families"]}
    candidates, excluded = [], []
    for node in classes:
        family = families[node["family"]]
        reason = None
        if node.get("parent"):
            reason = "parent_class"
        elif node.get("n", 0) > 0:
            reason = "already_studied"
        elif node.get("consumed") is False:
            reason = "no_decision_consumer"
        elif mode == "EXPLOIT":
            if not family.get("ordered") or node["class_id"] not in adjacent:
                reason = "not_adjacent"
            elif node["family"] in capped:
                reason = "family_cap"
        elif family.get("ordered") and node["class_id"] in adjacent:
            reason = "adjacent"
        elif not family.get("ordered") and not node.get("untried"):
            reason = "unordered_tried"
        if reason is None and node.get("changed_requests") == 0:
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
        candidates.append(node)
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
