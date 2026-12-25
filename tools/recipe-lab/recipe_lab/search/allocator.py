"""Choose the next edit class with PUCT, mode gating, pruning and a cap.

The allocator only proposes a class. It never dispatches a study, changes a
verdict or writes the ledger; the operator still runs ``plan-dev`` and
``schedule`` explicitly.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from statistics import median_low

from recipe_lab.core.loop_evidence import check, digest, is_number
from recipe_lab.search import portfolio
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
# Discount the strong-lane exploration prior when every measured case already passes.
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
            type(item.get("reward")) in (int, float) and item["reward"] <= 0
            for item in recent
        ):
            capped.setdefault(family, {})[key] = {
                "consecutive_without_gain": CAP_STUDIES
            }
    return capped


def _delivery_direction(node, complete):
    """Classify actual dispatch changes separately from parameter direction."""
    counts = node.get("directions") or {}
    delivery = node.get("delivery") or {}
    if (
        not complete
        or node.get("partial")
        or node.get("unknown_routes")
        or node.get("unknown_conditions")
        or node.get("unreplayable")
        or not counts
        or not delivery
        or sum(counts.values()) != node.get("changed_requests")
    ):
        return "unknown"
    fast = counts.get("toward_fast", 0)
    strong = counts.get("toward_strong", 0)
    if fast + strong != delivery.get("model_changes"):
        return "unknown"
    if fast and strong:
        return "mixed"
    if fast or strong:
        return "toward_fast" if fast else "toward_strong"
    if delivery.get("same_model_policy_changes"):
        return "policy_only"
    if delivery.get("decision_only"):
        return "decision_only"
    return "unchanged"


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
        and exposure.get("evaluated_requests") == exposure.get("rows")
        and (exposure.get("scope") or {}).get("requests", exposure.get("rows"))
        == exposure.get("rows")
        and exposure.get("sufficient") is not False
        and not exposure.get("stateful_unknown_requests")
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
            if node.get("reason") and node.get("unknown_routes"):
                reason = node["reason"]
            elif node["family"] == "condition":
                reason = "condition_signal_not_recorded"
            else:
                reason = "behavior_not_recorded"
        if reason is not None:
            excluded.append({"class_id": node["class_id"], "reason": reason})
            continue
        # Issue one proposal per behavior but identify the executable edit that
        # qualified, even if its canonical representative belongs to another field.
        chosen = next(
            (coord for coord in eligible if coord["class_id"] == node["class_id"]),
            eligible[0],
        )
        delivery = chosen.get(
            "delivery",
            node.get("delivery") if chosen["class_id"] == node["class_id"] else None,
        )
        candidate = {
            **node,
            "behavior_class_id": node["class_id"],
            "class_id": chosen["class_id"],
            "parameter_key": chosen["parameter_key"],
            "direction": chosen["direction"],
            "partial": chosen.get("partial", False)
            or bool(node.get("unknown_routes") or node.get("unknown_conditions")),
            "config_sha256": chosen["config_sha256"],
            "proposal": chosen.get("proposal"),
            "delivery": delivery,
        }
        candidate["delivery_direction"] = _delivery_direction(candidate, complete)
        if evidence.get("signal_evidence_sha256") is not None:
            candidate["direction"] = candidate["delivery_direction"]
        candidates.append(candidate)
    return candidates, excluded


def _prefix_weights(candidates):
    """Normalize evidence across eligible edits, keeping unknown outcomes neutral."""
    evidence = [
        (node.get("delivery") or {}).get("prefix_prior") or {} for node in candidates
    ]
    # A signed delta is comparable only over the whole observed intervention.
    # A partially replayed class can contain additional, unobserved changes.
    deltas = [
        None if node.get("partial") else item.get("net_prefix_seconds")
        for node, item in zip(candidates, evidence, strict=True)
    ]
    scale = max((abs(delta) for delta in deltas if delta is not None), default=0)
    weights = []
    for node, item, delta in zip(candidates, evidence, deltas, strict=True):
        count = item.get("changed_deliveries")
        exceeds = (item.get("target_budget") or {}).get("exceeds", 0)
        weight = 1 - exceeds / count if count else 1.0
        if count == 0 and not node.get("partial"):
            # Changing a decision name alone leaves the delivered policy unchanged.
            weight = 0.0
        if scale and delta is not None:
            weight *= 1 + delta / scale
        weights.append(weight)
    total = sum(weights)
    return [weight / total if total else 1 / len(weights) for weight in weights]


def _score(node, parent_n, mode_size, weight, prior, factor=1.0):
    evidence_prior = factor * weight
    p_eff = prior * evidence_prior + (1 - prior) / mode_size
    explore = (
        math.sqrt(2) * p_eff * math.sqrt(max(1, parent_n)) / (1 + node.get("n", 0))
    )
    return round((node.get("reward_mean") or 0.0) + explore, 6), {
        "Q": node.get("reward_mean") or 0.0,
        "N": node.get("n", 0),
        "P_evidence": round(evidence_prior, 6),
        "P_eff": round(p_eff, 6),
        "explore": round(explore, 6),
    }


def _exposure(node):
    return (node.get("delivery") or {}).get(
        "exposure_seconds", node.get("exposure_seconds")
    )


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


def _timing_evidence(node):
    if node["delivery_direction"] == "unknown":
        return "unknown"
    prior = (node.get("delivery") or {}).get("prefix_prior") or {}
    if not prior.get("changed_deliveries"):
        return "not_applicable"
    if prior.get("net_prefix_seconds") is not None:
        return "paired"
    return "partial" if prior.get("paired_deliveries") else "unpaired"


def _size(node):
    prior = (node.get("delivery") or {}).get("prefix_prior") or {}
    return prior.get("changed_deliveries", node.get("changed_requests"))


def _intervention_order(items):
    """Compare only dimensions known across this tie. Never impute missing costs."""
    costs = [item.get("intervention_cost") for item in items]
    if not all(costs) or any(
        not item["exploration_tie"]["marginal_coverage"].get("first_group")
        for item in items
    ):
        return {}
    prices = [cost.get("fixed_usage_price_delta") for cost in costs]
    priced = all(prices) and len({price["currency"] for price in prices}) == 1
    fields = [
        field
        for field in (
            "added_strong_calls",
            "max_added_strong_per_task",
            "passed_task_changes",
            "added_strong_input_tokens",
            "switch_delta",
            "longest_strong_run",
        )
        if all(cost.get(field) is not None for cost in costs)
    ]
    # Lexicographic ordering respects dominance without a quadratic comparison
    # or an exchange rate between a new task, a token and a model switch.
    order = {}
    for item, cost, price in zip(items, costs, prices, strict=True):
        tie = item["exploration_tie"]
        tie["cost_order"] = (["gross_price_added"] if priced else []) + fields
        order[item["class_id"]] = (
            *((price["added"],) if priced else ()),
            *(cost[field] for field in fields),
        )
    return order


def _model_reversion(item, reversions):
    """Zero model changes provide no evidence of a novel model intervention."""
    change = reversions.get(item.get("config_sha256"))
    if (
        item["timing_evidence"] == "unpaired"
        and not item["partial"]
        and isinstance(change, dict)
        and change.get("scope") == "model"
        and type(change.get("changed")) is int
        and change["changed"] > 0
        and is_number(change.get("ratio"))
        and 0 <= change["ratio"] <= 1
    ):
        return change
    return None


def _rank_candidates(scored, classes, *, explore, reversions=None):
    """Diversify tied exploration without treating changed deliveries as savings."""
    tried = {
        _size(node)
        for node in classes
        if node.get("n")
        and not node.get("parent")
        and _delivery_direction(node, complete=True) != "unknown"
        and _size(node)
    }
    groups = {}
    fallback = set()
    margins = {
        node["class_id"]: node["exploration_coverage"]
        for node in classes
        if node.get("exploration_coverage")
    }
    for item in scored:
        if explore and item["timing_evidence"] == "unpaired":
            groups.setdefault(item["score"], set()).add(_size(item))
        if (
            item["timing_evidence"] != "unpaired"
            or item.get("behavior_class_id") not in margins
        ):
            fallback.add(item["score"])

    # Identical sizes from several rules must not skew the initial median.
    centers = {score: median_low(sizes) for score, sizes in groups.items()}

    comparable = defaultdict(list)
    for item in scored:
        sizes = groups.get(item["score"], ())
        if sizes and item["score"] not in fallback:
            item["exploration_tie"] = {
                "marginal_coverage": margins[item["behavior_class_id"]]
            }
            comparable[item["score"]].append(item)
            continue
        if item["timing_evidence"] != "unpaired" or len(sizes) <= 1:
            continue
        if tried:
            gap = min(abs(_size(item) - seen) for seen in tried)
            item["exploration_tie"] = {"nearest_studied_gap": gap}
        else:
            item["exploration_tie"] = {
                "median_changed_deliveries": centers[item["score"]]
            }

    order = {}
    for items in comparable.values():
        order.update(_intervention_order(items))

    def priority(item):
        gain = item.get("exploration_tie", {}).get("marginal_coverage", {})
        return (
            -item["score"],
            -gain.get("new_tasks", 0),
            -gain.get("new_failed_tasks", 0),
            -gain["new_first_tasks"] if item["class_id"] in order else 0,
        )

    # Compare restoration only when every peer at this priority has evidence.
    # Keep individual observations available for cross-parent comparisons.
    incomplete = set()
    if explore and reversions:
        for item in scored:
            change = _model_reversion(item, reversions)
            if change:
                item["reversion"] = change
            else:
                incomplete.add(priority(item))

    def rank(item):
        size = _size(item)
        tie = item.get("exploration_tie", {})
        group = priority(item)
        ratio = (
            item["reversion"]["ratio"]
            if explore and reversions and group not in incomplete
            else None
        )
        if not size or item["partial"]:
            distance = size = math.inf
        elif item["timing_evidence"] == "partial":
            distance = math.inf
        elif "nearest_studied_gap" in tie:
            distance = -tie["nearest_studied_gap"]
        else:
            distance = abs(size - tie.get("median_changed_deliveries", size))
        # Changed suffixes describe intervention size, never independent gain.
        return (
            group,
            ratio,
            order.get(item["class_id"], ()),
            distance,
            size,
            item["class_id"],
        )

    scored.sort(key=rank)
    if order:
        seen = set()
        for item in scored:
            if item["class_id"] in order:
                tie = item["exploration_tie"]
                group = item["score"], tie["marginal_coverage"]["first_group"]
                tie["group_representative"] = group not in seen
                seen.add(group)
        # Keep every alternative eligible for later refinement. Stable sort
        # puts one representative per entry pattern first within each score.
        scored.sort(
            key=lambda item: (
                -item["score"],
                not item.get("exploration_tie", {}).get("group_representative", True),
            )
        )


def _balance(option, goal):
    """Minimize the largest uncovered fraction or intervention burden."""
    need = goal["shortfall"]
    uncovered = max(0, need - option["gap_tasks"]) / need
    collateral = option["passed_tasks"] / max(1, goal["passed"])
    added = option["added_strong_calls"] / goal["requests"]
    return max(uncovered, collateral, added)


def _saving_first(scored):
    """Look for actual removals on prefixes of a measured parent."""
    choices = []
    for item in scored:
        cost = item.get("intervention_cost")
        if item["N"] or item["partial"] or not cost:
            continue
        saving = cost["removed_strong_calls"] - cost["added_strong_calls"]
        if saving > 0:
            choices.append(
                {
                    "saved": saving,
                    "risk": cost["passed_task_changes"],
                    "changed": item["changed_requests"],
                    "item": item,
                }
            )
    if not choices:
        return False
    front, _ = portfolio.frontier(
        choices, [("saved", 1), ("risk", -1), ("changed", -1)]
    )
    best = min(front, key=lambda p: (p["risk"], -p["saved"], p["changed"]))["item"]
    scored.remove(best)
    scored.insert(0, best)
    return True


def _quality_first(scored, goal=None):
    """Prefer a non-dominated repair opportunity during untried exploration."""
    options = []
    for item in scored:
        opportunity = item.get("quality_opportunity")
        if opportunity and not item["partial"] and item["N"] == 0:
            options.append(
                {
                    **opportunity,
                    "item": item,
                    "changed_requests": item["changed_requests"],
                    "added_strong_calls": item["intervention_cost"][
                        "added_strong_calls"
                    ],
                }
            )
    if not options:
        return
    front, _ = portfolio.frontier(
        options,
        [
            ("gap_tasks", 1),
            ("remaining_share", 1),
            ("passed_tasks", -1),
            ("added_strong_calls", -1),
            ("changed_requests", -1),
        ],
    )
    if goal and goal["shortfall"]:
        for option in options:
            option["item"]["quality_balance"] = round(_balance(option, goal), 8)
    anchor = goal and goal.get("direction") == "quality_anchor"
    # Preserve the PUCT order on equal evidence. Never filter out ordinary
    # exploration, change rewards or override a scheduled confirmation.
    best = min(
        front,
        key=lambda p: (
            -min(goal["shortfall"], p["gap_tasks"]) if anchor else 0,
            p["item"].get("quality_balance", 0),
            p["passed_tasks"],
            -p["remaining_share"],
            p["added_strong_calls"],
            p["changed_requests"],
        ),
    )["item"]
    scored.remove(best)
    scored.insert(0, best)


def select(tree, state, mode, *, reversions=None):
    """Return one deterministic allocator receipt."""
    check(mode.get("mode") in ("STOP", "MEASURE", "EXPLORE", "EXPLOIT"), "unknown mode")
    current = mode["mode"]
    classes = _classes(tree)
    best = _best(classes)
    adjacent = _adjacent(tree, best)
    pruned = _pruning(tree, classes)
    capped = _cap(classes)
    parent_n = sum(node.get("n", 0) for node in classes)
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
    total_exposure = sum(_exposure(node) or 0 for node in classes)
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
    for node, weight in zip(candidates, _prefix_weights(candidates), strict=True):
        factor = (pruned.get(node["class_id"]) or {}).get("factor", 1.0)
        if bias is not None and node.get("direction") == "toward_strong":
            factor = min(factor, bias["factor"])
        score, parts = _score(node, parent_n, len(candidates), weight, prior, factor)
        # Preserve the old receipt's exposure statistic for historical comparisons.
        exposure = _exposure(node)
        parts["P_exp"] = (
            round(factor * exposure / total_exposure, 6)
            if exposure is not None and total_exposure
            else None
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
                **(
                    {"intervention_cost": node["intervention"]["cost"]}
                    if node.get("intervention")
                    else {}
                ),
                **(
                    {"quality_opportunity": node["quality_opportunity"]}
                    if node.get("quality_opportunity")
                    else {}
                ),
                "delivery": node.get("delivery"),
                "delivery_direction": node["delivery_direction"],
                "timing_evidence": _timing_evidence(node),
                "changed_requests": node.get("changed_requests"),
                "partial": node.get("partial", False),
                "eligible": True,
                "reason": None,
                **parts,
            }
        )

    _rank_candidates(
        scored, classes, explore=current == "EXPLORE", reversions=reversions
    )
    goal = (tree.get("evidence") or {}).get("quality_goal")
    saving = goal and goal.get("direction") == "reduce_cost"
    if current == "EXPLORE" and not (saving and _saving_first(scored)):
        _quality_first(scored, goal)
    opportunity = mode.get("untried_coverage", {})
    if opportunity.get("proposal_mode") and not insufficient:
        # Bind the receipt to the actual independent proposal from the preview.
        chosen = next(
            (x for x in scored if x["class_id"] == opportunity["class_id"]), None
        )
        check(
            chosen and current == opportunity["proposal_mode"],
            "stale intervention preview",
        )
        scored.remove(chosen)
        scored.insert(0, chosen)
        chosen["independent_intervention"] = opportunity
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
        **({"quality_goal": goal} if goal else {}),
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
