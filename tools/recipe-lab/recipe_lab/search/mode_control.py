"""Diagnose the search mode from the state features (rules first)."""

from __future__ import annotations

from recipe_lab.search import allocator, portfolio, search_tree

SCHEMA = "recipe-lab-mode-v1"
MISSES_BEFORE_REPEAT = 2

# AutoEP-style mapping of the existing next_probe actions. Kept as data so the
# later optional LLM diagnosis can be compared against the same table.
ACTION_MODES = {
    "reproduce_passing_parent": "MEASURE",
    "repeat_conflicting_comparisons": "MEASURE",
    "verify_guard_repeatability": "MEASURE",
    "collect_depth_observations": "MEASURE",
    "collect_discriminating_prefix": "MEASURE",
    "find_distinct_reproducible_guard": "MEASURE",
    "review_paired_development_result": "MEASURE",
    "inspect_backend_limits": "STOP",
    "inspect_reference_on_gateway": "STOP",
    "diagnose_reference": "STOP",
    "diagnose_gateway_probe": "STOP",
    "complete_gateway_probe": "STOP",
    "probe_real_backends": "STOP",
    "probe_public_route": "EXPLOIT",
    "adapt_reference": "EXPLOIT",
    "compare_gateway_decisions": "EXPLOIT",
    "plan_paired_development": "EXPLOIT",
    "protect_regressed_task": "EXPLOIT",
    "retain_parent": "EXPLOIT",
    "confirm_frozen_candidate": "EXPLOIT",
}


def previous_from_tree(tree):
    """Current-parent outcomes in evidence order, including inconclusive rounds."""
    parent = tree["root"]["record_id"]
    studies = sorted(
        search_tree.local_studies(tree),
        key=lambda item: (item["order"], item.get("completed_at_ns", 0)),
    )
    proposals = {
        (coord["class_id"], coord.get("config_sha256")): coord["proposal"]
        for family in tree["root"].get("families", [])
        for node in family["classes"]
        for coord in (node.get("coordinates") or [node])
        if coord.get("proposal")
    }
    history = []
    for study in studies:
        if study.get("parent") != parent:
            continue
        mode = study.get("execution_mode")
        proposal = (
            study.get("proposal")
            or study.get("joint_proposal")
            or proposals.get((study.get("class_id"), study.get("candidate_sha256")))
        )
        history.append(
            {
                "study": study["study"],
                "parent": parent,
                "order": study["order"],
                "completed_at_ns": study.get("completed_at_ns"),
                "order_source": study["order_source"],
                "decision": study["decision"],
                **(
                    {"baseline_acceptance": study["baseline_acceptance"]}
                    if "baseline_acceptance" in study
                    else {}
                ),
                "reward": study["reward"],
                "mode": mode or "SEARCH",
                "mode_source": "allocator_receipt" if mode else "inferred_search",
                "family": study.get("family"),
                "class_id": study.get("class_id"),
                "candidate_sha256": study.get("candidate_sha256"),
                **({"proposal": proposal} if proposal else {}),
                "cases": study.get("measurement_cases")
                or [
                    task
                    for task in (study.get("guard_task"), study.get("target_task"))
                    if task
                ],
            }
        )
    return history


def _value(state, key):
    return (state["features"].get(key) or {}).get("value")


def _target(event):
    return {
        key: event.get(key)
        for key in (
            *(("proposal",) if event.get("proposal") else ()),
            "parent",
            "study",
            "family",
            "class_id",
            "candidate_sha256",
            "cases",
        )
    }


def _repeat(history, *, adaptive=False):
    """Return a pending repeat or a confirmed stop for this parent."""
    misses = 0
    pending = None
    confirmed = False
    for event in history:
        reward = event.get("reward")
        decision = event.get("decision")
        valid = reward is not None and decision in ("advance", "drop")
        if valid and (reward > 0 or (adaptive and decision == "advance")):
            misses, pending = 0, None
            confirmed = False
            continue
        if pending is not None:
            if (
                valid
                and event["mode"] == "MEASURE"
                and pending.get("candidate_sha256")
                and event.get("candidate_sha256") == pending["candidate_sha256"]
                and set(event.get("cases") or ()) == set(pending.get("cases") or ())
            ):
                if not adaptive:
                    return "STOP", pending
                confirmed = True
            continue
        if valid and event["mode"] in ("EXPLORE", "EXPLOIT", "SEARCH"):
            misses += 1
            if misses == MISSES_BEFORE_REPEAT:
                pending = _target(event)
        else:
            misses = 0
    if confirmed:
        return "STOP", pending
    return ("MEASURE", pending) if pending else (None, None)


def _deferred_target(history, deferred):
    """Find the newest deferral still lacking a graded repeat on the same cases."""
    resolved = set()
    for event in reversed(history):
        key = (event.get("candidate_sha256"), frozenset(event.get("cases") or ()))
        if (
            key[0]
            and key[1]
            and event.get("mode") == "MEASURE"
            and event.get("reward") is not None
        ):
            resolved.add(key)
        if event.get("study") in deferred and key not in resolved:
            return _target(event)
    return None


def _independent(gain):
    if not gain or not gain.get("new_requests"):
        return False
    if "new_first_tasks" in gain:
        return gain["new_first_tasks"] > 0
    return gain.get("new_tasks") or gain.get("overlap_requests") == 0


def _alternatives(tree, state, reversions):
    """Keep normal eligibility, then compare independent edits across both modes."""
    margins = {
        n["class_id"]: n.get("exploration_coverage")
        for family in tree["root"]["families"]
        for n in family["classes"]
    }
    options = []
    for mode in ("EXPLORE", "EXPLOIT"):
        preview = allocator.select(tree, state, {"mode": mode}, reversions=reversions)
        if not preview["selected"] or preview["effective_mode"] != mode:
            continue
        for item in preview["candidates"]:
            gain = margins[item["behavior_class_id"]]
            if item["partial"] or not _independent(gain):
                continue
            option = {
                **gain,
                "class_id": item["class_id"],
                "proposal_mode": mode,
                "added_strong_calls": (item.get("intervention_cost") or {}).get(
                    "added_strong_calls"
                ),
                "restored_fraction": (item.get("reversion") or {}).get("ratio"),
            }
            saving = (preview.get("quality_goal") or {}).get(
                "direction"
            ) == "reduce_cost"
            if mode == "EXPLORE" and (
                item.get("quality_opportunity")
                or (saving and item is preview["candidates"][0])
            ):
                return option
            options.append(option)
    choices, _ = portfolio.frontier(
        options,
        [
            ("new_tasks", 1),
            ("new_failed_tasks", 1),
            ("new_first_tasks", 1),
            ("added_strong_calls", -1),
            ("restored_fraction", -1),
        ],
    )
    # Preserve the allocator's order among non-dominated interventions.
    return choices[0] if choices else None


def _fresh_exploration(tree, state, history, *, adaptive=False, reversions=None):
    """Only a legal, independent intervention can postpone a scored repeat."""
    recent = history[-MISSES_BEFORE_REPEAT:]
    if tree is None:
        return None
    if adaptive:
        return _alternatives(tree, state, reversions)
    if len(
        {e.get("candidate_sha256") for e in recent}
    ) != MISSES_BEFORE_REPEAT or not all(
        e.get("candidate_sha256")
        and e.get("mode") in ("EXPLORE", "EXPLOIT")
        and e.get("decision") == "drop"
        and e.get("baseline_acceptance") == "not_met"
        for e in recent
    ):
        return None
    # Apply the real stage, budget, direction and eligibility rules. An
    # untried parameter alone says nothing about which requests it can reach.
    preview = allocator.select(tree, state, {"mode": "EXPLORE"}, reversions=reversions)
    if not preview["selected"] or preview["effective_mode"] != "EXPLORE":
        return None
    winner = preview["candidates"][0]
    gain = winner.get("exploration_tie", {}).get("marginal_coverage")
    if _independent(gain):
        return {"class_id": winner["class_id"], **gain}
    return None


def environment_blocked(state):
    invalid = _value(state, "F7")
    return invalid is not None and invalid > 0.2  # noqa: PLR2004


def diagnose(state, previous=(), *, tree=None, adaptive=False, reversions=None):
    """Keep every triggered rule and select one action in priority order."""
    parent = state.get("parent")
    history = [
        event for event in previous if parent is None or event.get("parent") == parent
    ]
    f2, f3, f4, f5, f7 = (
        _value(state, name) for name in ("F2", "F3", "F4", "F5", "F7")
    )
    rules = []
    if environment_blocked(state):
        rules.append(("STOP", f"F7={f7} (invalid attempts); repair the environment"))
    brake, target = _repeat(history, adaptive=adaptive)
    overrides = []
    if brake == "STOP":
        overrides.append("the requested repeat confirmed no gain on this parent")
        rules.append((brake, overrides[-1]))
    elif brake == "MEASURE":
        overrides.append("two consecutive non-positive exploration/exploitation rounds")
        rules.append((brake, overrides[-1]))
    streak = len(history) >= 3 and all(  # noqa: PLR2004
        event.get("mode") in ("EXPLORE", "EXPLOIT", "SEARCH")
        and not (adaptive and event.get("decision") == "advance")
        and type(event.get("reward")) in (int, float)
        and event["reward"] <= 0
        for event in history[-3:]
    )
    if streak:
        overrides.append("three consecutive non-positive rounds")
        rules.append(("STOP", overrides[-1]))
    repair = False
    if f4 is not None and f4 > 0.3:  # noqa: PLR2004
        deferred = (state["features"].get("F4") or {}).get("basis") or []
        unresolved = _deferred_target(history, deferred)
        known = {row.get("study") for row in history}
        if unresolved or not deferred or set(deferred) - known:
            repair = True
            repair_rule = ("MEASURE", f"F4={f4} (deferred studies)")
            if adaptive and not environment_blocked(state):
                rules.insert(0, repair_rule)
                target = unresolved
            else:
                rules.append(repair_rule)
                target = target or unresolved
    if f3 is not None and (
        f3["mean_reward"] <= 0 or f3["studies_since_positive"] >= 2  # noqa: PLR2004
    ):
        rules.append(("EXPLORE", f"F3={f3} (recent reward trend)"))
    if f5 is not None and f5 > 0.34:  # noqa: PLR2004
        rules.append(("EXPLORE", f"F5={f5} (regressions)"))
    if f2 is not None and f2 > 0.5:  # noqa: PLR2004
        rules.append(("EXPLORE", f"F2={f2} (untried classes)"))
    if (
        f3 is not None
        and f3["mean_reward"] > 0
        and (f5 is None or f5 <= 0.34)  # noqa: PLR2004
    ):
        rules.append(("EXPLOIT", f"F3={f3['mean_reward']} (recent reward)"))
    if not rules:
        rules.append(
            ("EXPLORE", "insufficient evidence for a trend; start with exploration")
        )
    opportunity = None
    # Losing evidence applies to the tested interventions. A hard block or
    # missing measurement still takes priority over new work.
    gates = [m for m, _ in rules if m in ("STOP", "MEASURE")]
    # A third loss can add a soft STOP to a pending repeat. It does not
    # convert that repeat into a required evidence repair.
    soft_gate = adaptive and not repair and not environment_blocked(state)
    repeat_only = brake == "MEASURE" and (gates == ["MEASURE"] or soft_gate)
    if repeat_only or (soft_gate and (brake or streak)):
        opportunity = _fresh_exploration(
            tree, state, history, adaptive=adaptive, reversions=reversions
        )
        if opportunity:
            overrides.append(
                "explore a new development intervention before confirmation"
            )
            rules.insert(
                0, (opportunity.get("proposal_mode", "EXPLORE"), overrides[-1])
            )
    mode, reason = rules[0]
    measurement = None
    complete = (
        target and target["candidate_sha256"] and target["class_id"] and target["cases"]
    )
    if mode == "MEASURE":
        measurement = {
            "target": target,
            "missing_evidence": (
                None
                if complete
                else "identify a replayable candidate and paired cases on the current parent"
            ),
        }
    return {
        "schema": SCHEMA,
        "mode": mode,
        "parent": parent,
        "reason": reason,
        "basis": [why for _, why in rules],
        "matched_rules": [{"mode": name, "reason": why} for name, why in rules],
        "overrides": overrides,
        **({"untried_coverage": opportunity} if opportunity else {}),
        "history": history,
        "measurement": measurement,
        **(
            {"deferrable_repeat": target["study"]}
            if repeat_only and complete and (measurement or adaptive)
            else {}
        ),
        "action_modes": ACTION_MODES,
    }
