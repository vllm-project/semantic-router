"""Allocate full development trials among immutable, independently scored parents."""

from recipe_lab.search import objectives, parent_comparison, ranking, stability

REVISION = 3


def enabled(enrollment):
    return enrollment.get("parent_selection") == "portfolio"


def adaptive(enrollment):
    return enrollment.get("portfolio_revision") in (2, REVISION)


def measured_frontier(enrollment, closed):
    """Keep tradeoffs visible independently of expansion and final acceptance."""
    fields = enrollment.get("promotion", {}).get("frontier")
    if not fields:
        return None
    complete = {
        slot: row
        for slot, row in closed.items()
        if row.get("sample") and not row.get("recovery_cost", {}).get("segmented")
    }
    groups = stability.observations(enrollment, complete)
    configs = dict.fromkeys(
        [
            enrollment["initial_parent_sha256"],
            *(r["candidate_sha256"] for r in complete.values()),
        ]
    )
    values = {
        k: stability.measured_values(groups[k], fields) if k in groups else None
        for k in configs
    }
    return {"values": values, "members": _members(values, fields, configs)}


def _members(values, fields, configs):
    options = [dict(values[k], config_sha256=k) for k in configs if values.get(k)]
    front, _ = frontier(
        options, [(k, 1 if k in objectives.MAXIMIZE else -1) for k in fields]
    )
    return [row["config_sha256"] for row in front]


def describe(enrollment, events, closed, summary):
    """Separate eligibility to expand, preferred search parent and frozen winner."""
    positions = {slot: i for i, slot in enumerate(closed, 1)}
    branches = {
        stage["stage_sha256"]: {
            **stage["parent"],
            "trials": 0,
            "episodes": 0,
            "last_trial": positions.get((stage.get("promotion") or {}).get("study"), 0),
            "prefix_episodes": len(stage.get("new_prefix_attempts", [])),
            "improvements": 0,
            "qualified_trials": 0,
        }
        for stage in events
    }
    by_id = {e["stage_sha256"]: e for e in events}
    seen = {s["config_sha256"] for s in branches.values()}
    available = min(
        summary["remaining_trials"],
        summary["remaining_episodes"] // summary["minimum_trial_episodes"],
    )
    evidence = summary.get("stability", {}).get("policies", {})
    comparisons = {}
    measured = measured_frontier(enrollment, closed)
    choices = []
    initial = summary.get("initial_assessment", enrollment["initial_assessment"])
    if initial.get("rank") is not None:
        choices.append(
            {
                "config_sha256": enrollment["initial_parent_sha256"],
                "rank": initial["rank"],
            }
        )
    pending = None
    sensitive = []
    eligible = []
    policy = enrollment.get("promotion", {})
    for index, (slot, r) in enumerate(closed.items(), 1):
        key = r["stage_sha256"]
        branch = branches[key]
        branch["trials"] += 1
        branch["episodes"] += r["spent_episodes"]
        branch["last_trial"] = index
        result = parent_comparison.compare(enrollment, closed, by_id[key], slot)
        config = r["candidate_sha256"]
        rank = evidence.get(config, {}).get("rank")
        comparisons[slot] = {
            **result,
            "source_stage_sha256": key,
            "status": r["status"],
            "qualified": rank is not None,
        }
        if measured is not None:
            comparisons[slot]["on_frontier"] = config in measured["members"]
        if policy.get("require_intervention"):
            observed = r.get("intervention", {}).get("status", "unknown")
            comparisons[slot]["intervention"] = observed
            if observed != "observed":
                continue
        if enrollment.get("portfolio_revision") == REVISION and r.get(
            "recovery_cost", {}
        ).get("segmented"):
            continue
        if (
            r["status"] != "advance"
            or result["protected_losses"]
            or result["relation"] == "unknown"
            or (
                "promotion" in enrollment
                and (
                    result["relation"] != "better"
                    or result.get("promotion_guards") != "met"
                    or r.get("promotion_acceptance") != "met"
                )
            )
        ):
            continue
        if policy.get("require_stable") and not result["stable"]:
            # Repeated wins on the same edge are independent observations.
            # Reusing the same parent or importing historical scores is not.
            wins = sum(
                other["status"] == "advance"
                and other.get("promotion_acceptance") == "met"
                and other["candidate_sha256"] == config
                and other["stage_sha256"] == key
                and not other.get("recovery_cost", {}).get("segmented")
                for other in closed.values()
            )
            if wins < 2:  # noqa: PLR2004
                comparisons[slot]["expansion"] = "needs_confirmation"
                if config not in seen:
                    sensitive.append({"study": slot, "rank": result["candidate_rank"]})
                continue
            comparisons[slot]["expansion"] = "confirmed"
        eligible.append(slot)

    if measured is not None:
        # An ineligible result can be a useful observation. It should never
        # displace a viable parent, even if its measured numbers look better.
        pool = dict.fromkeys(
            [enrollment["initial_parent_sha256"]]
            + [closed[slot]["candidate_sha256"] for slot in eligible]
        )
        measured["expansion_members"] = _members(
            measured["values"], policy["frontier"], pool
        )
    for slot in eligible:
        r = closed[slot]
        config = r["candidate_sha256"]
        if measured is not None and config not in measured["expansion_members"]:
            comparisons[slot]["expansion"] = "dominated"
            continue
        key = r["stage_sha256"]
        branch = branches[key]
        result = comparisons[slot]
        rank = evidence.get(config, {}).get("rank")
        improves = result["relation"] == "better"
        branch["improvements"] += int(improves)
        branch["qualified_trials"] += int(rank is not None)
        if rank is not None and improves and config in seen:
            choices.append({"config_sha256": config, "rank": rank})
        # Only the latest receipt can request materialization. Confirmations
        # of an existing node update its evidence without creating another node.
        if (
            positions[slot] == len(closed)
            and config not in seen
            and available > 0
            and not summary["open_slots"]
            and (improves or available > 1)
        ):
            pending = {
                "study": slot,
                "source_stage_sha256": key,
                "card_path": r["card_path"],
                "card_sha256": r["card_sha256"],
                "candidate_sha256": config,
                "role": "improvement" if improves else "exploration",
            }
    leader = (
        ranking.choose(choices, enrollment["ranking"])["config_sha256"]
        if choices
        else enrollment["initial_parent_sha256"]
    )
    main = next((k for k, v in branches.items() if v["config_sha256"] == leader), None)
    if main is None and branches:
        main = events[0]["stage_sha256"]
    confirmation = None
    impacts = None
    if not summary["open_slots"] and available > 0:
        if adaptive(enrollment):
            groups = stability.observations(enrollment, closed)
            impacts = {
                slot: parent_comparison.repeat_impact(
                    enrollment,
                    row,
                    groups[row["candidate_sha256"]],
                    summary["best"],
                    can_expand=available > 1 and row["candidate_sha256"] not in seen,
                )
                for slot, row in comparisons.items()
                if closed[slot].get("sample")
                and row.get("intervention", "observed") == "observed"
            }
        confirmation = stability.confirmation(
            enrollment,
            {**summary, "remaining_trials": available},
            closed,
            impacts=impacts,
        )
        if policy.get("require_stable"):
            remaining = enrollment["stability"]["confirmation_trials"] - sum(
                "confirmation_of" in row for row in closed.values()
            )
            if remaining <= 0:
                confirmation = None
            elif (
                not confirmation
                and not pending
                and sensitive
                and 1 < available <= remaining + 1
            ):
                confirmation = ranking.choose(sensitive, enrollment["ranking"])["study"]
    if confirmation:
        pending = None
    return {
        "main_stage_sha256": main,
        "branches": branches,
        "comparisons": comparisons,
        **({"measured_frontier": measured} if measured is not None else {}),
        **({"repeat_impacts": impacts} if impacts is not None else {}),
        "available_trials": max(0, available),
        "confirmation": confirmation,
        **(
            {"confirmation_queue": [p["study"] for p in sensitive]}
            if policy.get("require_stable")
            else {}
        ),
        "prepare": pending,
    }


def direction(enrollment, info, stage, goal):
    """Explore a quality anchor once. Reuse measured stronger parents to save cost."""
    branch = info["branches"][stage["stage_sha256"]]
    trials = branch["trials"]
    if not goal["shortfall"]:
        return "reduce_cost"
    seed = enrollment["initial_parent_sha256"]
    if branch["config_sha256"] == seed:
        reserve = enrollment["stability"]["confirmation_trials"]
        if trials == 1 and info["available_trials"] > reserve + 1:
            return "quality_anchor"
    elif trials % 2 == 0:
        initial = enrollment["initial_assessment"].get("sample") or {}
        if initial and goal["passed"] > sum(t["resolved"] for t in initial.values()):
            return "reduce_cost"
    return "balanced"


def _proposal(decision, info):
    r = decision["receipt"]
    stage = decision["search_stage_sha256"]
    branch = info["branches"][stage]
    selected = r.get("selected")
    detail = {
        "stage_sha256": stage,
        "main": stage == info["main_stage_sha256"],
        "trials": branch["trials"],
        "last_trial": branch["last_trial"],
        "mode": r["effective_mode"],
    }
    requested = decision.get("requested_confirmation")
    if requested and not (r.get("measurement") or {}).get("confirmation_of"):
        detail["blocked_confirmation"] = requested
        detail["blocking_rules"] = [
            rule
            for rule in decision["mode"]["matched_rules"]
            if rule["mode"] in ("STOP", "MEASURE")
        ]
    if r["mode"] == "MEASURE":
        measurement = r.get("measurement") or {}
        target = measurement.get("target") or {}
        key = target.get("candidate_sha256")
        confirmation = measurement.get("confirmation_of")
        if not confirmation and any(
            key == b["config_sha256"] for b in info["branches"].values()
        ):
            return {**detail, "state": "paused", "reason": "already_expanded"}
        if (
            key
            and target.get("class_id")
            and target.get("cases")
            and not measurement.get("missing_evidence")
        ):
            optional = decision.get("mode", {}).get("deferrable_repeat")
            if optional and not confirmation and "repeat_impacts" in info:
                impact = info["repeat_impacts"].get(optional)
                detail["repeat_impact"] = impact
                if not impact or not impact["changes"]:
                    return {
                        **detail,
                        "state": "paused",
                        "reason": "no_supported_decision_change",
                    }
            return {
                **detail,
                "state": "measure",
                "candidate_sha256": key,
                "confirmation_of": confirmation,
            }
    if not selected:
        return {
            **detail,
            "state": "stopped" if r["mode"] == "STOP" else "paused",
            "reason": r.get("reason") or r["search_scope"]["status"],
            "exclusions": sorted({e["reason"] for e in r.get("excluded", [])}),
        }
    c = r["candidates"][0]
    coverage = c.get("independent_intervention") or c.get("exploration_tie", {}).get(
        "marginal_coverage", {}
    )
    cost = c.get("intervention_cost") or {}
    change = c.get("reversion") or {}
    return {
        **detail,
        "state": "available",
        "candidate_sha256": selected["config_sha256"],
        "new_first_tasks": coverage.get("new_first_tasks"),
        "added_strong_calls": cost.get("added_strong_calls"),
        **(
            {
                "search_direction": r["quality_goal"]["direction"],
                "removed_strong_calls": cost.get("removed_strong_calls"),
                "gap_tasks": (c.get("quality_opportunity") or {}).get("gap_tasks", 0),
            }
            if (r.get("quality_goal") or {}).get("direction")
            else {}
        ),
        "paired": c.get("timing_evidence") == "paired",
        "restored_fraction": change.get("ratio"),
    }


def frontier(options, fields):
    """Compare only shared evidence, never local PUCT values or a weighted sum."""
    shared = [
        (k, sign) for k, sign in fields if all(p.get(k) is not None for p in options)
    ]

    def dominates(a, b):
        deltas = [sign * (a[k] - b[k]) for k, sign in shared]
        return bool(deltas) and min(deltas) >= 0 and max(deltas) > 0

    return [a for a in options if not any(dominates(b, a) for b in options)], shared


def _choose(proposals, remaining):
    options = [p for p in proposals if p["state"] == "available"]
    choices, shared = frontier(
        options,
        [
            ("paired", 1),
            ("gap_tasks", 1),
            ("removed_strong_calls", 1),
            ("new_first_tasks", 1),
            ("added_strong_calls", -1),
            ("restored_fraction", -1),
        ],
    )
    for p in options:
        p["on_frontier"] = p in choices
    if not choices:
        return None
    if remaining == 1:
        # There is no value in unlocking descendants after the final slot.
        return max(
            choices, key=lambda p: (p["main"], *(p[k] * sign for k, sign in shared))
        )
    # Give neglected, non-dominated alternatives a turn. The order of
    # registration breaks ties, including a newly opened child's first turn.
    return min(choices, key=lambda p: p["last_trial"])


def allocate(summary, decisions):
    info = summary["parent_search"]
    proposals = [_proposal(d, info) for d in decisions]
    chosen = next((p for p in proposals if p.get("confirmation_of")), None)
    reason = "confirm_sensitive_result"
    if not chosen:
        chosen = next(
            (
                p
                for p in proposals
                if p["state"] == "measure" and "repeat_impact" not in p
            ),
            None,
        )
        reason = "repair_measurement"
    if not chosen:
        chosen = _choose(proposals, info["available_trials"])
        reason = (
            "last_trial_frontier"
            if info["available_trials"] == 1
            else "least_recent_frontier"
        )
    if not chosen:
        chosen = next((p for p in proposals if p["state"] == "measure"), None)
        reason = "repeat_sensitive_result"
    if not chosen:
        return {**summary, "status": "no_eligible_candidate", "proposals": proposals}
    selected = decisions[proposals.index(chosen)]
    receipt = selected["receipt"]
    receipt["parent_search"] = {
        "head_stage_sha256": summary["stage_sha256"],
        "available_trials": info["available_trials"],
        "completed_trials": summary["completed_trials"],
        "main_stage_sha256": info["main_stage_sha256"],
        "reason": reason,
        "proposals": proposals,
    }
    return selected
