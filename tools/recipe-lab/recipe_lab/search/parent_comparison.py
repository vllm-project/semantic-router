"""Assess a measured edit against its immediate parent independently of freezing."""

from recipe_lab.core.loop_evidence import check
from recipe_lab.search import objectives, ranking, stability


def resolve(spec, baselines):
    """Opt in to a separate expansion contract. Never infer a baseline by name."""
    check(
        isinstance(spec, dict)
        and set(spec)
        <= {
            "guards",
            "inherit_guards_from",
            "cost_guards",
            "frontier",
            "require_stable",
            "require_intervention",
        }
        and "guards" in spec,
        "promotion requires immediate-parent guards",
    )
    inherit = spec.get("inherit_guards_from", [])
    check(
        isinstance(inherit, list)
        and all(isinstance(k, str) and k in baselines for k in inherit)
        and len(set(inherit)) == len(inherit),
        "inherit_guards_from must name distinct declared baselines",
    )
    goal = objectives.objective(
        "promotion", {"promotion": {"guards": spec["guards"]}}, guards_only=True
    )
    result = {"guards": goal["guards"], "inherit_guards_from": inherit}
    for flag in ("require_stable", "require_intervention"):
        if flag in spec:
            check(type(spec[flag]) is bool, f"{flag} must be a boolean")
            result[flag] = spec[flag]
    if "frontier" in spec:
        fields = spec["frontier"]
        # Joint wins and losses are reference-dependent, unlike absolute costs.
        available = {objectives.QUALITY, "seconds"} | {
            rule["metric"]
            for item in baselines.values()
            for rule in objectives.rules(item["objective"])
            if rule["metric"]
            in {
                objectives.SUBMITTED,
                objectives.PENALIZED_TIME,
                "requests",
                "strong_requests",
            }
        }
        check(
            isinstance(fields, list)
            and objectives.QUALITY in fields
            and all(isinstance(k, str) and k in available for k in fields)
            and len(fields) == len(set(fields)) > 1,
            "frontier requires resolved and distinct absolute cohort metrics",
        )
        result["frontier"] = fields
    if "cost_guards" in spec:
        costs = objectives.objective(
            "cost", {"cost": {"guards": spec["cost_guards"]}}, guards_only=True
        )["guards"]
        regular = {r["metric"] for r in goal["guards"]}
        check(
            costs
            and objectives.QUALITY in regular
            and all(
                r["metric"] in {*ranking.TIME, *ranking.RESOURCES} - regular
                for r in costs
            ),
            "cost_guards require a resolved guard and distinct time or resource metrics",
        )
        result["cost_guards"] = costs
    return result


def _active(policy, rules):
    # Apply the condition once per paired cohort, never per task.
    if not policy.get("cost_guards"):
        return rules
    gain = next(r["gain"] for r in rules if r["metric"] == objectives.QUALITY)
    return rules[: len(policy["guards"])] if gain is not None and gain > 0 else rules


def _relation(policy, parent, candidate, protected_losses):
    if parent is None or candidate is None:
        return "unknown"
    if protected_losses:
        return "worse"
    if parent == candidate:
        return "tie"
    return ranking.choose(
        [{"rank": parent, "result": "worse"}, {"rank": candidate, "result": "better"}],
        policy,
    )["result"]


def local_feedback(enrollment, parent, candidate, fixed):
    """Rank a step on its own parent. Fixed guards keep their own references."""
    policy = enrollment["ranking"]
    goals = enrollment["baselines"].values()
    rules = {
        r["metric"]: r for item in goals for r in objectives.rules(item["objective"])
    }
    goal = {
        "id": "immediate_parent",
        "guards": [
            rule
            for item in goals
            if item["source"]["kind"] == "initial_parent"
            for rule in item["objective"]["guards"]
        ],
        "improve_any": [
            {**rules.get(metric, {"metric": metric}), "min_improvement": 0}
            for metric in policy["priorities"]
        ],
    }
    promotion = enrollment.get("promotion")
    if promotion:
        goal["guards"] = stability.edge_rules(promotion)
    report = objectives.assess(
        goal, parent, candidate, next(iter(goals))["strong_model"]
    )
    inherited = {key: b.get("guards", []) for key, b in fixed.items()}
    if promotion:
        inherited = {key: inherited[key] for key in promotion["inherit_guards_from"]}
        report["inherited_guards"] = inherited
        if promotion.get("cost_guards") and report.get("guards"):
            active = _active(promotion, report["guards"])
            report["cost_guards_applied"] = len(active) > len(promotion["guards"])
            report["guards"] = active
    values = report.get("improve_any", [])
    if values and all(r["gain"] is not None for r in values):

        def rank(side):
            return [
                r[side] if r["metric"] in objectives.MAXIMIZE else -r[side]
                for r in values
            ]

        relation = _relation(policy, rank("reference"), rank("candidate"), [])
        guards = [
            *report["guards"],
            *(r for group in inherited.values() for r in group),
        ]
        if promotion:
            report["guard_status"] = guard_status(guards)
        eligible = relation == "better" and all(r["passed"] for r in guards)
        report.update(relation=relation, status="met" if eligible else "not_met")
        if report.get("guard_status") == "insufficient_evidence":
            report["status"] = "insufficient_evidence"
    else:
        report["status"] = "insufficient_evidence"
    return {"immediate_parent": report}


def guard_status(guards):
    if any(r["passed"] is None for r in guards):
        return "insufficient_evidence"
    return "met" if all(r["passed"] for r in guards) else "not_met"


def _promotion_status(enrollment, parent, cells):
    """Pool absolute floors across all trials, local pairs only within this edge."""
    policy = enrollment["promotion"]
    guards = []
    for key in policy["inherit_guards_from"]:
        rules = enrollment["baselines"][key]["objective"]["guards"]
        guards.extend(stability.assess_guards(cells, key, rules))

    pairs = [
        [c for c in group if c.get("promotion_parent") == parent] for group in cells
    ]
    if policy["guards"]:
        if not all(pairs):
            return "insufficient_evidence"
        measured = stability.assess_guards(pairs, None, stability.edge_rules(policy))
        guards.extend(_active(policy, measured))
    return guard_status(guards)


def repeat_impact(enrollment, comparison, observations, best, *, can_expand):
    """Stress a decision with one more complete outcome like an observed one.

    Each scenario preserves the within-trial correlations between tasks, time
    and resource use. It adds no observations to the ledger or to the score.
    """
    key = comparison["candidate_sha256"]
    order = enrollment["ranking"]
    groups = list(observations.values())
    count = len(groups[0])
    if comparison["protected_losses"]:
        return {"observations": count, "changes": [], "reason": "protected_loss"}

    def improves(cells, *, fresh):
        separate = "promotion" in enrollment
        if (
            separate
            and _promotion_status(enrollment, comparison["parent_sha256"], cells)
            != "met"
        ):
            return False
        rank = stability.evaluate(
            enrollment,
            key,
            cells,
            require_qualified=False,
            require_guards=fresh and not separate,
        )
        return _relation(order, comparison["parent_rank"], rank, []) == "better"

    changes = set()
    for outcome in zip(*groups, strict=True):
        fresh = [[cell] for cell in outcome]
        pooled = [[*rows, cell] for rows, cell in zip(groups, outcome, strict=True)]
        # A new contender needs both an admissible trial and a pooled rank.
        rank = stability.evaluate(enrollment, key, pooled)
        if rank is not None and stability.evaluate(enrollment, key, fresh) is not None:
            if not comparison["qualified"]:
                changes.add("qualification")
            if best["config_sha256"] != key and (
                best.get("rank") is None
                or _relation(order, best["rank"], rank, []) == "better"
            ):
                changes.add("winner")
        # A local-only result still needs to clear the declared guards.
        if (
            can_expand
            and (
                comparison["relation"] in ("worse", "tie")
                or comparison.get("promotion_guards") == "not_met"
            )
            and improves(fresh, fresh=True)
            and improves(pooled, fresh=False)
        ):
            changes.add("parent")
    return {"observations": count, "changes": sorted(changes)}


def compare(enrollment, closed, stage, slot):
    """Recompute at the current evidence cutoff, retaining rejected replications."""
    parent = stage["parent"]["config_sha256"]
    trial = closed[slot]
    candidate = trial["candidate_sha256"]
    report = {
        "parent_sha256": parent,
        "candidate_sha256": candidate,
        "relation": "unknown",
        "stable": False,
        "parent_rank": None,
        "candidate_rank": None,
        "omissions": {},
        "protected_losses": [],
    }
    # Prior studies can refine a measured comparison, never supply a missing arm.
    if not trial.get("sample"):
        return report
    if parent == enrollment["initial_parent_sha256"]:
        if not enrollment["initial_assessment"].get("sample"):
            return report
    elif not any(
        row["candidate_sha256"] == parent and row.get("sample")
        for row in closed.values()
    ):
        return report
    groups = stability.observations(enrollment, closed)
    tasks = sorted(enrollment["development_controls"])
    losses = [
        task
        for task in sorted(enrollment.get("protected_tasks", []))
        if any(item.get("protected_loss") for item in groups[candidate][task])
    ]

    def score(key, omit=None):
        return stability.evaluate(
            enrollment,
            key,
            [groups[key][t] for t in tasks if t != omit],
            require_qualified=False,
        )

    order = enrollment["ranking"]
    left, right = score(parent), score(candidate)
    relation = _relation(order, left, right, losses)
    report.update(
        parent_rank=left,
        candidate_rank=right,
        protected_losses=losses,
        relation=relation,
    )
    if "promotion" in enrollment:
        report["promotion_guards"] = _promotion_status(
            enrollment, parent, [groups[candidate][t] for t in tasks]
        )
    if relation != "unknown" and len(tasks) > 1:
        report["omissions"] = {
            task: _relation(
                order, score(parent, task), score(candidate, task), set(losses) - {task}
            )
            for task in tasks
        }
        report["stable"] = set(report["omissions"].values()) == {relation}
        if (
            enrollment.get("promotion", {}).get("require_stable")
            and relation == "better"
        ):
            # Losing the sole extra success can reactivate the cost guards
            # even if the ranking still favors the candidate on another metric.
            report["guard_omissions"] = [
                omit
                for omit in tasks
                if _promotion_status(
                    enrollment,
                    parent,
                    [groups[candidate][t] for t in tasks if t != omit],
                )
                != "met"
            ]
            report["stable"] = report["stable"] and not report["guard_omissions"]
    return report
