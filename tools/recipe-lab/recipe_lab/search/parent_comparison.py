"""Assess a measured edit against its immediate parent independently of freezing."""

from recipe_lab.search import objectives, ranking, stability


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
    report = objectives.assess(
        goal, parent, candidate, next(iter(goals))["strong_model"]
    )
    values = report.get("improve_any", [])
    if values and all(r["gain"] is not None for r in values):

        def rank(side):
            return [
                r[side] if r["metric"] == objectives.QUALITY else -r[side]
                for r in values
            ]

        relation = _relation(policy, rank("reference"), rank("candidate"), [])
        guards = [
            *report["guards"],
            *(r for b in fixed.values() for r in b.get("guards", [])),
        ]
        eligible = relation == "better" and all(r["passed"] for r in guards)
        report.update(relation=relation, status="met" if eligible else "not_met")
    else:
        report["status"] = "insufficient_evidence"
    return {"immediate_parent": report}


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
    if relation != "unknown" and len(tasks) > 1:
        report["omissions"] = {
            task: _relation(
                order, score(parent, task), score(candidate, task), set(losses) - {task}
            )
            for task in tasks
        }
        report["stable"] = set(report["omissions"].values()) == {relation}
    return report
