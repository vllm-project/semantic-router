"""Freeze a comparable, ordered policy score for a whole development cohort."""

from recipe_lab.core.loop_evidence import check, is_number
from recipe_lab.search import objectives

TIME = ("seconds", objectives.PENALIZED_TIME)
RESOURCES = ("amount", "strong_requests", "requests")


def resolve(protocol, baselines):
    """Only required, absolute candidate values can be compared across trials."""
    goals = [b["objective"] for b in baselines.values()]
    groups = {
        tuple(rule.get("models", [baseline.get("strong_model")]))
        for baseline in baselines.values()
        for rule in objectives.rules(baseline["objective"])
        if rule["metric"] == "strong_requests"
    }
    check(len(groups) <= 1, "strong_requests must use the same models across baselines")
    required = [
        rule
        for goal in goals
        for group in ("guards", "improve_all", "improve_any")
        if group != "improve_any" or len(goal.get(group, ())) == 1
        for rule in goal.get(group, ())
    ]
    available = {rule["metric"] for rule in required}
    penalties = {
        rule.get("failure_seconds")
        for goal in goals
        for rule in objectives.rules(goal)
        if rule["metric"] == objectives.PENALIZED_TIME
    }
    if "ranking" not in protocol and not penalties:
        return None  # Preserve the policy and preflight hashes of older studies.
    check(len(penalties) <= 1, "use one failure budget across objectives")
    default = [objectives.QUALITY]
    if objectives.SUBMITTED in available:
        default.append(objectives.SUBMITTED)
    default.append(objectives.PENALIZED_TIME)
    default.extend(metric for metric in RESOURCES if metric in available)
    spec = protocol.get("ranking", {"priorities": default})
    check(
        isinstance(spec, dict)
        and set(spec) <= {"priorities", "time_tolerance_seconds"},
        "invalid ranking fields",
    )
    order = spec.get("priorities")
    allowed = {objectives.QUALITY, "seconds"} | (
        available & {objectives.SUBMITTED, objectives.PENALIZED_TIME, *RESOURCES}
    )
    check(
        isinstance(order, list)
        and order
        and all(isinstance(m, str) and m in allowed for m in order)
        and len(set(order)) == len(order),
        "ranking priorities must be distinct comparable metrics with required evidence",
    )
    check(
        not penalties or "seconds" not in order,
        "use penalized_seconds for ranking and keep seconds as a delivery constraint",
    )
    if "amount" in order:
        check(
            len({r["currency"] for r in required if r["metric"] == "amount"}) == 1,
            "ranking requires a single currency",
        )
    tolerance = spec.get("time_tolerance_seconds", 0)
    check(
        is_number(tolerance)
        and tolerance >= 0
        and (not tolerance or any(m in TIME for m in order[:-1])),
        "ranking time tolerance requires a time priority followed by a tie-breaker",
    )
    return {"priorities": order, "time_tolerance_seconds": tolerance}


def choose(contenders, policy):
    """Compare to the best remaining time, avoiding chained pairwise ties."""
    for index, metric in enumerate(policy["priorities"]):
        tolerance = policy["time_tolerance_seconds"] if metric in TIME else 0
        best = max(row["rank"][index] for row in contenders)
        contenders = [
            row for row in contenders if row["rank"][index] >= best - tolerance
        ]
    return max(contenders, key=lambda row: row["rank"])
