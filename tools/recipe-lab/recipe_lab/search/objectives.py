"""Paired delivery objectives shared by development feedback and independent holdout."""

import math

from recipe_lab.core.loop_evidence import check, is_number
from recipe_lab.evidence import execution_usage, transport_review

QUALITY = "resolved"
SUBMITTED = "submitted"
MAXIMIZE = (QUALITY, SUBMITTED)
PAIRED_LOSSES = {"lost_passes": "strict", "lost_submissions": SUBMITTED}
JOINT_TIME = "joint_success_seconds"
PENALIZED_TIME = "penalized_seconds"
METRICS = {
    QUALITY,
    JOINT_TIME,
    PENALIZED_TIME,
    SUBMITTED,
    *PAIRED_LOSSES,
    "seconds",
    "requests",
    "strong_requests",
    "amount",
}
DEFAULT_OBJECTIVE = "preserve_guards_improve_delivery_or_time"
BUILTINS = {
    DEFAULT_OBJECTIVE: {
        "guards": [{"metric": "lost_passes"}],
        "improve_any": [{"metric": QUALITY}, {"metric": JOINT_TIME}],
    },
    "preserve_quality_reduce_strong_usage": {
        "guards": [{"metric": "lost_passes"}, {"metric": "seconds"}],
        "improve_any": [{"metric": "strong_requests"}],
    },
}


def objective(name, definitions, *, guards_only=False):
    check(isinstance(name, str) and name in definitions, "unknown baseline objective")
    spec = definitions[name]
    check(
        isinstance(spec, dict)
        and "guards" in spec
        and set(spec) <= {"guards", "improve_any", "improve_all"}
        and (guards_only or "improve_any" in spec or "improve_all" in spec),
        "declare objective guards and improve_any or improve_all",
    )
    result = {"id": name}
    for key in ("guards", "improve_any", "improve_all"):
        if key not in spec:
            continue
        margin = "tolerance" if key == "guards" else "min_improvement"
        rules = spec[key]
        check(
            isinstance(rules, list) and (rules or key == "guards"),
            "objective needs at least one improvement metric",
        )
        seen = set()
        result[key] = []
        for rule in rules:
            check(
                isinstance(rule, dict)
                and isinstance(rule.get("metric"), str)
                and rule["metric"] in METRICS,
                "unknown objective metric",
            )
            metric = rule["metric"]
            check(
                metric not in seen
                and set(rule)
                <= {"metric", margin, "currency", "scale", "failure_seconds", "models"},
                "duplicate metric or unknown objective option",
            )
            normalized = dict(rule)
            if "models" in rule:
                names = rule["models"]
                check(
                    metric == "strong_requests"
                    and isinstance(names, list)
                    and names
                    and all(isinstance(v, str) and v and v.strip() == v for v in names)
                    and len(names) == len(set(names)),
                    "strong_requests models must be distinct nonempty names",
                )
                normalized["models"] = sorted(names)
            if "failure_seconds" in rule:
                check(
                    metric == PENALIZED_TIME
                    and is_number(rule["failure_seconds"])
                    and rule["failure_seconds"] > 0,
                    "failure_seconds requires penalized_seconds and a positive duration",
                )
            check(
                rule.get("scale", "absolute") in ("absolute", "relative"),
                "metric scale must be absolute or relative",
            )
            check(
                metric not in PAIRED_LOSSES or rule.get("scale") != "relative",
                f"{metric} has no relative reference; use an absolute guard",
            )
            seen.add(metric)
            bound = rule.get(margin, 0)
            check(
                is_number(bound) and bound >= 0,
                "metric tolerance or improvement must be finite and nonnegative",
            )
            if metric == "amount":
                currency = rule.get("currency")
                check(
                    isinstance(currency, str)
                    and currency.strip() == currency
                    and currency,
                    "amount requires a currency",
                )
            else:
                check("currency" not in rule, "currency is only applicable to amount")
            check(
                metric not in PAIRED_LOSSES or key == "guards",
                f"{metric} is a paired guard",
            )
            result[key].append({**normalized, margin: bound})
    return result


def rules(goal):
    for group in ("guards", "improve_all", "improve_any"):
        yield from goal.get(group, ())


def time_budget(controls):
    """Extract only the frozen agent deadline, never the verifier timeout."""
    case = controls.get("case", {})
    for source, key in (
        (case, "author_agent_timeout_s"),
        (case, "timeout_seconds"),
        (controls, "timeout_seconds"),
    ):
        if isinstance(source, dict) and key in source:
            return {"timeout_seconds": source[key]}
    return {}


def _penalized(reference, candidate, left, right, fallback):
    # Each valid pair uses the same ex ante budget. A retryable infrastructure
    # error consumes real time in addition to, not instead of, the final grade.
    budgets = {}
    for key, row in left.items():
        a = row.get("timeout_seconds", fallback)
        b = right[key].get("timeout_seconds", fallback)
        if not (is_number(a) and is_number(b) and a == b and a > 0):
            return None, None
        budgets[key] = a
    return tuple(
        math.fsum(
            (
                budgets[a["task"], a["repeat"]]
                if a.get("strict") is False
                else a["seconds"]
            )
            for a in attempts
        )
        for attempts in (reference, candidate)
    )


def _values(reference, candidate, left, right, rule, strong):
    metric = rule["metric"]
    if metric == PENALIZED_TIME:
        return _penalized(
            reference, candidate, left, right, rule.get("failure_seconds")
        )
    if metric in (SUBMITTED, "lost_submissions"):
        for rows in (left, right):
            for row in rows.values():
                if type(row.get(SUBMITTED)) is not bool or (
                    row["strict"] and not row[SUBMITTED]
                ):
                    return None, None
        if metric == SUBMITTED:
            return tuple(
                sum(r[SUBMITTED] for r in rows.values()) for rows in (left, right)
            )
    if metric in PAIRED_LOSSES:
        field = PAIRED_LOSSES[metric]
        return 0, sum(row[field] and not right[k][field] for k, row in left.items())
    if metric == QUALITY:
        return sum(r["strict"] for r in left.values()), sum(
            r["strict"] for r in right.values()
        )
    if metric == JOINT_TIME:
        pairs = [k for k in left if left[k]["strict"] and right[k]["strict"]]
        return tuple(
            math.fsum(rows[k]["seconds"] for k in pairs) if pairs else None
            for rows in (left, right)
        )

    def value(attempts):
        if metric == "seconds":
            return math.fsum(a["seconds"] for a in attempts)
        stats = execution_usage.summarize(attempts)
        if metric == "strong_requests":
            if stats["requests"] is None or "(unknown)" in stats["by_model"]:
                return None
            return sum(
                stats["by_model"].get(model, {}).get("observed_requests", 0)
                for model in rule.get("models", [strong])
            )
        if metric == "amount" and stats["currency"] != rule["currency"]:
            return None
        return stats[metric]

    return value(reference), value(candidate)


def assess(
    goal, reference, candidate, strong, *, same_policy=False, fixed_baseline=None
):
    """Compare identical task-repeat cells, including invalid attempts in resource metrics."""

    def cells(rows):
        valid = [r for r in rows if type(r.get("strict")) is bool]
        return {(r["task"], r["repeat"]): r for r in valid}

    left, right = cells(reference), cells(candidate)
    for rows, unique in ((reference, left), (candidate, right)):
        if len(unique) != sum(type(r.get("strict")) is bool for r in rows):
            return {
                "status": "insufficient_evidence",
                "reason": "duplicate valid task-repeat cells",
            }
    if not left or left.keys() != right.keys():
        return {
            "status": "insufficient_evidence",
            "reason": "incomplete paired task-repeat cells",
        }
    keys = set(left)
    if any(
        (row["task"], row["repeat"]) not in keys for row in (*reference, *candidate)
    ):
        return {
            "status": "insufficient_evidence",
            "reason": "attempts without a paired valid result",
        }
    if fixed_baseline is not None and "transport_review" in fixed_baseline:
        comparable = transport_review.matches(fixed_baseline, reference, candidate)
    else:
        comparable = all(
            left[k].get("controls_sha256") == right[k].get("controls_sha256")
            for k in keys
        )
    if not comparable:
        return {
            "status": "insufficient_evidence",
            "reason": "different task or execution controls",
        }
    result = assess_values(
        goal,
        len(keys),
        lambda rule: _values(reference, candidate, left, right, rule, strong),
        same_policy=same_policy,
    )
    if any(
        rule["metric"] in (SUBMITTED, "lost_submissions")
        and rule["candidate"] is not None
        for rule in rules(result)
    ):
        result["submission_changes"] = {
            "lost": sum(left[k][SUBMITTED] and not right[k][SUBMITTED] for k in keys),
            "recovered": sum(
                right[k][SUBMITTED] and not left[k][SUBMITTED] for k in keys
            ),
        }
    return result


def assess_values(goal, cells, read, *, same_policy=False):
    """Apply the same acceptance margins to a single run or task-balanced estimates."""
    result = {"objective": goal["id"], "paired_cells": cells}
    for kind in ("guards", "improve_any", "improve_all"):
        if kind not in goal:
            continue
        outcomes = []
        for rule in goal[kind]:
            metric = rule["metric"]
            a, b = read(rule)
            gain = passed = None
            if a is not None and b is not None:
                gain = b - a if metric in MAXIMIZE else a - b
                factor = abs(a) if rule.get("scale") == "relative" else 1
                passed = (
                    gain >= -rule["tolerance"] * factor
                    if kind == "guards"
                    else gain > 0 and gain >= rule["min_improvement"] * factor
                )
            outcomes.append(
                {**rule, "reference": a, "candidate": b, "gain": gain, "passed": passed}
            )
        result[kind] = outcomes
    required = [
        r["passed"] for r in (*result["guards"], *result.get("improve_all", []))
    ]
    alternatives = [r["passed"] for r in result.get("improve_any", [])]
    if same_policy:
        result.update(status="not_met", reason="same_policy")
    elif False in required or (alternatives and all(v is False for v in alternatives)):
        result["status"] = "not_met"
    elif None in required or (alternatives and True not in alternatives):
        result["status"] = "insufficient_evidence"
    else:
        result["status"] = "met"
    return result


def acceptance(results):
    statuses = {item["status"] for item in results.values()}
    if "insufficient_evidence" in statuses:
        return "insufficient_evidence"
    return "met" if statuses == {"met"} else "not_met"


def rank(attempts, feedback=None, policy=None):
    """Use a common cohort and denominator for every contender, including the seed."""
    values = {
        QUALITY: sum(a.get("strict") is True for a in attempts),
        "seconds": -math.fsum(a["seconds"] for a in attempts),
    }
    if policy:
        return rank_values(values, feedback, policy)
    # A joint-success subset changes per comparison and cannot rank policies.
    # Use absolute total time instead. Only mandatory metrics have comparable
    # values across all qualified candidates.
    order = []
    for comparison in (feedback or {}).values():
        alternatives = comparison.get("improve_any", ())
        required = comparison.get("improve_all", ())
        for rule in (*required, *(alternatives if len(alternatives) == 1 else ())):
            metric = rule["metric"]
            if metric == JOINT_TIME:
                metric = "seconds"
            if metric not in values:
                values[metric] = (
                    rule["candidate"] if metric in MAXIMIZE else -rule["candidate"]
                )
            order.append(metric)
    # Keep ties stable even when a JSON writer reorders baseline identifiers.
    order = [
        key
        for key in (*MAXIMIZE, "seconds", "amount", "strong_requests", "requests")
        if key in order
    ]
    return [values[key] for key in dict.fromkeys([*order, QUALITY, "seconds"])]


def rank_values(values, feedback, policy):
    priorities = policy["priorities"]
    for comparison in feedback.values():
        for rule in rules(comparison):
            metric = rule["metric"]
            if metric not in priorities or rule["candidate"] is None:
                continue
            score = rule["candidate"] if metric in MAXIMIZE else -rule["candidate"]
            check(
                values.setdefault(metric, score) == score,
                "inconsistent candidate values across baseline objectives",
            )
    check(set(priorities) <= values.keys(), "missing candidate ranking evidence")
    return [values[m] for m in priorities]


def reward(feedback):
    """Bound credit by the weakest required baseline, using the declared gains."""

    def gain(rule):
        if not rule["passed"]:
            return 0.0
        if rule["metric"] in MAXIMIZE:
            return 1.0
        return min(1.0, rule["gain"] / rule["reference"]) if rule["reference"] else 0.0

    gains = []
    for comparison in feedback.values():
        gains.extend(gain(r) for r in comparison.get("improve_all", []))
        if comparison.get("improve_any"):
            gains.append(max(gain(r) for r in comparison["improve_any"]))
    return min(gains, default=0.0)


def _ranked_credit(feedback, policy, mde_seconds):
    """Give credit for the first improvement against the tightest reference."""
    for metric in policy["priorities"]:
        matched = [
            rule
            for comparison in feedback.values()
            for rule in rules(comparison)
            if rule["metric"] == metric and rule["gain"] is not None
        ]
        if not matched:
            continue
        gain = min(rule["gain"] for rule in matched)
        if gain < 0:
            return 0.0
        if gain == 0:
            continue
        if metric in MAXIMIZE:
            return 1.0
        if metric in ("seconds", PENALIZED_TIME) and mde_seconds and gain < mde_seconds:
            return None
        return min(rule["gain"] / rule["reference"] for rule in matched)
    return 0.0


def development_result(feedback, *, staged, local, mde_seconds=None, policy=None):
    """Keep exploration separate from qualification for the frozen best."""
    status = acceptance(feedback)
    if status == "insufficient_evidence":
        return "defer", "incomplete declared baseline evidence", None
    step = (local or {}).get("immediate_parent", {})
    observed = step.get("intervention", {}).get("status")
    if staged and observed in ("unknown", "unobserved"):
        return "revise", f"actual routing intervention {observed}", 0.0
    progress = feedback if status == "met" else local if staged else None
    if progress and acceptance(progress) == "met" and mde_seconds:
        gains = [
            rule
            for comparison in progress.values()
            for group in ("improve_all", "improve_any")
            for rule in comparison.get(group, ())
            if rule["passed"]
        ]
        if gains and all(
            rule["metric"] in ("seconds", JOINT_TIME, PENALIZED_TIME)
            and rule["gain"] < mde_seconds
            for rule in gains
        ):
            return "revise", "paired difference within MDE", None
    if status == "met":
        if policy:
            credit = _ranked_credit(feedback, policy, mde_seconds)
            if credit is None:
                return "revise", "paired difference within MDE", None
            return "advance", "declared baseline objectives met", credit
        return "advance", "declared baseline objectives met", reward(feedback)
    if staged and local and acceptance(local) == "met":
        return "advance", "local progress only; fixed objectives not met", 0.0
    if staged and "inherited_guards" in step:
        if step["status"] == "insufficient_evidence":
            return "defer", "incomplete promotion evidence", None
        if step["guard_status"] != "met":
            return "drop", "promotion guard failed", -1.0
        return "revise", "no local improvement", 0.0
    if any(
        rule["passed"] is False
        for comparison in feedback.values()
        for rule in comparison.get("guards", ())
    ):
        return "drop", "declared baseline guard failed", -1.0
    return "revise", "declared improvement not met", 0.0
