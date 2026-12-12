"""Paired delivery objectives shared by development feedback and independent holdout."""

import math

from recipe_lab.core.loop_evidence import check, is_number
from recipe_lab.evidence import execution_usage

QUALITY = "resolved"
JOINT_TIME = "joint_success_seconds"
METRICS = {
    QUALITY,
    JOINT_TIME,
    "lost_passes",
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


def objective(name, definitions):
    check(isinstance(name, str) and name in definitions, "unknown baseline objective")
    spec = definitions[name]
    check(
        isinstance(spec, dict)
        and "guards" in spec
        and set(spec) <= {"guards", "improve_any", "improve_all"}
        and ("improve_any" in spec or "improve_all" in spec),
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
                and set(rule) <= {"metric", margin, "currency", "scale"},
                "duplicate metric or unknown objective option",
            )
            check(
                rule.get("scale", "absolute") in ("absolute", "relative"),
                "metric scale must be absolute or relative",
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
                metric != "lost_passes" or key == "guards",
                "lost_passes is a paired guard",
            )
            result[key].append({**rule, margin: bound})
    return result


def _values(reference, candidate, left, right, metric, strong, currency):
    if metric == "lost_passes":
        return 0, sum(
            row["strict"] and not right[k]["strict"] for k, row in left.items()
        )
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
            return stats["by_model"].get(strong, {}).get("observed_requests", 0)
        if metric == "amount" and stats["currency"] != currency:
            return None
        return stats[metric]

    return value(reference), value(candidate)


def assess(goal, reference, candidate, strong, *, same_policy=False):
    """Compare identical task-repeat cells, including invalid attempts in resource metrics."""

    def cells(rows):
        valid = [r for r in rows if type(r.get("strict")) is bool]
        return {(r["task"], r["repeat"]): r for r in valid}

    left, right = cells(reference), cells(candidate)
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
    if any(
        left[k].get("controls_sha256") != right[k].get("controls_sha256") for k in keys
    ):
        return {
            "status": "insufficient_evidence",
            "reason": "different task or execution controls",
        }
    result = {"objective": goal["id"], "paired_cells": len(keys)}
    for kind in ("guards", "improve_any", "improve_all"):
        if kind not in goal:
            continue
        outcomes = []
        for rule in goal[kind]:
            metric = rule["metric"]
            a, b = _values(
                reference, candidate, left, right, metric, strong, rule.get("currency")
            )
            gain = passed = None
            if a is not None and b is not None:
                gain = b - a if metric == QUALITY else a - b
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
