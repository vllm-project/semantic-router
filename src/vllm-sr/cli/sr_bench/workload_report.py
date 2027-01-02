"""Paired workload evidence with explicit missingness and clustered uncertainty."""

import math
import random
import statistics
from collections import Counter, defaultdict

MIN_PAIRED_SAMPLES = 2


def _quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def _summary(results):
    summary = {"cases": len(results)}
    for role in ("baseline", "router"):
        arms = [r.get("arms", {}).get(role) for r in results]
        completed = [a for a in arms if a and a.get("status") == "completed"]
        costs = [a.get("cost_usd") for a in completed]
        latencies = [
            a["latency_s"] for a in completed if a.get("latency_s") is not None
        ]
        summary[role] = {
            "completed": len(completed),
            "failed_or_missing": len(arms) - len(completed),
            "success_rate": len(completed) / len(arms) if arms else None,
            "quality_mean": (
                statistics.mean(
                    [
                        r["quality"][role]
                        for r in results
                        if r.get("quality") and role in r["quality"]
                    ]
                )
                if any(r.get("quality") and role in r["quality"] for r in results)
                else None
            ),
            "cost_per_request_usd": (
                statistics.mean(costs)
                if costs
                and all(c is not None for c in costs)
                and len(completed) == len(arms)
                else None
            ),
            "p50_s": _quantile(latencies, 0.5),
            "p95_s": _quantile(latencies, 0.95),
            "latency_n": len(latencies),
            "ttft_p50_s": _quantile(
                [a["ttft_s"] for a in completed if a.get("ttft_s") is not None], 0.5
            ),
            "models": dict(
                Counter(
                    a.get("selected_model", a.get("model", "unknown"))
                    for a in completed
                )
            ),
        }
    quality = [r for r in results if r.get("quality") is not None]
    clusters = defaultdict(list)
    for result in quality:
        clusters[result["group"]].append(result["quality"]["delta"])
    samples = list(clusters.values())
    interval = None
    if len(samples) >= MIN_PAIRED_SAMPLES:
        rng = random.Random(917)
        means = []
        cluster_stats = [(sum(values), len(values)) for values in samples]
        for _ in range(1000):
            draw = rng.choices(cluster_stats, k=len(cluster_stats))
            means.append(sum(total for total, _ in draw) / sum(n for _, n in draw))
        interval = [_quantile(means, 0.025), _quantile(means, 0.975)]
    summary["quality"] = {
        "scored_pairs": len(quality),
        "unscored_pairs": len(results) - len(quality),
        "independent_groups": len(samples),
        "delta": (
            statistics.mean([r["quality"]["delta"] for r in quality])
            if quality
            else None
        ),
        "delta_ci95": interval,
        "wins_ties_losses": dict(
            Counter(r["quality"].get("winner", "not_pairwise") for r in quality)
        ),
    }
    base, routed = (summary[r]["cost_per_request_usd"] for r in ("baseline", "router"))
    summary["savings_fraction"] = (
        1 - routed / base
        if base is not None and base > 0 and routed is not None
        else None
    )
    return summary


def report(run):
    plan = run["plan"]
    results = []
    for job in run["jobs"]:
        result = job.get("result") or {}
        case = plan["cases"][job["ordinal"]]
        results.append(
            {
                **result,
                "event_id": case["event_id"],
                "job_status": job["status"],
                "group": result.get("group", case["event_id"]),
                "tags": case.get("tags", {}),
            }
        )
    summary = _summary(results)
    slices = defaultdict(list)
    for result in results:
        for tag, value in result["tags"].items():
            slices[f"{tag}={value}"].append(result)
    critical_slices = set(plan.get("critical_slices", []))
    missing_slices = sorted(critical_slices - slices.keys())
    by_slice = {
        label: _summary(slices[label])
        for label in sorted(slices.keys() | critical_slices)
    }
    thresholds = plan["thresholds"]
    reasons = []
    if any(job["attempt"] > 1 for job in run["jobs"]):
        reasons.append("replayed_after_interruption; inspect total attempt spending")
    if run["status"] != "completed":
        reasons.append("run_incomplete")
    if plan["split"] != "holdout":
        reasons.append("exploratory_split")
    if plan["scorer"] == "pairwise_judge" and not plan.get("judge_calibrated"):
        reasons.append("judge_not_human_calibrated")
    if plan["scorer"] == "diagnostic":
        reasons.append("no_quality_scorer")
    if (
        summary["quality"]["scored_pairs"] < thresholds["min_cases"]
        or summary["quality"]["independent_groups"] < MIN_PAIRED_SAMPLES
    ):
        reasons.append("insufficient_scored_pairs_or_groups")
    if summary["quality"]["unscored_pairs"]:
        reasons.append("missing_quality_evidence")
    if summary["savings_fraction"] is None:
        reasons.append("missing_cost_evidence")
    if summary["router"]["p95_s"] is None:
        reasons.append("missing_latency_evidence")
    interval = summary["quality"]["delta_ci95"]
    gates = {
        "quality": interval[0] >= -thresholds["quality_margin"] if interval else None,
        "cost": (
            summary["savings_fraction"] >= thresholds["min_savings"]
            if summary["savings_fraction"] is not None
            else None
        ),
        "latency": (
            summary["router"]["p95_s"] <= thresholds["max_p95_s"]
            if summary["router"]["p95_s"] is not None
            else None
        ),
    }
    regressed = [
        label
        for label, item in by_slice.items()
        if item["quality"]["delta_ci95"]
        and item["quality"]["delta_ci95"][0] < -thresholds["quality_margin"]
    ]
    sparse = [
        label
        for label, item in by_slice.items()
        if item["quality"]["scored_pairs"] < thresholds["min_cases"]
        or item["quality"]["delta_ci95"] is None
    ]
    if sparse:
        reasons.append("insufficient_slice_evidence")
    if regressed:
        gates["slices"] = False
    else:
        gates["slices"] = None if sparse else True
    # Unknown costs include failed and interrupted calls, even when a later retry succeeded.
    unknown_spend = sum(a["cost_usd"] is None for a in run["attempts"])
    if unknown_spend:
        reasons.append("unknown_attempt_spend")
    return {
        "version": "sr-workload-report-v1",
        "run_id": run["id"],
        "status": run["status"],
        "verdict": (
            "insufficient_evidence"
            if reasons
            else "pass" if all(gates.values()) else "fail"
        ),
        "limitations": reasons,
        "quality_basis": (
            "paired preference delta; requires human judge calibration"
            if plan["scorer"] == "pairwise_judge"
            else "trimmed exact-reference score delta"
        ),
        "summary": summary,
        "gates": gates,
        "thresholds": thresholds,
        "slices": by_slice,
        "missing_slices": missing_slices,
        "regressed_slices": regressed,
        "spend": {
            "known_total_usd": sum(a["cost_usd"] or 0 for a in run["attempts"]),
            "unknown_calls": unknown_spend,
            "calls": len(run["attempts"]),
            "judge_known_usd": sum(
                a["cost_usd"] or 0 for a in run["attempts"] if a["role"] == "judge"
            ),
        },
        "provenance": {
            k: plan[k]
            for k in (
                "version",
                "sha256",
                "dataset_id",
                "dataset_sha256",
                "scorer",
                "grader_version",
                "split",
                "limits",
                "targets",
            )
        },
        "cases": results,
        "statistics": {
            "estimator": "paired mean difference",
            "interval": "95% percentile cluster bootstrap, 1000 draws",
            "cluster": "session_id or full-message hash",
            "weighting": "equal weight per scored request",
            "missing": "excluded from quality; counted in coverage and prevents pass",
        },
    }
