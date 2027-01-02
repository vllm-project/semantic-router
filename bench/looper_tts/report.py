"""Offline paired reports derived solely from validated v1 evidence."""

from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
from statistics import mean

from .paired import compare, percentile
from .records import validate_records
from .validation import digest, number, require, string

DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 0


def _sum_known(values):
    return None if None in values else sum(values)


def _decimal(value):
    # Preserve decimal units through differences and resampling. Converting
    # individual observations to binary floats can turn equal aggregate spend
    # into a tiny positive denominator for incremental quality.
    return None if value is None else Decimal(str(value))


def _estimated_usd(calls, models):
    charges = Decimal(0)
    for call in calls:
        pricing = models[call["model_id"]]["pricing"]
        for tokens, rate in (
            ("prompt_tokens", "input_per_million"),
            ("completion_tokens", "output_per_million"),
        ):
            count, price = call["usage"][tokens], pricing[rate]
            if count is None or price is None:
                return None
            charges += count * _decimal(price)
    estimate = charges / 1_000_000
    number(float(estimate), "estimated USD")
    return estimate


def _resources(calls, models, prefix):
    # v1 has no wall clock or first-token measurements. A cache hit
    # carries no original timing, and an empty ledger has no observation.
    durations = [_decimal(call["latency_ms"]) for call in calls]
    metrics = {
        prefix + "calls": len(calls),
        prefix + "estimated_usd": _estimated_usd(calls, models),
        prefix + "call_ms": _sum_known(durations) if calls else None,
    }
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        metrics[prefix + field] = _sum_known([c["usage"][field] for c in calls])
    return metrics


def _rows(plan, bundle, models):
    cells = {c["id"]: c for c in plan["matrix"]}
    calls = {c["id"]: c for c in bundle["calls"]}
    rows, counts = defaultdict(dict), defaultdict(Counter)
    for result in bundle["results"]:
        cell = cells[result["cell_id"]]
        group = (cell["budget_id"], cell["arm_id"])
        key = (result["item_id"], cell["seed"])
        ledger = [calls[ref] for ref in result["call_ids"]]
        live = [call for call in ledger if call["status"] != "cached"]
        status = result["status"]
        outcome = status
        if status == "success":
            outcome = "ungraded" if result["score"] is None else "graded"
        count = counts[group]
        count[outcome] += 1
        count["cached_calls"] += len(ledger) - len(live)
        count["error_calls"] += sum(c["status"] == "error" for c in live)
        rows[group][key] = {
            "quality": _decimal(result["score"]) if status == "success" else 0,
            **_resources(ledger, models, "full_"),
            **_resources(live, models, "live_"),
        }
    return rows, counts


def _summary(rows, counts):
    metrics = {}
    for name in next(iter(rows.values())):
        values = sorted(row[name] for row in rows.values() if row[name] is not None)
        stats = {"known": len(values), "mean": float(mean(values)) if values else None}
        if name.endswith("_ms"):
            stats.update(
                p50=percentile(values, 0.5),
                p95=percentile(values, 0.95),
                maximum=float(values[-1]) if values else None,
            )
        metrics[name] = stats
    return {
        "outcomes": {
            key: counts[key]
            for key in ("graded", "ungraded", "error", "budget_exhausted")
        },
        "cached_calls": counts["cached_calls"],
        "error_calls": counts["error_calls"],
        "metrics": metrics,
    }


def _pool(arm, models):
    # Local configuration aliases (e.g. sampling settings) can name the same model.
    return {
        (models[m]["provider"], models[m]["model"], models[m]["revision"])
        for m in arm["model_ids"]
    }


def _efficiency(reference, arm, metric, scale):
    # Quality and resource deltas must describe exactly the same pairs.
    quality, resource = [], []
    for key in sorted(reference):
        base, other = reference[key], arm[key]
        if None in (base["quality"], other["quality"], base[metric], other[metric]):
            continue
        quality.append(other["quality"] - base["quality"])
        resource.append(other[metric] - base[metric])
    cost = sum(resource)
    return {
        "pairs": len(quality),
        "quality_per_unit": float(scale * sum(quality) / cost) if cost > 0 else None,
    }


def _budget_report(budget, baseline, rows, counts, pools, seed, resamples):
    summaries, comparisons = {}, {}
    reference = rows[budget["id"], baseline]
    for arm, pool in pools.items():
        group = (budget["id"], arm)
        summaries[arm] = _summary(rows[group], counts[group])
        if arm == baseline:
            continue
        relation = "different_pools"
        if pool == pools[baseline]:
            relation = "same_model" if len(pool) == 1 else "same_mixed_pool"
        comparisons[arm] = {
            "pool_relation": relation,
            "metrics": compare(reference, rows[group], seed, resamples),
            "incremental": {
                "thousand_completion_tokens": _efficiency(
                    reference, rows[group], "full_completion_tokens", 1000
                ),
                "estimated_usd": _efficiency(
                    reference, rows[group], "full_estimated_usd", 1
                ),
                "call_second": _efficiency(
                    reference, rows[group], "full_call_ms", 1000
                ),
            },
        }
    return {
        "budget": budget,
        "planned_per_arm": len(reference),
        "arms": summaries,
        "comparisons": comparisons,
    }


def build_report(
    plan, bundle, baseline, *, seed=DEFAULT_SEED, resamples=DEFAULT_RESAMPLES
):
    """Compare each arm to one preselected arm within each frozen budget."""
    validate_records(bundle, plan)
    config = deepcopy(plan["config"])
    models = {model["id"]: model for model in config["models"]}
    pools = {arm["id"]: _pool(arm, models) for arm in config["arms"]}
    string(baseline, "baseline")
    require(baseline in pools, "unknown baseline arm")
    number(seed, "seed", integer=True)
    number(resamples, "resamples", minimum=1000, integer=True)

    rows, counts = _rows(plan, bundle, models)
    dataset = config["dataset"]
    # Top-level record order is immaterial. Retain order inside each record.
    evidence = {
        **bundle,
        **{k: sorted(bundle[k], key=lambda r: r["id"]) for k in ("calls", "results")},
    }
    return {
        "schema_version": "looper-tts.report.v1",
        "experiment_id": plan["experiment_id"],
        "evidence_kind": bundle["evidence_kind"],
        "records_sha256": digest(evidence),
        "config_sha256": plan["config_sha256"],
        "code_revision": plan["code_revision"],
        "planner_sha256": plan["planner_sha256"],
        "dataset": {"id": dataset["id"], "revision": dataset["revision"]},
        "scorer": config["scorer"],
        "models": config["models"],
        "arms": [
            {**arm, "pool_kind": "single" if len(pools[arm["id"]]) == 1 else "mixed"}
            for arm in config["arms"]
        ],
        "seeds": config["seeds"],
        "baseline_arm_id": baseline,
        "method": {
            "delta": "arm minus baseline on jointly observed item-seed pairs",
            "quality": "zero for error and budget_exhausted, unknown for ungraded",
            "resources": "full includes cached calls, live excludes them",
            "call_ms": "sum of call durations, wall time and TTFT unavailable",
            "interval": "95% paired item-cluster percentile bootstrap",
            "seed": seed,
            "resamples": resamples,
        },
        "budgets": [
            _budget_report(budget, baseline, rows, counts, pools, seed, resamples)
            for budget in config["budgets"]
        ],
    }
