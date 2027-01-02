"""Freeze workload inputs, targets, graders and limits before any paid dispatch."""

import copy
import math
import os
import socket
from urllib.parse import urlparse

from cli.runtime_env_names import runtime_env_name_is_allowed

from .contracts import DEFAULT_LIMITS
from .workload_contracts import digest, name
from .workload_requests import prepare_call

VERSION = "sr-workload-run-v1"
MAX_INFERENCE_CALLS = 16
MAX_REFERENCE_LENGTH = 32768
MIN_PAIRED_CASES = 2
MAX_CRITICAL_SLICES = 20
MIN_CRITICAL_SLICE_LENGTH = 3
MAX_CRITICAL_SLICE_LENGTH = 321
SCORERS = {"diagnostic", "exact_match", "pairwise_judge"}
PRICE_BUCKETS = {"input", "cached_input", "cache_write", "output"}


def _target(identity, registry, kind):
    target = copy.deepcopy(next((t for t in registry if t.get("id") == identity), None))
    if not target or target.get("kind") != kind:
        raise ValueError(f"Select a registered {kind} target")
    url = urlparse(target.get("base_url", ""))
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("Target URL must be HTTP(S) without credentials or query")
    if not isinstance(target.get("model"), str) or not target["model"]:
        raise ValueError("Target requires a model name")
    if kind == "mom" and not target.get("config_hash"):
        raise ValueError("Router target requires a frozen config_hash")
    if any(key in target for key in ("api_key", "authorization", "headers")):
        raise ValueError("Target credentials must use api_key_env")
    reference = target.get("api_key_env")
    if reference and (
        not runtime_env_name_is_allowed(reference) or not os.environ.get(reference)
    ):
        raise ValueError("Target credential reference is invalid or not configured")
    if kind == "single":
        target["expected_response_model"] = (
            target.get("expected_response_model") or target["model"]
        )
    if not isinstance(target.get("prices", {}), dict):
        raise ValueError("Target prices must map model IDs to price buckets")
    if (
        type(target.get("max_inference_calls", 1)) is not int
        or not 1 <= target.get("max_inference_calls", 1) <= MAX_INFERENCE_CALLS
    ):
        raise ValueError("max_inference_calls must be an integer between 1 and 16")
    if kind == "mom":
        target.setdefault("max_inference_calls", 1)
    for prices in target.get("prices", {}).values():
        if (
            not isinstance(prices, dict)
            or set(prices) != PRICE_BUCKETS
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
                for v in prices.values()
            )
        ):
            raise ValueError(
                "Each model price requires four nonnegative per-million-token buckets"
            )
    return target


def freeze(body, dataset, registry):
    if not isinstance(body, dict) or set(body) - {
        "name",
        "dataset_id",
        "baseline",
        "router",
        "judge",
        "scorer",
        "references",
        "split",
        "limits",
        "thresholds",
        "critical_slices",
        "judge_calibrated",
    }:
        raise ValueError("Unsupported workload plan fields")
    split = body.get("split", "all")
    if split not in {"all", "dev", "holdout"}:
        raise ValueError("split must be all, dev or holdout")

    curation = dataset.get("curation")
    if curation and split != "all" and not curation["membership"]:
        raise ValueError("This dataset has no saved development and holdout splits")

    # Older snapshots predate stored split membership. Keep their derivation.
    # Split by context/session to avoid related turns leaking between dev and holdout.
    def group(case):
        return case.get("session_id") or digest(case["request"]["messages"])

    cases = [
        c
        for c in dataset["cases"]
        if split == "all"
        or (
            curation["membership"].get(c["event_id"]) == split
            if curation
            else (int(digest(group(c))[:8], 16) % 5 == 0) == (split == "holdout")
        )
    ]
    if not cases:
        raise ValueError(
            "The selected split is empty; capture more cases or use exploratory all"
        )
    scorer = body.get("scorer", "diagnostic")
    if scorer not in SCORERS:
        raise ValueError("Unsupported workload scorer")
    references = body.get("references", (curation or {}).get("references", {}))
    if not isinstance(references, dict) or any(
        not isinstance(v, str) or len(v) > MAX_REFERENCE_LENGTH
        for v in references.values()
    ):
        raise ValueError("references must map event IDs to expected answer strings")
    if set(references) - {c["event_id"] for c in dataset["cases"]}:
        raise ValueError("References contain unknown dataset event IDs")
    if scorer == "exact_match" and any(c["event_id"] not in references for c in cases):
        raise ValueError("Exact match requires a reference for every selected case")
    if type(body.get("judge_calibrated", False)) is not bool:
        raise ValueError("judge_calibrated must be boolean")
    targets = {
        "baseline": _target(body.get("baseline"), registry, "single"),
        "router": _target(body.get("router"), registry, "mom"),
    }
    if scorer == "pairwise_judge":
        targets["judge"] = _target(body.get("judge"), registry, "single")
    overrides = body.get("limits", {})
    allowed = {
        "total_timeout_s",
        "idle_timeout_s",
        "max_output_tokens",
        "max_run_seconds",
        "max_cost_usd",
        "max_attempts",
    }
    if not isinstance(overrides, dict) or set(overrides) - allowed:
        raise ValueError("Unsupported workload limits")
    limits = {**DEFAULT_LIMITS, "max_attempts": 1, **overrides, "concurrency": 1}
    bounds = {
        "total_timeout_s": (1, 600),
        "idle_timeout_s": (1, 120),
        "max_output_tokens": (1, 32768),
        "max_run_seconds": (1, 86400),
        "max_attempts": (1, 1),
    }
    for key, (low, high) in bounds.items():
        if type(limits[key]) is not int or not low <= limits[key] <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}")
    budget = limits["max_cost_usd"]
    if budget is not None and (
        type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0
    ):
        raise ValueError("max_cost_usd must be positive or null for quality-only runs")
    if budget is not None and any(
        not t.get("prices")
        or (t["kind"] == "single" and t["expected_response_model"] not in t["prices"])
        for t in targets.values()
    ):
        raise ValueError(
            "Priced runs require model prices for every target; use a null budget for quality-only runs"
        )
    thresholds = {
        "min_cases": 20,
        "quality_margin": 0.02,
        "min_savings": 0.2,
        "max_p95_s": 10.0,
        **body.get("thresholds", {}),
    }
    if set(thresholds) != {"min_cases", "quality_margin", "min_savings", "max_p95_s"}:
        raise ValueError("Unsupported acceptance thresholds")
    if (
        type(thresholds["min_cases"]) is not int
        or thresholds["min_cases"] < MIN_PAIRED_CASES
    ):
        raise ValueError("min_cases must be an integer of at least 2")
    for key in ("quality_margin", "min_savings", "max_p95_s"):
        value = thresholds[key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key != "max_p95_s" and value > 1)
        ):
            raise ValueError("Invalid acceptance threshold")
    critical_slices = body.get("critical_slices", [])
    if (
        not isinstance(critical_slices, list)
        or len(critical_slices) > MAX_CRITICAL_SLICES
        or any(
            not isinstance(item, str)
            or not MIN_CRITICAL_SLICE_LENGTH <= len(item) <= MAX_CRITICAL_SLICE_LENGTH
            or not all(item.partition("=")[::2])
            or "\x00" in item
            for item in critical_slices
        )
    ):
        raise ValueError("Critical slices must be up to 20 tag=value entries")
    frozen = {
        "version": VERSION,
        "name": name(body.get("name", "Workload comparison")),
        "dataset_id": dataset["id"],
        "dataset_sha256": dataset["sha256"],
        "cases": cases,
        "targets": targets,
        "scorer": scorer,
        "grader_version": "workload-grader-v1",
        "judge_calibrated": body.get("judge_calibrated", False),
        "references": references,
        "split": split,
        "limits": limits,
        "thresholds": thresholds,
        "critical_slices": sorted(set(critical_slices)),
    }
    frozen["sha256"] = digest(frozen)
    return frozen


def preflight(plan):
    """Non-inference TCP checks; actual model/config evidence is checked during replay."""
    checks = []
    aggregate_reservation = None
    if plan["limits"]["max_cost_usd"] is not None:
        aggregate_reservation = 0.0
    for case in plan["cases"]:
        for role in ("baseline", "router"):
            _, _, _, reservation = prepare_call(
                plan["targets"][role],
                case["request"],
                plan["limits"],
            )
            if aggregate_reservation is not None:
                aggregate_reservation += reservation
    if "judge" in plan["targets"]:
        # The worker sends this request after both subjects. Validate its
        # frozen target overrides before either paid subject call starts.
        prepare_call(
            plan["targets"]["judge"],
            {
                "messages": [
                    {"role": "system", "content": "Evaluate two answers."},
                    {"role": "user", "content": "Compare A and B."},
                ],
                "temperature": 0,
                "max_tokens": 512,
                "response_format": {"type": "json_object"},
            },
            plan["limits"],
        )
    for role, target in plan["targets"].items():
        url = urlparse(target["base_url"])
        try:
            with socket.create_connection(
                (url.hostname, url.port or (443 if url.scheme == "https" else 80)),
                timeout=2,
            ):
                pass
            checks.append({"role": role, "reachable": True})
        except OSError:
            checks.append({"role": role, "reachable": False})
    return {
        "targets": checks,
        "ready": all(c["reachable"] for c in checks),
        "case_count": len(plan["cases"]),
        "model_calls_per_attempt": len(plan["cases"]) * len(plan["targets"]),
        "inference_started": False,
        "subject_reservations_usd": aggregate_reservation,
        "notice": "Connectivity only; model availability and router config are verified on replay. Budgets use estimates and provider usage, not provider-enforced spending caps.",
    }
