"""IntentSpec for one project RSI campaign."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from cli.rsi.paths import freeze_intent_paths
from cli.rsi.planes import normalize_layer, plane_for_layer
from cli.sr_bench.preparations import PROFILES

BACKENDS = ("local", "native", "fixture")
PROPOSERS = ("workspace", "command")

DEFAULT_INTENT = {
    "name": "default",
    "layer": "system",
    "backend": "native",
    "proposer": "workspace",
    "objective": {
        "metric": "latency_p50_s",
        "direction": "minimize",
    },
    "budget": {"rounds": 8},
    "measure": {"profile": "quick"},
    "constraints": {},
    "paths": {
        "source_root": ".",
        "config": "config.yaml",
    },
}


def write_intent(path: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = freeze_intent_paths(
        validate_intent(_merge(DEFAULT_INTENT, overrides or {}))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return payload


def load_intent(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("intent must be a YAML object")
    return validate_intent(_merge(DEFAULT_INTENT, payload))


def validate_intent(payload: dict[str, Any]) -> dict[str, Any]:
    payload["layer"] = normalize_layer(str(payload.get("layer") or "system"))
    payload["plane"] = plane_for_layer(payload["layer"])
    backend = str(payload.get("backend") or "native").strip().lower()
    if backend not in BACKENDS:
        raise ValueError("backend must be local, native, or fixture")
    payload["backend"] = backend
    proposer = str(payload.get("proposer") or "workspace").strip().lower()
    if proposer not in PROPOSERS:
        raise ValueError("intent.proposer must be workspace or command")
    payload["proposer"] = proposer
    objective = payload.get("objective") or {}
    if (
        not isinstance(objective, dict)
        or not str(objective.get("metric") or "").strip()
    ):
        raise ValueError("intent.objective.metric is required")
    direction = str(objective.get("direction") or "minimize")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("intent.objective.direction must be minimize or maximize")
    kept_objective = {
        "metric": str(objective["metric"]),
        "direction": direction,
    }
    for key in (
        "min_improvement_pct",
        "min_improvement_pp",
        "accuracy_slack_pp",
        "latency_slack_pct",
    ):
        if objective.get(key) is not None:
            kept_objective[key] = _optional_nonneg(objective.get(key), key)
    if objective.get("pareto") is not None:
        if not isinstance(objective.get("pareto"), bool):
            raise ValueError("intent.objective.pareto must be a boolean")
        kept_objective["pareto"] = objective["pareto"]
    payload["objective"] = kept_objective
    measure = payload.get("measure") or {}
    if not isinstance(measure, dict):
        raise ValueError("intent.measure must be a mapping")
    profile = str(measure.get("profile") or "quick").strip().lower()
    if profile not in PROFILES:
        raise ValueError("intent.measure.profile must be smoke, quick, or standard")
    manifest = str(measure.get("manifest") or "").strip()
    if backend != "fixture" and not manifest:
        raise ValueError(
            "native and local RSI campaigns require measure.manifest from "
            "`vllm-sr benchmark plan`"
        )
    payload["measure"] = {"profile": profile, "manifest": manifest}
    budget = payload.get("budget") or {}
    rounds = int((budget.get("rounds") if isinstance(budget, dict) else 0) or 8)
    if rounds <= 0:
        raise ValueError("intent.budget.rounds must be a positive integer")
    payload["budget"] = {"rounds": rounds}
    payload["constraints"] = _constraints(payload.get("constraints") or {})
    paths = payload.get("paths") or {}
    if not isinstance(paths, dict):
        raise ValueError("intent.paths must be a mapping")
    payload["paths"] = paths
    return payload


def _constraints(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("intent.constraints must be a mapping")
    quality = payload.get("quality") or {}
    reliability = payload.get("reliability") or {}
    if not isinstance(quality, dict) or not isinstance(reliability, dict):
        raise ValueError("intent.constraints.quality and reliability must be mappings")
    constraints: dict[str, Any] = {}
    min_accuracy = _optional_ratio(quality.get("min_accuracy"), "min_accuracy")
    max_error_rate = _optional_ratio(
        reliability.get("max_error_rate"), "max_error_rate"
    )
    if min_accuracy is not None:
        constraints["quality"] = {"min_accuracy": min_accuracy}
    if max_error_rate is not None:
        constraints["reliability"] = {"max_error_rate": max_error_rate}
    change = payload.get("change") or {}
    if change:
        if not isinstance(change, dict):
            raise ValueError("intent.constraints.change must be a mapping")
        kept_change: dict[str, Any] = {}
        if change.get("min_changed_lines") is not None:
            lines = int(change["min_changed_lines"])
            if lines < 0:
                raise ValueError("min_changed_lines must be >= 0")
            kept_change["min_changed_lines"] = lines
        if change.get("min_core_packages") is not None:
            packages = int(change["min_core_packages"])
            if packages < 0:
                raise ValueError("min_core_packages must be >= 0")
            kept_change["min_core_packages"] = packages
        prefixes = change.get("core_prefixes")
        if prefixes is not None:
            if not isinstance(prefixes, list) or not all(
                isinstance(item, str) and item.strip() for item in prefixes
            ):
                raise ValueError("core_prefixes must be a list of path prefixes")
            kept_change["core_prefixes"] = [item.strip() for item in prefixes]
        if kept_change:
            constraints["change"] = kept_change
    return constraints


def _optional_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"intent.objective {name} must be a number")
    number = float(value)
    if number < 0:
        raise ValueError(f"intent.objective {name} must be >= 0")
    return number


def _optional_ratio(value: Any, name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"intent.constraints {name} must be a number")
    number = float(value)
    if number < 0 or number > 1:
        raise ValueError(f"intent.constraints {name} must be between 0 and 1")
    return number


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged
