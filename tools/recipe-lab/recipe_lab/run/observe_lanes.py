"""Cold-start C2 (lane mode): observe which template lane each case hits.

The template is a routing recipe (recipe_template). The observation config is
the recipe composed by its own composer with every model group bound to
placeholder models served by the mock backend: answers are irrelevant, only
the lane decision matters. The recipe keeps its CPU decision model, so the
lane a case takes depends only on the decision model's answers and the rules,
never on the bound placeholder, and Y2's label-agreement check is unnecessary
on this path.

- A lane is one of the recipe's decisions; one that answers itself
  (fast_response) takes no model.
- The observation config keeps Router Replay in memory with synchronous
  writes; each request's replay record carries its lane in ``decision``.
- The placeholders declare chat, tools and vision and a 256K window, so they
  meet every group's needs, as the final bindings must with real models.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Any

import yaml

from recipe_lab.authoring.recipe_template import compose_bound, render
from recipe_lab.core.contract import dataset_content_hash
from recipe_lab.run.observe_labels import labels_from_records
from recipe_lab.run.runner import RunnerEnv, probe_records

OBSERVE_SCHEMA = "recipe-lab-observe-lanes-v1"
# Entrypoint model name of the observation config, beside the recipe's own;
# the CLI exposes it, this is the default.
OBSERVE_MODEL_NAME = "vllm-sr/recipe-lab"
# x-request-id tag for the lane-observe probe (distinct from the legacy
# observe-labels prefix so a shared replay store cannot cross-join).
REQUEST_ID_PREFIX = "rl-observe-lanes-"
PLACEHOLDER_PREFIX = "rl-observe-placeholder"
PLACEHOLDER_CONTEXT_WINDOW = 262144

_HTTP_OK = 200


def lane_requirements(template: dict[str, Any], lane: str) -> dict[str, Any]:
    """What one lane's models need: the union of its steps' needs."""
    info = template["lanes"].get(lane)
    if info is None:
        return {"capabilities": (), "min_context_window": None}
    return info["requirement"]


def capability_satisfied(requirement: dict[str, Any], capabilities: Any) -> bool:
    """True when one model's declared ModelCapabilities meet a requirement."""
    for name in requirement.get("capabilities") or ():
        if not getattr(capabilities, name, False):
            return False
    window = requirement.get("min_context_window")
    return not (
        window is not None
        and (
            capabilities.context_window is None or capabilities.context_window < window
        )
    )


def placeholder_models(count: int, backend_endpoint: str) -> list[dict[str, Any]]:
    """``count`` placeholder provider models on the observation backend.

    They fill the recipe's groups while the router observes lanes; their
    answers are irrelevant.
    """
    return [
        {
            "name": f"{PLACEHOLDER_PREFIX}-{index}",
            "provider_model_id": f"{PLACEHOLDER_PREFIX}-{index}",
            "backend_refs": [
                {
                    "name": f"{PLACEHOLDER_PREFIX}-{index}-backend",
                    "endpoint": backend_endpoint,
                    "protocol": "http",
                    "provider": "vllm",
                    "weight": 1,
                }
            ],
            "context_window_size": PLACEHOLDER_CONTEXT_WINDOW,
            "max_output_tokens": 8192,
            "description": "Lane observation placeholder; answers are irrelevant.",
            "capabilities": ["chat", "text", "tools", "vision"],
            "modalities": {"input": ["text", "image"], "output": ["text"]},
        }
        for index in range(1, count + 1)
    ]


def observation_providers_config(
    *,
    placeholder_count: int,
    backend_endpoint: str,
    listener_port: int = 8899,
) -> dict[str, Any]:
    """The observation listener and placeholder models (canonical v0.5).

    The response cache stays on its memory store with no plugin mounted: a
    warm cache would swallow repeated cases before any decision fires and
    lose their lane observation. No decision model is declared: the recipe
    brings its own.
    """
    models = placeholder_models(placeholder_count, backend_endpoint)
    return {
        "version": "v0.5",
        "listeners": [
            {
                "name": "http-observe",
                "address": "0.0.0.0",
                "port": listener_port,
                "timeout": "300s",
            }
        ],
        "providers": {"defaults": {"model": models[0]["name"]}, "models": models},
        "global": {
            "stores": {"response_cache": {"backend_type": "memory"}},
            "services": {
                "router_replay": {"store_backend": "memory", "async_writes": False}
            },
        },
    }


def observation_bindings(template: dict[str, Any]) -> tuple[dict[str, list[str]], int]:
    """Placeholder bindings filling every group of the template.

    Each group takes as many distinct placeholders as it has positions, the
    same first ones for every group. Returns ``(bindings, placeholder_count)``
    so the provider config declares exactly the models the bindings name.
    """
    bindings = {
        name: [
            f"{PLACEHOLDER_PREFIX}-{index}" for index in range(1, info["positions"] + 1)
        ]
        for name, info in sorted(template["groups"].items())
    }
    count = max((info["positions"] for info in template["groups"].values()), default=0)
    return bindings, max(count, 1)


def _yaml_text(document: dict[str, Any]) -> str:
    return yaml.safe_dump(document, sort_keys=False, allow_unicode=True)


def build_observation_config(
    *,
    template: dict[str, Any],
    out_dir: str | Path,
    backend_endpoint: str,
    model_name: str = OBSERVE_MODEL_NAME,
    listener_port: int = 8899,
) -> dict[str, Any]:
    """Compose the observation config: the template with placeholders in every group.

    Writes ``providers-observe.yaml``, ``bindings-observe.yaml`` and
    ``observe-config.yaml``. The config serves the recipe under its own
    entrypoint and ``model_name``, records every request in Router Replay,
    and mounts no response cache. Returns the paths and provenance.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bindings, placeholder_count = observation_bindings(template)
    providers = observation_providers_config(
        placeholder_count=placeholder_count,
        backend_endpoint=backend_endpoint,
        listener_port=listener_port,
    )
    providers_path = out / "providers-observe.yaml"
    providers_path.write_text(_yaml_text(providers), encoding="utf-8")
    bindings_path = out / "bindings-observe.yaml"
    bindings_path.write_text(_yaml_text(bindings), encoding="utf-8")

    config = compose_bound(template, bindings, providers["providers"]["models"])
    config["listeners"] = providers["listeners"]
    global_section = config.setdefault("global", {})
    global_section.setdefault("stores", {}).update(providers["global"]["stores"])
    global_section.setdefault("services", {}).update(providers["global"]["services"])
    plugins = [
        plugin
        for plugin in global_section.get("plugins") or []
        if plugin.get("type") != "router_replay"
    ]
    global_section["plugins"] = [
        *plugins,
        {"type": "router_replay", "configuration": {"enabled": True}},
    ]
    for entrypoint in config.get("entrypoints") or []:
        if entrypoint.get("recipe") == template["recipe"] and model_name not in (
            entrypoint.get("model_names") or []
        ):
            entrypoint["model_names"] = [*entrypoint["model_names"], model_name]
            break
    cache_disabled = _strip_response_cache_plugins(config)
    config_path = out / "observe-config.yaml"
    config_path.write_text(render(template, config), encoding="utf-8")

    return {
        "config": str(config_path),
        "providers": str(providers_path),
        "bindings": str(bindings_path),
        "template_sha256": template["sha256"],
        "lanes": template["lanes"],
        "placeholder_bindings": bindings,
        "cache_disabled": cache_disabled,
    }


def _strip_response_cache_plugins(config: dict[str, Any]) -> bool:
    """Drop every response_cache plugin; True when the config carried any."""
    stripped = False
    global_plugins = ((config.get("global") or {}).get("plugins")) or []
    kept = [p for p in global_plugins if p.get("type") != "response_cache"]
    if len(kept) != len(global_plugins):
        stripped = True
        config.setdefault("global", {})["plugins"] = kept
    for recipe in config.get("recipes") or []:
        for decision in recipe.get("decisions") or []:
            plugins = decision.get("plugins") or []
            kept = [p for p in plugins if p.get("type") != "response_cache"]
            if len(kept) != len(plugins):
                stripped = True
                decision["plugins"] = kept
    return stripped


def lane_for_decision(decision: str) -> str:
    """In a template config every matched decision is the lane."""
    return (decision or "").strip()


def lane_rows_from_records(
    records: list[dict[str, Any]], cases: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Join replay records to cases by request id; the lane is the record's
    matched decision name (identity mapping, see observe_labels)."""

    rows, stats = labels_from_records(
        records, cases, label_of=lane_for_decision, request_id_prefix=REQUEST_ID_PREFIX
    )
    lanes = [
        {
            "case_id": row["case_id"],
            "lane": row["router_label"],
            "confidence": row["confidence"],
        }
        for row in rows
    ]
    return lanes, stats


def observe_lanes_split(
    *,
    env: RunnerEnv,
    config: str | Path,
    cases: list[dict[str, Any]],
    router_model: str = OBSERVE_MODEL_NAME,
    request_timeout: float = 180.0,
    trial_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Observe one case split through the observation config (C2 lane mode).

    Boots the stack once via probe_records with tagged request ids, joins
    the records to cases by request id, and summarizes the lane
    distribution. Lane coverage is computed against the FULL case count (a
    lost record is never covered).
    """
    records, statuses, timings = probe_records(
        env,
        config,
        cases,
        router_model=router_model,
        request_timeout=request_timeout,
        trial_timeout_s=trial_timeout_s,
        request_id_prefix=REQUEST_ID_PREFIX,
    )
    rows, stats = lane_rows_from_records(records, cases)
    lane_counts = dict(sorted(Counter(row["lane"] for row in rows).items()))
    summary = {
        "cases": len(cases),
        "observed": len(rows),
        "missing": stats["missing"],
        "lane_coverage": round(len(rows) / len(cases), 6) if cases else 0.0,
        "lane_counts": lane_counts,
        "non_200_requests": sum(
            1 for status in statuses.values() if status != _HTTP_OK
        ),
    }
    return {
        "rows": rows,
        "stats": stats,
        "statuses": statuses,
        "timings": timings,
        "summary": summary,
    }


def write_lanes(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Byte-stable lanes JSONL (sorted rows, sorted keys)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: row["case_id"])
    with path.open("w", encoding="utf-8") as fh:
        for row in ordered:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def write_lanes_summary(summary: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def publish_observation_snapshot(out: Path, run: Path) -> None:
    """Expose the first successful config at the original public paths."""
    names = ("providers-observe.yaml", "bindings-observe.yaml", "observe-config.yaml")
    if all((out / name).is_file() for name in names):
        return
    first = out / ".first-observation"
    if not first.is_dir():
        with tempfile.TemporaryDirectory(dir=out) as staging:
            snapshot = Path(staging) / "snapshot"
            snapshot.mkdir()
            for name in names:
                shutil.copyfile(run / name, snapshot / name)
            try:
                snapshot.rename(first)
            except OSError:
                if not first.is_dir():
                    raise
    # Concurrent successes use the same complete snapshot. A retry can
    # finish publishing any missing names without replacing existing files.
    for name in names:
        with suppress(FileExistsError):
            (out / name).hardlink_to(first / name)


def observation_config_fingerprint(path: str | Path) -> str:
    """The observation config identity for provenance (sha256 of bytes)."""
    return dataset_content_hash(path)
