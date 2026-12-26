"""Frozen evaluation plans and adapter discovery."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from cli.routing_preview import case_request_fields

from . import VERSION
from .adapters import get_adapter, list_adapters
from .canonical import (
    canonical,
    digest,
    plan_digest,
    protocol_canonical,  # noqa: F401 - retained public import
)
from .dataset_io import (
    MAX_ROWS,
    MAX_SCAN_BYTES,
    bounded_lines,
    read_small,
    verified_lines,
)
from .experiments import validate_membership, validate_role
from .fault_contract import validate_fault_schedule_entry
from .grading import BINARY_RESULT
from .native_output import configure as configure_output_policy

MAX_PARAMETER_BYTES = 65536
MAX_REQUEST_BODY_BYTES = 8 * 1024 * 1024
MAX_INFERENCE_CALLS = 256
MAX_CONCURRENCY = 32
STATELESS = "stateless"
SESSION_AWARE = "session_aware"

BENCHMARKS = (
    (
        "mmlu-pro",
        "MMLU-Pro",
        "multiple-choice",
        "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro",
    ),
    (
        "gpqa-diamond",
        "GPQA Diamond",
        "multiple-choice",
        "https://huggingface.co/datasets/Idavidrein/gpqa",
    ),
    (
        "hle",
        "Humanity's Last Exam (text)",
        "judge",
        "https://huggingface.co/datasets/cais/hle",
    ),
    (
        "livecodebench",
        "LiveCodeBench",
        "code",
        "https://github.com/LiveCodeBench/LiveCodeBench",
    ),
    ("scicode", "SciCode", "code", "https://github.com/scicode-bench/SciCode"),
    ("terminal-bench-2.1", "Terminal-Bench 2.1", "agent", "https://www.tbench.ai/"),
    (
        "simpleqa-verified",
        "SimpleQA Verified",
        "judge",
        "https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified",
    ),
    ("arc-agi-2", "ARC-AGI-2", "grid", "https://github.com/arcprize/ARC-AGI-2"),
    ("tau3", "τ³", "agent", "https://github.com/sierra-research/tau2-bench"),
)
BENCHMARK_WEIGHTS = {
    "mmlu-pro": 0.10,
    "simpleqa-verified": 0.10,
    "gpqa-diamond": 0.15,
    "hle": 0.15,
    "arc-agi-2": 0.10,
    "livecodebench": 0.10,
    "scicode": 0.10,
    "terminal-bench-2.1": 0.10,
    "tau3": 0.10,
}

DEFAULT_LIMITS = {
    "concurrency": 1,
    "total_timeout_s": 180,
    "idle_timeout_s": 30,
    "max_output_tokens": 4096,
    "max_output_chars": 131072,
    "max_log_bytes": 8388608,
    "repetition_window": 128,
    "repetition_limit": 5,
    "max_cost_usd": 5.0,
    "max_run_seconds": 1800,
    "max_calls_per_case": 32,
    "case_timeout_s": 600,
}


def planned_cells(manifest):
    return manifest.get("execution_cells") or [
        {"case_id": case["id"], "target_id": target["id"]}
        for case in manifest["cases"]
        for target in manifest["targets"]
    ]


def compact_manifest(manifest):
    """Omit inline cases that the service re-resolves from a hash-bound dataset."""
    if not isinstance(manifest, dict) or "dataset" not in manifest:
        return manifest
    return {key: value for key, value in manifest.items() if key != "cases"}


def runtime_manifest(frozen: dict[str, Any]) -> dict[str, Any]:
    """Resolve implicit binary kinds for consumers, leaving the reviewed input intact."""
    declared = frozen.get("result_kinds", {})
    if not isinstance(declared, dict):
        raise ValueError("Frozen result kinds must be an object")
    if not declared:
        return frozen
    benchmarks = frozen.get("adapter_versions") or {
        case["benchmark"] for case in frozen["cases"]
    }
    if all(name in declared for name in benchmarks):
        return frozen
    return {
        **frozen,
        "result_kinds": dict.fromkeys(benchmarks, BINARY_RESULT) | declared,
    }


def run_request_body(manifest: dict, idempotency_key: str | None = None) -> dict:
    return {"manifest": manifest, "idempotency_key": idempotency_key}


def encode_request_body(body: dict) -> bytes:
    payload = json.dumps(body, ensure_ascii=True, allow_nan=False).encode("ascii")
    if len(payload) > MAX_REQUEST_BODY_BYTES:
        raise ValueError(
            f"JSON request body is {len(payload)} bytes, over the service's 8 MiB limit; "
            "reduce the selection or request options"
        )
    return payload


def catalog():
    return {
        "version": VERSION,
        "benchmarks": [adapter.catalog_entry() for adapter in list_adapters()],
        "profiles": [
            {"id": "smoke", "purpose": "Integration validation"},
            {"id": "quick", "purpose": "Fixed development cases"},
            {"id": "standard", "purpose": "Frozen holdout evaluation"},
        ],
        "modes": ["live", "preview"],
    }


_NO_INLINE_CASES = object()


def _jsonl_document(lines, existing=_NO_INLINE_CASES):
    if existing is not _NO_INLINE_CASES and not isinstance(existing, list):
        raise ValueError("inline cases do not match dataset")
    loaded = []
    count = 0
    for line in lines:
        if not line.strip():
            continue
        if count >= MAX_ROWS:
            raise ValueError("Dataset exceeds the supported case limit")
        row = json.loads(line)
        if existing is not _NO_INLINE_CASES:
            if count >= len(existing) or existing[count] != row:
                raise ValueError("inline cases do not match dataset")
            # Python equality conflates booleans, integers and integral floats.
            # Reuse assets only when the file's exact case digest is preserved.
            if digest(existing[count]) == digest(row):
                row = existing[count]
        loaded.append(row)
        count += 1
    if existing is not _NO_INLINE_CASES and count != len(existing):
        raise ValueError("inline cases do not match dataset")
    return loaded


def load_document(path):
    path = Path(path).expanduser().resolve()
    if path.suffix == ".jsonl":
        return _jsonl_document(bounded_lines(path))
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text())
    return json.loads(path.read_text())


def _finite_positive(value, name, upper=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    if upper and value > upper:
        raise ValueError(f"{name} must be at most {upper}")


GENERATION_FIELDS = {
    "n",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "length_penalty",
    "stop",
    "seed",
    "max_tokens",
    "min_tokens",
    "reasoning_effort",
    "chat_template_kwargs",
    "ignore_eos",
    "skip_special_tokens",
    "spaces_between_special_tokens",
}


def validate_request_params(params, limits, label="request_params"):
    if not isinstance(params, dict) or set(params) - GENERATION_FIELDS:
        raise ValueError(f"{label} contains unsupported generation fields")
    try:
        serialized = json.dumps(params, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must contain finite JSON values") from exc
    if len(serialized.encode()) > MAX_PARAMETER_BYTES:
        raise ValueError(f"{label} exceeds the frozen parameter size limit")
    if "n" in params and (isinstance(params["n"], bool) or params["n"] != 1):
        raise ValueError(
            f"{label}.n must be exactly 1; generation multiplicity is fixed"
        )
    for name in ("max_tokens", "min_tokens", "top_k", "seed", "n"):
        if name in params and (
            isinstance(params[name], bool) or not isinstance(params[name], int)
        ):
            raise ValueError(f"{label}.{name} must be an integer")
    if (
        "max_tokens" in params
        and not 1 <= params["max_tokens"] <= limits["max_output_tokens"]
    ):
        raise ValueError(f"{label}.max_tokens exceeds the output token cap")
    if "min_tokens" in params and not 0 <= params["min_tokens"] <= params.get(
        "max_tokens", limits["max_output_tokens"]
    ):
        raise ValueError(f"{label}.min_tokens exceeds max_tokens")
    if "top_k" in params and params["top_k"] != -1 and params["top_k"] < 1:
        raise ValueError(f"{label}.top_k must be -1 or positive")
    for name, low, high in (
        ("temperature", 0, 2),
        ("top_p", 0, 1),
        ("min_p", 0, 1),
        ("presence_penalty", -2, 2),
        ("frequency_penalty", -2, 2),
    ):
        if name in params and (
            isinstance(params[name], bool)
            or not isinstance(params[name], (int, float))
            or not low <= params[name] <= high
        ):
            raise ValueError(f"{label}.{name} is outside its valid range")
    for name in ("repetition_penalty", "length_penalty"):
        if name in params:
            _finite_positive(params[name], f"{label}.{name}")
    if "reasoning_effort" in params and params["reasoning_effort"] not in {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }:
        raise ValueError(f"{label}.reasoning_effort is unsupported")
    if "chat_template_kwargs" in params and not isinstance(
        params["chat_template_kwargs"], dict
    ):
        raise ValueError(f"{label}.chat_template_kwargs must be an object")
    if "stop" in params and not (
        isinstance(params["stop"], str)
        or (
            isinstance(params["stop"], list)
            and all(isinstance(item, str) for item in params["stop"])
        )
    ):
        raise ValueError(f"{label}.stop must be text or a list of text")
    for name in ("ignore_eos", "skip_special_tokens", "spaces_between_special_tokens"):
        if name in params and not isinstance(params[name], bool):
            raise ValueError(f"{label}.{name} must be boolean")


def resolve_dataset(manifest):
    """Resolve the hash-bound case source before applying benchmark policy."""
    m = dict(manifest)
    if "dataset" in m:
        ds = m["dataset"]
        if not isinstance(ds, dict) or not ds.get("path") or not ds.get("sha256"):
            raise ValueError("dataset requires path and sha256")
        path = Path(ds["path"]).expanduser().absolute()
        if path.suffix == ".jsonl":
            loaded = _jsonl_document(
                verified_lines(path, ds["sha256"]),
                m.get("cases", _NO_INLINE_CASES),
            )
        else:
            # Non-JSONL imports retain their document contract. Prepared sources
            # use JSONL so their raw text and parsed records never coexist in full.
            content = read_small(path, MAX_SCAN_BYTES)
            if hashlib.sha256(content).hexdigest() != ds["sha256"]:
                raise ValueError("dataset SHA256 mismatch")
            document = (
                yaml.safe_load(content)
                if path.suffix in {".yaml", ".yml"}
                else json.loads(content)
            )
            loaded = document if isinstance(document, list) else document.get("cases")
            if "cases" in m and m["cases"] != loaded:
                raise ValueError("inline cases do not match dataset")
        m["cases"] = loaded
        prepared_provenance_found = False
        metadata_path = path.parent / "manifest.json"
        if metadata_path.is_file() and metadata_path != path:
            metadata = json.loads(read_small(metadata_path, 2 * 1024 * 1024))
            if metadata.get("sha256") == ds["sha256"]:
                from .preparation import (  # noqa: PLC0415
                    validate_cases,
                    validate_manifest,
                )

                validate_manifest(metadata)
                if "preparation" in metadata or "preparation" in ds:
                    for key in ds.keys() - {"path", "sha256"}:
                        if key not in metadata or canonical(ds[key]) != canonical(
                            metadata[key]
                        ):
                            raise ValueError(
                                "Prepared dataset provenance cannot be overridden"
                            )
                    validate_cases(metadata, loaded)
                    prepared_provenance_found = True
                if metadata.get("profile") != m.get("profile", "quick"):
                    raise ValueError(
                        "Prepared dataset profile differs from requested run profile"
                    )
                if metadata.get("seed") != m.get("seed", 20260918):
                    raise ValueError(
                        "Prepared dataset seed differs from requested run seed"
                    )
                m["dataset"] = {**metadata, **ds}
        if (
            "preparation" in ds
            or ds.get("selection") == "stratified-hash-provenance-v1"
        ) and not prepared_provenance_found:
            raise ValueError(
                "Preparation provenance requires its verified prepared manifest"
            )

    return m


def plan(manifest, *, policy=None):
    """Verify datasets once, apply trusted service policy, then freeze the plan."""
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    if "runner_provenance" in manifest:
        raise ValueError(
            "Runner provenance is captured by the service, not the manifest"
        )
    m = copy.deepcopy(manifest)
    if m.get("version") != VERSION:
        raise ValueError(f"version must be {VERSION}")
    if m.get("mode", "live") not in {"live", "preview"}:
        raise ValueError("mode must be live or preview; replay is not live evidence")
    m.setdefault("mode", "live")
    m.setdefault("profile", "quick")
    m.setdefault("seed", 20260918)
    if isinstance(m["seed"], bool) or not isinstance(m["seed"], int):
        raise ValueError("seed must be an integer")
    m.setdefault("name", "sr-bench")
    if "experiment" in m:
        m["experiment"] = validate_membership(m["experiment"])
    m.setdefault("cost_policy", "require_priced")
    if m["cost_policy"] not in {"require_priced", "capability_only"}:
        raise ValueError("cost_policy must be require_priced or capability_only")
    if m["profile"] not in {"smoke", "quick", "standard"}:
        raise ValueError("unknown profile")
    if m["mode"] == "preview":
        if not isinstance(m.get("preview_context", {}), dict):
            raise ValueError("preview_context must be an object")
        context = {"sampling_seed": m["seed"], **m.get("preview_context", {})}
        if set(context) - {"session_id", "conversation_id", "sampling_seed"}:
            raise ValueError("Unknown preview_context field")
        for key in ("session_id", "conversation_id"):
            if key in context and (
                not isinstance(context[key], str) or not context[key]
            ):
                raise ValueError("Preview session identities must be nonempty strings")
        if (
            isinstance(context["sampling_seed"], bool)
            or not isinstance(context["sampling_seed"], int)
            or not -(2**63) <= context["sampling_seed"] < 2**63
        ):
            raise ValueError("preview sampling_seed must be a signed 64-bit integer")
        m["preview_context"] = context
    m = resolve_dataset(m)
    if policy is not None:
        m = policy(m)

    cases = m.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("at least one case is required")
    ids = set()
    available = {adapter.id for adapter in list_adapters()}
    for c in cases:
        if (
            not isinstance(c, dict)
            or not isinstance(c.get("id"), str)
            or not c["id"]
            or c["id"] in ids
        ):
            raise ValueError("case IDs must be unique nonempty strings")
        ids.add(c["id"])
        case_request_fields(c)
        if (
            m["profile"] == "standard"
            and c.get("metadata", {}).get("split") != "holdout"
        ):
            raise ValueError("Standard profile requires prepared holdout cases")
        if c.get("benchmark") not in available:
            raise ValueError(f"unknown benchmark for case {c['id']}")
        adapter = get_adapter(c["benchmark"])
        if not c.get("messages") and adapter.requires_messages:
            raise ValueError(f"messages are required for case {c['id']}")
        for msg in c.get("messages", []):
            if not isinstance(msg, dict) or msg.get("role") not in {
                "system",
                "user",
                "assistant",
                "tool",
                "developer",
            }:
                raise ValueError("invalid case message")
        if m["mode"] == "live" and adapter.requires_answer and "answer" not in c:
            raise ValueError(f"answer is required for {c['id']}")
    targets = m.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("at least one target is required")
    auxiliary = m.get("auxiliary_targets", {})
    if not isinstance(auxiliary, dict) or any(
        not isinstance(t, dict) or t.get("id") != key for key, t in auxiliary.items()
    ):
        raise ValueError(
            "auxiliary_targets must map target IDs to matching target objects"
        )
    ids = set()
    for t in targets + list(auxiliary.values()):
        if (
            not isinstance(t, dict)
            or not isinstance(t.get("id"), str)
            or not t["id"]
            or t["id"] in ids
        ):
            raise ValueError("target IDs must be unique nonempty strings")
        ids.add(t["id"])
        if t.get("kind") not in {"single", "mom"} or not t.get("model"):
            raise ValueError("target requires kind single/mom and model")
        if "capture_recipe" in t and not isinstance(t["capture_recipe"], bool):
            raise ValueError("capture_recipe must be boolean")
        if t.get("capture_recipe") and t["kind"] != "mom":
            raise ValueError("Recipe capture is only available for MoM targets")
        session_mode = t.get("session_mode", STATELESS)
        if not isinstance(session_mode, str) or session_mode not in {
            STATELESS,
            SESSION_AWARE,
        }:
            raise ValueError("session_mode must be stateless or session_aware")
        u = urlparse(t.get("base_url", ""))
        if (
            u.scheme not in {"http", "https"}
            or not u.hostname
            or u.username
            or u.password
            or u.query
            or u.fragment
        ):
            raise ValueError(
                "target base_url must be an HTTP(S) URL without credentials/query"
            )
        if any(k in t for k in ("api_key", "authorization", "headers")):
            raise ValueError(
                "use api_key_env; raw credentials and arbitrary headers are forbidden"
            )
        if m["mode"] == "preview" and t in targets:
            if t["kind"] != "mom":
                raise ValueError("preview only supports mom targets")
            preview = urlparse(t.get("preview_url", ""))
            if (
                preview.scheme not in {"http", "https"}
                or not preview.hostname
                or preview.username
                or preview.password
                or preview.query
                or preview.fragment
            ):
                raise ValueError(
                    "preview requires an explicit management preview_url (/api/v1/routing/preview)"
                )
        if t["kind"] == "mom" and m["mode"] == "live" and not t.get("config_hash"):
            raise ValueError("live mom target requires frozen config_hash")
        if m["mode"] == "live" and m["cost_policy"] == "require_priced":
            if not t.get("prices") or (
                t["kind"] == "single" and t["model"] not in t["prices"]
            ):
                raise ValueError(
                    f"Target {t['id']} has no prices, so the USD budget cannot be applied. "
                    "Run quality only (cost_policy: capability_only), or add prices to the target."
                )
            if t["kind"] == "mom" and (
                not isinstance(t.get("max_inference_calls"), int)
                or not 1 <= t["max_inference_calls"] <= MAX_INFERENCE_CALLS
            ):
                raise ValueError(
                    "Priced MoM requires a frozen max_inference_calls bound"
                )
        for price in t.get("prices", {}).values():
            if set(price) != {"input", "cached_input", "cache_write", "output"}:
                raise ValueError("prices must include all four token buckets")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
                for v in price.values()
            ):
                raise ValueError(
                    "prices must be finite nonnegative USD per million tokens"
                )
    limits = {**DEFAULT_LIMITS, **m.get("limits", {})}
    configure_output_policy(m, targets + list(auxiliary.values()), limits)
    unknown = set(limits) - set(DEFAULT_LIMITS)
    if unknown:
        raise ValueError(f"unknown limits: {sorted(unknown)}")
    for k, v in limits.items():
        _finite_positive(v, k)
    for k in (
        "concurrency",
        "max_output_tokens",
        "max_output_chars",
        "max_log_bytes",
        "repetition_window",
        "repetition_limit",
        "max_calls_per_case",
    ):
        if not isinstance(limits[k], int):
            raise ValueError(f"{k} must be an integer")
    if (
        limits["concurrency"] > MAX_CONCURRENCY
        or limits["total_timeout_s"] > limits["max_run_seconds"]
        or limits["idle_timeout_s"] > limits["total_timeout_s"]
    ):
        raise ValueError("invalid concurrency or timeout hierarchy")
    m["limits"] = limits
    if not isinstance(m.get("sampling", {}), dict):
        raise ValueError("sampling must be an object")
    sampling = {
        "temperature": 0,
        **(
            {"max_tokens": limits["max_output_tokens"]}
            if m["output_policy"] == "bounded"
            else {}
        ),
        **m.get("sampling", {}),
    }
    validate_request_params(sampling, limits, "sampling")
    for target in targets + list(auxiliary.values()):
        params = target.get("request_params", {})
        validate_request_params(params, limits)
        validate_request_params(
            {**sampling, **params}, limits, "effective request_params"
        )
    if "execution_cells" in m:
        cells = m["execution_cells"]
        valid = {(c["id"], t["id"]) for c in cases for t in targets}
        if (
            not isinstance(cells, list)
            or not cells
            or any(
                not isinstance(cell, dict)
                or set(cell) != {"case_id", "target_id"}
                or not all(isinstance(value, str) for value in cell.values())
                or (cell["case_id"], cell["target_id"]) not in valid
                for cell in cells
            )
        ):
            raise ValueError("execution_cells must select valid case/target pairs")
        chosen = {(cell["case_id"], cell["target_id"]) for cell in cells}
        if len(chosen) != len(cells):
            raise ValueError("execution_cells must not contain duplicate pairs")
        if {target for _, target in chosen} != {t["id"] for t in targets}:
            raise ValueError("Every target must have at least one selected case")
        m["execution_cells"] = [
            {"case_id": c["id"], "target_id": t["id"]}
            for c in cases
            for t in targets
            if (c["id"], t["id"]) in chosen
        ]
    m["sampling"] = sampling
    if "experiment" in m:
        validate_role(m, m["experiment"]["role"])
    case_ids = {c["id"] for c in cases}
    for c in cases:
        if "fault_schedule" in c:
            fs = c["fault_schedule"]
            if not isinstance(fs, list):
                raise ValueError(
                    f"case {c['id']} fault_schedule must be a list of entries"
                )
            c["fault_schedule"] = [
                validate_fault_schedule_entry(entry, f"case {c['id']} fault_schedule")
                for entry in fs
            ]

    raw_schedules = m.get("fault_schedules") or m.get("fault_schedule")
    if raw_schedules is not None:
        if not isinstance(raw_schedules, dict):
            raise ValueError(
                "fault_schedules must be an object mapping task IDs to lists of fault entries"
            )
        normalized_schedules = {}
        for task_id, entries in raw_schedules.items():
            if task_id not in case_ids:
                raise ValueError(
                    f"fault_schedule task ID '{task_id}' not found in manifest cases"
                )
            if isinstance(entries, list):
                norm_entries = [
                    validate_fault_schedule_entry(e, f"task {task_id} fault_schedule")
                    for e in entries
                ]
            elif isinstance(entries, dict):
                norm_entries = [
                    validate_fault_schedule_entry(
                        {"call_index": int(k), **v}, f"task {task_id} fault_schedule"
                    )
                    for k, v in entries.items()
                ]
            else:
                raise ValueError(
                    f"task {task_id} fault_schedule must be a list of entries"
                )
            normalized_schedules[task_id] = norm_entries
        m["fault_schedules"] = normalized_schedules
    m["case_sha256"] = digest(cases)
    expected_weights = {
        **BENCHMARK_WEIGHTS,
        **{c["benchmark"]: get_adapter(c["benchmark"]).weight for c in cases},
    }
    weights = m.get("benchmark_weights", expected_weights)
    if weights != expected_weights:
        raise ValueError(
            "Benchmark weights differ from the registered versioned adapters"
        )
    m["benchmark_weights"] = expected_weights
    versions = {c["benchmark"]: get_adapter(c["benchmark"]).version for c in cases}
    if m.get("adapter_versions", versions) != versions:
        raise ValueError("Frozen adapter versions differ from installed adapters")
    m["adapter_versions"] = versions
    result_kinds = {name: get_adapter(name).result_kind for name in versions}
    if all(kind == BINARY_RESULT for kind in result_kinds.values()):
        result_kinds = {}
    if m.get("result_kinds", result_kinds) != result_kinds:
        sparse = {
            name: kind for name, kind in result_kinds.items() if kind != BINARY_RESULT
        }
        if m["result_kinds"] != sparse:
            raise ValueError("Frozen result kinds differ from installed adapters")
        # Reopening a previously reviewed sparse plan must not change its identity.
        if "plan_sha256" in m and m["plan_sha256"] == plan_digest(m):
            result_kinds = sparse
    if result_kinds:
        m["result_kinds"] = result_kinds
    else:
        m.pop("result_kinds", None)
    if m["mode"] == "live":
        cache = {}
        for case in cases:
            adapter = get_adapter(case["benchmark"])
            if adapter.preflight is not None:
                adapter.preflight(case, m, cache)
    m["plan_sha256"] = plan_digest(m)
    return m
