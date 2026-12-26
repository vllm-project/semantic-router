"""Offline provenance capture and route-impact comparison for recipe evaluations."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from router_calibration_evaluation import _build_request_payload
from router_calibration_probe import SELECTION_STATUSES, Probe

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_RELEASES_PATH = (
    REPO_ROOT / "src/model-runtime/vllm_srun/registry/releases.generated.json"
)
PROVENANCE_SCHEMA_VERSION = "v1"
COMPARISON_SCHEMA_VERSION = "v1"
REQUIRED_BINDING_SECTIONS = ("providers", "entrypoints", "recipes", "routing_input")
ALLOWED_AUTH_REF_KEYS = frozenset(
    {
        "api_key_env",
        "api_key_file",
        "credential",
        "header",
        "header_env",
        "prefix",
        "token_env",
    }
)
REDACTED_SECRET_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "bearer_token",
        "client_secret",
        "password",
        "private_key",
        "secret",
        "token",
    }
)
SENSITIVE_HEADER_MARKERS = (
    "auth",
    "cookie",
    "credential",
    "key",
    "password",
    "secret",
    "token",
)
EXECUTED_BACKEND_STATUSES = frozenset({"selected", "fallback"}) & SELECTION_STATUSES
PLANNED_FINAL_STATUSES = frozenset({"planned_final"}) & SELECTION_STATUSES
CONCRETE_SELECTION_STATUSES = EXECUTED_BACKEND_STATUSES | PLANNED_FINAL_STATUSES
ROW_REQUEST_INPUT_FIELDS = (
    "model",
    "query",
    "repeat",
    "padding",
    "generated_text",
    "materialized_messages",
    "messages",
    "tools",
)
PROVENANCE_CAPTURE_ERRORS = (
    AttributeError,
    ImportError,
    KeyError,
    OSError,
    TypeError,
    ValueError,
    yaml.YAMLError,
)


def _mapping(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _sequence(v: Any) -> list[Any]:
    return v if isinstance(v, list) else []


def _text(v: Any) -> str:
    return str(v or "").strip()


@cache
def _decision_model_revisions() -> dict[str, str]:
    try:
        payload = json.loads(RUNTIME_RELEASES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {_text(k): _text(v) for k, v in payload.items() if _text(k) and _text(v)}


def _canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def probe_input_digest(probe: Probe) -> str:
    """Hash the materialized Preview request payload for one probe."""
    return _canonical_json_sha256(_build_request_payload(probe))


def _default_recipe_name(config: dict[str, Any]) -> str:
    for raw_ep in _sequence(config.get("entrypoints")):
        ep = _mapping(raw_ep)
        if ep.get("default") is True and _text(ep.get("recipe")):
            return _text(ep.get("recipe"))
    names = [
        _text(_mapping(r).get("name"))
        for r in _sequence(config.get("recipes"))
        if _text(_mapping(r).get("name"))
    ]
    return names[0] if len(names) == 1 else ""


def _resolve_recipe_and_style(
    inventory: dict[str, Any],
    config: dict[str, Any],
    explicit_style: str | None = None,
) -> tuple[str, str, str]:
    ident = _mapping(inventory.get("identity"))
    bundle = _text(inventory.get("name") or ident.get("id"))
    display = _text(ident.get("name"))
    src = _text(_mapping(ident.get("links")).get("source"))

    recipe_id = (
        src.split("/recipes/routing/", 1)[1].strip("/")
        if "/recipes/routing/" in src
        else ""
    )
    if not recipe_id:
        cfg_rec = _default_recipe_name(config)
        recipe_id = cfg_rec if cfg_rec and cfg_rec != "default" else bundle

    style = _text(explicit_style)
    if not style and " (" in display and display.endswith(")"):
        style = display.rsplit(" (", 1)[1][:-1].strip()
    if not style and recipe_id and bundle.startswith(f"{recipe_id}-"):
        style = bundle.removeprefix(f"{recipe_id}-").strip()
    return recipe_id, bundle, style


def _normalize_decision_model_id(raw_model: str) -> str:
    cleaned = raw_model.strip()
    if not cleaned or "/" in cleaned:
        return cleaned
    candidate = f"vllm-sr/{cleaned}"
    return candidate if candidate in _decision_model_revisions() else cleaned


def _resolve_decision_model(
    config: dict[str, Any],
    explicit_model: str | None = None,
    explicit_revision: str | None = None,
) -> dict[str, str]:
    catalog = _mapping(_mapping(config.get("global")).get("model_catalog"))
    system_dm = _mapping(_mapping(catalog.get("system")).get("decision_model"))
    dep_name = _text(system_dm.get("deployment"))
    dep = (
        _mapping(_mapping(catalog.get("deployments")).get(dep_name)) if dep_name else {}
    )
    cfg_model = _normalize_decision_model_id(
        _text(dep.get("artifact") or dep.get("model") or system_dm.get("model_id"))
    )
    cfg_rev = _text(dep.get("revision") or system_dm.get("revision"))
    override_model = _text(explicit_model)
    override_rev = _text(explicit_revision)

    if override_model:
        model_id = _normalize_decision_model_id(override_model)
        inherited_rev = cfg_rev if (cfg_model and model_id == cfg_model) else ""
    else:
        model_id = cfg_model
        inherited_rev = cfg_rev

    revision = (
        override_rev
        or inherited_rev
        or (_decision_model_revisions().get(model_id, "") if model_id else "")
    )
    return {"model_id": model_id, "revision": revision}


def _sanitize_config_value(value: Any) -> Any:
    """Return a copy of value with inline credentials and sensitive headers removed."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value):
            k, item = str(key), value[key]
            if item is None or k.lower() in REDACTED_SECRET_KEYS:
                continue
            if k == "auth" and isinstance(item, dict):
                safe = {
                    ak: str(item[ak])
                    for ak in sorted(ALLOWED_AUTH_REF_KEYS)
                    if item.get(ak) is not None
                }
                if safe:
                    out[k] = safe
            elif k == "headers" and isinstance(item, dict):
                safe = {
                    str(hk): copy.deepcopy(hv)
                    for hk, hv in sorted(item.items())
                    if not any(m in str(hk).lower() for m in SENSITIVE_HEADER_MARKERS)
                }
                if safe:
                    out[k] = safe
            else:
                out[k] = _sanitize_config_value(item)
        return out
    if isinstance(value, list):
        return [_sanitize_config_value(item) for item in value]
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return copy.deepcopy(value)


def extract_backend_bindings(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize and scrub providers, entrypoints, recipes, and routing_input."""
    raw_prov = _mapping(config.get("providers"))
    if not raw_prov or not _sequence(raw_prov.get("models")):
        return {}
    global_cfg = _mapping(config.get("global"))
    deployments = _mapping(_mapping(global_cfg.get("model_catalog")).get("deployments"))

    providers = _sanitize_config_value(raw_prov)
    if isinstance(providers.get("models"), list):
        models = [_mapping(m) for m in providers["models"]]
        for m in models:
            dep_name = _text(m.get("deployment"))
            if dep_name and dep_name in deployments:
                m["resolved_deployment"] = _sanitize_config_value(deployments[dep_name])
        providers["models"] = models

    entrypoints = [
        _sanitize_config_value(_mapping(ep))
        for ep in _sequence(config.get("entrypoints"))
    ]
    for ep in entrypoints:
        if isinstance(ep.get("model_names"), list):
            ep["model_names"] = sorted(_text(n) for n in ep["model_names"] if _text(n))
    entrypoints.sort(key=lambda e: (_text(e.get("recipe")), e.get("model_names") or []))

    recipes = {
        _text(r.get("name")): r
        for r in (
            _sanitize_config_value(_mapping(raw))
            for raw in _sequence(config.get("recipes"))
        )
        if _text(r.get("name"))
    }
    raw_ri = _mapping(_mapping(global_cfg.get("router")).get("routing_input"))
    routing_input = _sanitize_config_value(raw_ri) if raw_ri else {}

    if not (providers or entrypoints or recipes or routing_input):
        return {}
    return {
        "providers": providers,
        "entrypoints": entrypoints,
        "recipes": dict(sorted(recipes.items())),
        "routing_input": routing_input,
    }


def build_backend_bindings_provenance(config: dict[str, Any]) -> dict[str, Any]:
    """Build credential-free digests over checked routing and backend config sections."""
    normalized = extract_backend_bindings(config)
    if not normalized:
        return {}
    return {
        "digest": _canonical_json_sha256(normalized),
        "section_digests": {
            sec: _canonical_json_sha256(normalized.get(sec))
            for sec in REQUIRED_BINDING_SECTIONS
        },
    }


def build_report_provenance(
    inventory: dict[str, Any],
    config: dict[str, Any],
    probes: Sequence[Probe] = (),
    *,
    decision_model: str | None = None,
    decision_model_revision: str | None = None,
    style: str | None = None,
) -> dict[str, Any]:
    """Build the saved provenance block for one evaluation run."""
    recipe_id, bundle, resolved_style = _resolve_recipe_and_style(
        inventory, config, explicit_style=style
    )
    probe_inputs: dict[str, dict[str, str]] = defaultdict(dict)
    for probe in probes:
        rec = (
            probe.expected_recipe
            if probe.expected_recipe and probe.expected_recipe != "default"
            else (recipe_id or "default")
        )
        probe_inputs[rec][probe.probe_id] = probe_input_digest(probe)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "recipe": {
            "id": recipe_id,
            "bundle": bundle,
            "version": _text(_mapping(inventory.get("identity")).get("version")),
            "style": resolved_style,
        },
        "decision_model": _resolve_decision_model(
            config,
            explicit_model=decision_model,
            explicit_revision=decision_model_revision,
        ),
        "backend_bindings": build_backend_bindings_provenance(config),
        "probe_inputs": {
            k: dict(sorted(v.items())) for k, v in sorted(probe_inputs.items())
        },
    }


def merge_shard_provenance(reports: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Combine provenance blocks across probe shards after verifying run consistency."""
    blocks = [report.get("provenance") for report in reports]
    if all(b is None for b in blocks):
        return None
    if any(not isinstance(b, dict) for b in blocks):
        raise ValueError("probe shards must all record provenance when any shard does")

    typed = [b for b in blocks if isinstance(b, dict)]
    for b in typed:
        if b.get("shard_merge_error"):
            raise ValueError(str(b["shard_merge_error"]))
        sv = _text(b.get("schema_version"))
        if not sv:
            raise ValueError("probe shard provenance missing schema_version")
        if sv != PROVENANCE_SCHEMA_VERSION:
            raise ValueError(f"unsupported probe shard provenance schema_version: {sv}")
    anchor = typed[0]
    merged_inputs: dict[str, dict[str, str]] = defaultdict(dict)
    for b in typed:
        for field in ("recipe", "decision_model", "backend_bindings"):
            if b.get(field) != anchor.get(field):
                raise ValueError(f"probe shards disagree on provenance.{field}")
        for rkey, mapping in _mapping(b.get("probe_inputs")).items():
            for pid, digest in _mapping(mapping).items():
                prev = merged_inputs[str(rkey)].get(str(pid))
                if prev is not None and prev != digest:
                    raise ValueError(
                        f"probe shards disagree on input digest for {rkey}:{pid}"
                    )
                merged_inputs[str(rkey)][str(pid)] = str(digest)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "recipe": copy.deepcopy(anchor.get("recipe")),
        "decision_model": copy.deepcopy(anchor.get("decision_model")),
        "backend_bindings": copy.deepcopy(anchor.get("backend_bindings")),
        "probe_inputs": {
            k: dict(sorted(v.items())) for k, v in sorted(merged_inputs.items())
        },
    }


def load_saved_reports(path: Path) -> list[dict[str, Any]]:
    """Load one saved eval-report.json or every non-shard report under a directory."""
    if not path.exists():
        raise FileNotFoundError(f"evaluation report path does not exist: {path}")
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "evaluation" not in payload:
            raise ValueError(f"{path} must be a saved eval-report.json object")
        return [payload]
    candidates = [
        p
        for p in sorted(path.rglob("eval-report.json"))
        if "shards" not in p.relative_to(path).parts
    ]
    if not candidates:
        raise FileNotFoundError(f"no eval-report.json files found under {path}")
    return [doc for p in candidates for doc in load_saved_reports(p)]


def _inspect_row_selection(
    row: dict[str, Any],
) -> tuple[bool, str, str | None, str | None]:
    """Return (valid, controlled_status, executed_backend, planned_final_model)."""
    if row.get("error"):
        return False, "error", None, None

    status = _text(row.get("selection_status"))
    display_status = (
        status
        if status in SELECTION_STATUSES
        else ("missing" if not status else "invalid")
    )
    model = _text(row.get("selected_model"))
    if (
        row.get("selection_structure_matched") is False
        or status not in SELECTION_STATUSES
    ):
        return False, display_status, None, None
    if status in CONCRETE_SELECTION_STATUSES:
        if not model:
            return False, display_status, None, None
        recs = row.get("recommended_models")
        if status == "selected" and isinstance(recs, list) and model not in recs:
            return False, display_status, None, None
    elif model:
        return False, display_status, None, None

    if status in EXECUTED_BACKEND_STATUSES:
        return True, display_status, model, None
    if status in PLANNED_FINAL_STATUSES:
        return True, display_status, None, model
    return True, display_status, None, None


def _normalize_matched_signals(row: dict[str, Any]) -> set[str]:
    raw = row.get("matched_signals")
    if not isinstance(raw, dict):
        raw = _mapping(
            _mapping(_mapping(row.get("raw_response")).get("decision_result")).get(
                "matched_signals"
            )
        )
    return {
        f"{_text(fam)}:{_text(sig)}"
        for fam, vals in raw.items()
        if _text(fam)
        for sig in _sequence(vals)
        if _text(sig)
    }


def _normalize_signal_errors(row: dict[str, Any]) -> dict[str, str]:
    return {
        _text(k): _text(v)
        for k, v in sorted(_mapping(row.get("signal_errors")).items())
        if _text(k)
    }


def _report_recipe_label(report: dict[str, Any]) -> str:
    rec_id = _text(_mapping(_mapping(report.get("provenance")).get("recipe")).get("id"))
    if rec_id:
        return rec_id
    inv = _mapping(report.get("inventory"))
    ident = _mapping(inv.get("identity"))
    src = _text(_mapping(ident.get("links")).get("source"))
    if "/recipes/routing/" in src:
        return src.split("/recipes/routing/", 1)[1].strip("/") or _text(
            ident.get("id") or inv.get("name")
        )
    return _text(ident.get("id") or inv.get("name"))


def _validate_report_provenance(
    side: str,
    report: dict[str, Any],
    missing_prov: list[dict[str, Any]],
    incompatible: list[dict[str, Any]],
) -> tuple[str, bool]:
    label = _report_recipe_label(report) or "unknown"
    prov = report.get("provenance")
    if not isinstance(prov, dict):
        missing_prov.append({"side": side, "recipe": label, "fields": ["provenance"]})
        return label, False
    shard_err = _text(prov.get("shard_merge_error"))
    if shard_err:
        incompatible.append(
            {
                "kind": "shard_provenance_conflict",
                "side": side,
                "recipe": label,
                "reason": shard_err,
            }
        )
        return label, False
    sv = _text(prov.get("schema_version"))
    if sv and sv != PROVENANCE_SCHEMA_VERSION:
        incompatible.append(
            {
                "kind": "unsupported_provenance_schema_version",
                "side": side,
                "recipe": label,
                "schema_version": sv,
            }
        )
        return label, False

    missing = [] if sv else ["schema_version"]
    rec, dm = _mapping(prov.get("recipe")), _mapping(prov.get("decision_model"))
    missing.extend(
        f"recipe.{k}" for k in ("id", "version", "style") if not _text(rec.get(k))
    )
    missing.extend(
        f"decision_model.{k}" for k in ("model_id", "revision") if not _text(dm.get(k))
    )
    bindings = _mapping(prov.get("backend_bindings"))
    sections = _mapping(bindings.get("section_digests"))
    if not (
        _text(bindings.get("digest"))
        and all(_text(sections.get(s)) for s in REQUIRED_BINDING_SECTIONS)
    ):
        missing.append("backend_bindings")
    if not isinstance(prov.get("probe_inputs"), dict):
        missing.append("probe_inputs")
    if missing:
        missing_prov.append({"side": side, "recipe": label, "fields": missing})
        return label, False
    return label, True


def _normalize_side_reports(
    side: str, raw_reports: dict[str, Any] | Sequence[dict[str, Any]]
) -> dict[str, Any]:
    reports = [raw_reports] if isinstance(raw_reports, dict) else list(raw_reports)
    missing_prov: list[dict[str, Any]] = []
    incompatible: list[dict[str, Any]] = []
    by_recipe: dict[str, dict[str, Any]] = {}
    invalid: set[str] = set()
    probe_inputs: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    rows_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    parent_recipes: dict[tuple[str, str], set[str]] = defaultdict(set)
    malformed_rows: list[dict[str, Any]] = []
    dm_pairs: set[tuple[str, str]] = set()
    excluded_keys: set[tuple[str, str]] = set()

    label_counts = Counter((_report_recipe_label(r) or "unknown") for r in reports)
    duplicate_recipes = {lbl for lbl, cnt in label_counts.items() if cnt > 1}
    for dup in sorted(duplicate_recipes):
        incompatible.append(
            {"kind": "duplicate_recipe_report", "side": side, "recipe": dup}
        )
        invalid.add(dup)

    for report in reports:
        raw_label = _report_recipe_label(report) or "unknown"
        prov = _mapping(report.get("provenance"))
        if raw_label in duplicate_recipes:
            _, dup_ok = _validate_report_provenance(side, report, [], [])
            if dup_ok:
                dm = _mapping(prov.get("decision_model"))
                pair = (_text(dm.get("model_id")), _text(dm.get("revision")))
                if pair[0] and pair[1]:
                    dm_pairs.add(pair)
                for rkey, mapping in _mapping(prov.get("probe_inputs")).items():
                    for pid, digest in _mapping(mapping).items():
                        if _text(rkey) and _text(pid) and _text(digest):
                            excluded_keys.add((_text(rkey), _text(pid)))
            for raw_row in _sequence(_mapping(report.get("evaluation")).get("results")):
                row = _mapping(raw_row)
                pid = _text(row.get("id"))
                exp_rec = _text(row.get("recipe") or row.get("expected_recipe"))
                row_rec = exp_rec if (exp_rec and exp_rec != "default") else raw_label
                if row_rec and row_rec != "unknown" and pid:
                    excluded_keys.add((row_rec, pid))
            continue

        label, prov_ok = _validate_report_provenance(
            side, report, missing_prov, incompatible
        )
        if not prov_ok:
            invalid.add(label)
        by_recipe[label] = report

        if prov_ok:
            dm = _mapping(prov.get("decision_model"))
            pair = (_text(dm.get("model_id")), _text(dm.get("revision")))
            if pair[0] and pair[1]:
                dm_pairs.add(pair)
            for rkey, mapping in _mapping(prov.get("probe_inputs")).items():
                for pid, digest in _mapping(mapping).items():
                    if _text(rkey) and _text(pid) and _text(digest):
                        probe_inputs[(_text(rkey), _text(pid))].append(
                            (label, _text(digest))
                        )

        evaluation = _mapping(report.get("evaluation"))
        raw_results = evaluation.get("results")
        if not isinstance(raw_results, list):
            missing_prov.append(
                {"side": side, "recipe": label, "fields": ["evaluation.results"]}
            )
            invalid.add(label)
            continue

        execution = _mapping(evaluation.get("execution"))
        total = evaluation.get("total")
        if execution.get("complete") is False or (
            isinstance(total, int) and len(raw_results) < total
        ):
            incompatible.append(
                {
                    "kind": "incomplete_evaluation_results",
                    "side": side,
                    "recipe": label,
                    "observed_results": len(raw_results),
                    "expected_total": total if isinstance(total, int) else None,
                }
            )

        observed_hashes: set[str] = set()
        for raw_row in raw_results:
            row = _mapping(raw_row)
            row_hash = _text(_mapping(row.get("raw_response")).get("config_hash"))
            if row_hash:
                observed_hashes.add(row_hash)
            pid = _text(row.get("id"))
            exp_rec = _text(row.get("recipe") or row.get("expected_recipe"))
            row_rec = exp_rec if (exp_rec and exp_rec != "default") else label
            if not row_rec or row_rec == "unknown" or not pid:
                malformed_rows.append(
                    {
                        "recipe": row_rec or "unknown",
                        "probe_id": pid or "unknown",
                        "baseline_count": int(side == "baseline"),
                        "candidate_count": int(side == "candidate"),
                        "reason": "missing_identifier",
                    }
                )
                continue
            rows_by_key[(row_rec, pid)].append(row)
            parent_recipes[(row_rec, pid)].add(label)

        if len(observed_hashes) > 1:
            incompatible.append(
                {
                    "kind": "inconsistent_runtime_config_hash",
                    "side": side,
                    "recipe": label,
                    "config_hashes": sorted(observed_hashes),
                }
            )
            invalid.add(label)

    dms = [{"model_id": m, "revision": r} for m, r in sorted(dm_pairs)]
    if len(dms) > 1:
        incompatible.append(
            {
                "kind": "inconsistent_decision_model",
                "side": side,
                "decision_models": dms,
            }
        )
    return {
        "reports_by_recipe": by_recipe,
        "duplicate_recipes": duplicate_recipes,
        "excluded_keys": excluded_keys,
        "invalid_recipes": invalid,
        "missing_provenance": missing_prov,
        "incompatible": incompatible,
        "probe_inputs": probe_inputs,
        "rows_by_key": rows_by_key,
        "parent_recipes_by_key": parent_recipes,
        "malformed_rows": malformed_rows,
        "decision_model": dms[0] if len(dms) == 1 else {"model_id": "", "revision": ""},
    }


def _validate_recipe_compatibility(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    set[str],
    set[str],
]:
    base, cand = baseline, candidate
    missing_prov = [*base["missing_provenance"], *cand["missing_provenance"]]
    incompatible = [*base["incompatible"], *cand["incompatible"]]
    invalid = set(base["invalid_recipes"]) | set(cand["invalid_recipes"])
    container_excluded = set(base["duplicate_recipes"]) | set(cand["duplicate_recipes"])
    all_recipes = (
        set(base["reports_by_recipe"])
        | set(cand["reports_by_recipe"])
        | container_excluded
    )
    if any(i["kind"] == "inconsistent_decision_model" for i in incompatible):
        invalid |= all_recipes

    summaries: list[dict[str, Any]] = []
    for rid in sorted(all_recipes):
        b_rep = base["reports_by_recipe"].get(rid)
        c_rep = cand["reports_by_recipe"].get(rid)
        b_dup = rid in base["duplicate_recipes"]
        c_dup = rid in cand["duplicate_recipes"]
        b_present = (b_rep is not None) or b_dup
        c_present = (c_rep is not None) or c_dup
        if not b_present or not c_present:
            incompatible.append(
                {
                    "kind": "missing_recipe_report",
                    "recipe": rid,
                    "missing_from": "baseline" if not b_present else "candidate",
                }
            )
            invalid.add(rid)
            container_excluded.add(rid)
            continue

        b_prov = _mapping(b_rep.get("provenance")) if b_rep is not None else {}
        c_prov = _mapping(c_rep.get("provenance")) if c_rep is not None else {}
        b_rec, c_rec = _mapping(b_prov.get("recipe")), _mapping(c_prov.get("recipe"))
        mismatched, bad_sections = [], []
        if rid not in invalid and b_rep is not None and c_rep is not None:
            if b_rec.get("version") != c_rec.get("version"):
                mismatched.append("recipe_version")
            if b_rec.get("style") != c_rec.get("style"):
                mismatched.append("style")
            b_bind = _mapping(b_prov.get("backend_bindings"))
            c_bind = _mapping(c_prov.get("backend_bindings"))
            if b_bind != c_bind:
                mismatched.append("backend_bindings")
                b_s = _mapping(b_bind.get("section_digests"))
                c_s = _mapping(c_bind.get("section_digests"))
                bad_sections = sorted(
                    s for s in (set(b_s) | set(c_s)) if b_s.get(s) != c_s.get(s)
                )
        if mismatched:
            entry: dict[str, Any] = {
                "kind": "recipe_mismatch",
                "recipe": rid,
                "mismatched_fields": mismatched,
            }
            if bad_sections:
                entry["mismatched_binding_sections"] = bad_sections
            incompatible.append(entry)
            invalid.add(rid)

        def _v1_dm(p: dict[str, Any]) -> dict[str, str]:
            if _text(p.get("shard_merge_error")):
                return {}
            if _text(p.get("schema_version")) != PROVENANCE_SCHEMA_VERSION:
                return {}
            dm = _mapping(p.get("decision_model"))
            return {
                "model_id": _text(dm.get("model_id")),
                "revision": _text(dm.get("revision")),
            }

        summaries.append(
            {
                "recipe": rid,
                "version": _text(b_rec.get("version") or c_rec.get("version")),
                "style": _text(b_rec.get("style") or c_rec.get("style")),
                "compatible": rid not in invalid,
                "baseline_decision_model": {} if b_dup else _v1_dm(b_prov),
                "candidate_decision_model": {} if c_dup else _v1_dm(c_prov),
            }
        )
    return summaries, missing_prov, incompatible, invalid, container_excluded


def _align_probe_pairs(
    base: dict[str, Any],
    cand: dict[str, Any],
    invalid_recipes: set[str],
    container_excluded: set[str],
    missing_prov: list[dict[str, Any]],
    incompatible: list[dict[str, Any]],
) -> tuple[list[tuple[str, str, dict[str, Any], dict[str, Any]]], dict[str, Any]]:
    ambiguous: list[dict[str, Any]] = [*base["malformed_rows"], *cand["malformed_rows"]]
    missing_pairs: list[dict[str, Any]] = []
    valid_pairs: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    changed_input_count = 0
    excluded_incompat = 0

    input_keys = set(base["probe_inputs"]) | set(cand["probe_inputs"])
    all_keys = (
        set(base["rows_by_key"])
        | set(cand["rows_by_key"])
        | input_keys
        | base["excluded_keys"]
        | cand["excluded_keys"]
    )
    for rid, pid in sorted(all_keys):
        b_par = base["parent_recipes_by_key"].get((rid, pid), set())
        c_par = cand["parent_recipes_by_key"].get((rid, pid), set())
        if {rid, *b_par, *c_par} & container_excluded:
            excluded_incompat += 1
            continue
        b_rows = base["rows_by_key"].get((rid, pid), [])
        c_rows = cand["rows_by_key"].get((rid, pid), [])
        b_decls = base["probe_inputs"].get((rid, pid), [])
        c_decls = cand["probe_inputs"].get((rid, pid), [])
        if len(b_rows) > 1 or len(c_rows) > 1:
            ambiguous.append(
                {
                    "recipe": rid,
                    "probe_id": pid,
                    "baseline_count": len(b_rows),
                    "candidate_count": len(c_rows),
                    "reason": "duplicate_probe_id",
                }
            )
            continue
        b_foreign = bool(b_rows and len(b_decls) == 1 and b_decls[0][0] not in b_par)
        c_foreign = bool(c_rows and len(c_decls) == 1 and c_decls[0][0] not in c_par)
        if len(b_decls) > 1 or len(c_decls) > 1 or b_foreign or c_foreign:
            ambiguous.append(
                {
                    "recipe": rid,
                    "probe_id": pid,
                    "baseline_count": max(len(b_rows), len(b_decls)),
                    "candidate_count": max(len(c_rows), len(c_decls)),
                    "reason": "ambiguous_probe_input",
                }
            )
            continue
        if not b_rows or not c_rows:
            side = (
                "both"
                if (not b_rows and not c_rows)
                else ("baseline" if not b_rows else "candidate")
            )
            missing_pairs.append({"recipe": rid, "probe_id": pid, "missing_from": side})
            continue

        b_row, c_row = b_rows[0], c_rows[0]
        b_dig = b_decls[0][1] if len(b_decls) == 1 else ""
        c_dig = c_decls[0][1] if len(c_decls) == 1 else ""

        missing_row_prov = False
        for side_name, dig, parents, side_inv in (
            ("baseline", b_dig, b_par, base["invalid_recipes"]),
            ("candidate", c_dig, c_par, cand["invalid_recipes"]),
        ):
            if not dig and not ({rid, *parents} & set(side_inv)):
                missing_prov.append(
                    {
                        "side": side_name,
                        "recipe": rid,
                        "probe_id": pid,
                        "fields": ["probe_inputs"],
                    }
                )
                missing_row_prov = True

        diff_req = [
            f
            for f in ROW_REQUEST_INPUT_FIELDS
            if (f in b_row or f in c_row) and b_row.get(f) != c_row.get(f)
        ]
        if b_dig and c_dig:
            if b_dig != c_dig:
                incompatible.append(
                    {
                        "kind": "probe_input_mismatch",
                        "recipe": rid,
                        "probe_id": pid,
                        "mismatched_fields": ["input_digest", *diff_req],
                    }
                )
                changed_input_count += 1
                continue
        elif diff_req:
            incompatible.append(
                {
                    "kind": "probe_input_mismatch",
                    "recipe": rid,
                    "probe_id": pid,
                    "mismatched_fields": diff_req,
                }
            )
            changed_input_count += 1
            continue

        if ({rid, *b_par, *c_par} & invalid_recipes) or missing_row_prov:
            excluded_incompat += 1
            continue
        valid_pairs.append((rid, pid, b_row, c_row))

    return valid_pairs, {
        "ambiguous_pairs": ambiguous,
        "missing_pairs": missing_pairs,
        "changed_input_count": changed_input_count,
        "excluded_incompatible_probes": excluded_incompat,
    }


def compare_probe_pair(
    recipe_id: str, probe_id: str, b_row: dict[str, Any], c_row: dict[str, Any]
) -> dict[str, Any]:
    """Classify route, signal, status, and model differences for one aligned probe pair."""
    key = {"recipe": recipe_id, "probe_id": probe_id}
    b_err, c_err = bool(b_row.get("error")), bool(c_row.get("error"))
    b_valid, b_status, b_backend, b_planned = _inspect_row_selection(b_row)
    c_valid, c_status, c_backend, c_planned = _inspect_row_selection(c_row)
    status_changed = b_status != c_status
    b_dec = "" if b_err else _text(b_row.get("actual_decision"))
    c_dec = "" if c_err else _text(c_row.get("actual_decision"))

    out: dict[str, Any] = {
        **key,
        "same_route": False,
        "exact_agreement": False,
        "same_backend": False,
        "same_planned_final": False,
        "request_error": b_err or c_err,
        "invalid_selection": not (b_err or c_err) and not (b_valid and c_valid),
        "unavailable_selection": "unavailable" in (b_status, c_status),
        "actual_recipe_changed": False,
    }
    if status_changed:
        out["status_change"] = {
            **key,
            "from_status": b_status,
            "to_status": c_status,
            "baseline_decision": b_dec,
            "candidate_decision": c_dec,
        }
    if b_err or c_err:
        return out

    b_sigs = _normalize_matched_signals(b_row)
    c_sigs = _normalize_matched_signals(c_row)
    b_em, c_em = _normalize_signal_errors(b_row), _normalize_signal_errors(c_row)
    err_keys = sorted(
        (c_em.keys() ^ b_em.keys())
        | {k for k in (b_em.keys() & c_em.keys()) if b_em[k] != c_em[k]}
    )
    sigs_changed = (b_sigs != c_sigs) or bool(err_keys)

    b_rec, c_rec = _text(b_row.get("actual_recipe")), _text(c_row.get("actual_recipe"))
    rec_changed = b_rec != c_rec
    dec_changed = b_dec != c_dec
    both_backend = b_backend is not None and c_backend is not None
    same_backend = both_backend and b_backend == c_backend
    both_planned = b_planned is not None and c_planned is not None
    same_planned = both_planned and b_planned == c_planned
    valid_decision = (bool(b_dec) and bool(c_dec)) or (
        not b_dec
        and not c_dec
        and b_status == "fallback"
        and c_status == "fallback"
        and same_backend
    )
    same_route = (
        b_valid
        and c_valid
        and valid_decision
        and not rec_changed
        and not dec_changed
        and not status_changed
        and b_backend == c_backend
        and b_planned == c_planned
    )
    out.update(
        same_route=same_route,
        exact_agreement=same_route and not sigs_changed,
        same_backend=same_backend,
        same_planned_final=same_planned,
        actual_recipe_changed=rec_changed,
    )
    if rec_changed:
        out["actual_recipe_change"] = {
            **key,
            "from_actual_recipe": b_rec,
            "to_actual_recipe": c_rec,
            "baseline_decision": b_dec,
            "candidate_decision": c_dec,
        }
    if sigs_changed:
        out["signal_difference"] = {
            **key,
            "added_signals": sorted(c_sigs - b_sigs),
            "removed_signals": sorted(b_sigs - c_sigs),
            "changed_signal_error_keys": err_keys,
            "baseline_decision": b_dec,
            "candidate_decision": c_dec,
            "same_decision": not dec_changed and not rec_changed and valid_decision,
            "same_route": same_route,
        }
    if dec_changed:
        out["decision_transition"] = {
            **key,
            "from_decision": b_dec,
            "to_decision": c_dec,
            "baseline_status": b_status,
            "candidate_status": c_status,
            "baseline_backend": b_backend,
            "candidate_backend": c_backend,
            "same_backend": same_backend,
        }
    if both_backend and not same_backend:
        out["backend_change"] = {
            **key,
            "from_backend": b_backend,
            "to_backend": c_backend,
            "baseline_decision": b_dec,
            "candidate_decision": c_dec,
        }
    if both_planned and not same_planned:
        out["planned_final_change"] = {
            **key,
            "from_model": b_planned,
            "to_model": c_planned,
            "baseline_decision": b_dec,
            "candidate_decision": c_dec,
        }
    return out


def _group_transitions(
    probes: Sequence[dict[str, Any]],
    from_key: str,
    to_key: str,
    *,
    count_same_backend: bool = False,
) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in probes:
        groups[(item["recipe"], item[from_key], item[to_key])].append(item)
    transitions = [
        {
            "recipe": rid,
            from_key: src,
            to_key: dst,
            "count": len(items),
            **(
                {"same_backend_count": sum(bool(i.get("same_backend")) for i in items)}
                if count_same_backend
                else {}
            ),
            "probe_ids": [i["probe_id"] for i in items],
        }
        for (rid, src, dst), items in sorted(groups.items())
    ]
    return {"transitions": transitions, "probes": list(probes)}


def compare_evaluation_reports(
    baseline_reports: dict[str, Any] | Sequence[dict[str, Any]],
    candidate_reports: dict[str, Any] | Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare two saved policy evaluation runs offline without copying prompts."""
    base = _normalize_side_reports("baseline", baseline_reports)
    cand = _normalize_side_reports("candidate", candidate_reports)
    summaries, missing_prov, incompatible, invalid, container_excluded = (
        _validate_recipe_compatibility(base, cand)
    )
    valid_pairs, alignment = _align_probe_pairs(
        base, cand, invalid, container_excluded, missing_prov, incompatible
    )
    pairs = [compare_probe_pair(r, p, br, cr) for r, p, br, cr in valid_pairs]

    ambiguous = alignment["ambiguous_pairs"]
    missing_pairs = alignment["missing_pairs"]
    changed_inputs = alignment["changed_input_count"]
    sig_diffs = [p["signal_difference"] for p in pairs if "signal_difference" in p]
    rec_changes = [
        p["actual_recipe_change"] for p in pairs if "actual_recipe_change" in p
    ]
    dec_trans = [p["decision_transition"] for p in pairs if "decision_transition" in p]
    st_changes = [p["status_change"] for p in pairs if "status_change" in p]
    be_changes = [p["backend_change"] for p in pairs if "backend_change" in p]
    pf_changes = [
        p["planned_final_change"] for p in pairs if "planned_final_change" in p
    ]
    same_be_by_recipe: dict[str, list[str]] = defaultdict(list)
    for p in pairs:
        if p["same_backend"]:
            same_be_by_recipe[p["recipe"]].append(p["probe_id"])
    compatible = not (missing_prov or incompatible or ambiguous or missing_pairs)
    excluded = (
        len(ambiguous)
        + len(missing_pairs)
        + changed_inputs
        + alignment["excluded_incompatible_probes"]
    )
    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "compatible": compatible,
        "decision_models": {
            "baseline": base["decision_model"],
            "candidate": cand["decision_model"],
        },
        "recipes": summaries,
        "missing_provenance": missing_prov,
        "incompatible_inputs": incompatible,
        "missing_pairs": missing_pairs,
        "ambiguous_pairs": ambiguous,
        "same_backend_probes": {
            k: sorted(v) for k, v in sorted(same_be_by_recipe.items())
        },
        "actual_recipe_changes": rec_changes,
        "signal_differences": sig_diffs,
        "decision_transitions": _group_transitions(
            dec_trans, "from_decision", "to_decision", count_same_backend=True
        ),
        "selection_status_changes": _group_transitions(
            st_changes, "from_status", "to_status"
        ),
        "backend_changes": _group_transitions(be_changes, "from_backend", "to_backend"),
        "planned_final_changes": _group_transitions(
            pf_changes, "from_model", "to_model"
        ),
        "summary": {
            "compatible": compatible,
            "compared_recipes": sum(r["compatible"] for r in summaries),
            "compared_probes": len(pairs),
            "excluded_probes": excluded,
            "exact_agreement_count": sum(p["exact_agreement"] for p in pairs),
            "same_route_count": sum(p["same_route"] for p in pairs),
            "same_backend_count": sum(p["same_backend"] for p in pairs),
            "signal_difference_count": len(sig_diffs),
            "signal_changes_same_route_count": sum(d["same_route"] for d in sig_diffs),
            "decision_transition_count": len(dec_trans),
            "decision_changes_same_backend_count": sum(
                d["same_backend"] for d in dec_trans
            ),
            "selection_status_change_count": len(st_changes),
            "unavailable_selection_count": sum(
                p["unavailable_selection"] for p in pairs
            ),
            "invalid_selection_count": sum(p["invalid_selection"] for p in pairs),
            "request_error_count": sum(p["request_error"] for p in pairs),
            "actual_recipe_change_count": sum(
                p["actual_recipe_changed"] for p in pairs
            ),
            "backend_change_count": len(be_changes),
            "planned_final_change_count": len(pf_changes),
            "missing_provenance_count": len(missing_prov),
            "incompatible_input_count": len(incompatible),
            "changed_input_count": changed_inputs,
            "missing_pair_count": len(missing_pairs),
            "ambiguous_pair_count": len(ambiguous),
        },
    }


def _format_dm(dm: dict[str, Any]) -> str:
    mid = _text(dm.get("model_id")) or "unknown"
    rev = _text(dm.get("revision")) or "unknown"
    return f"`{mid}` (`{rev}`)"


def _format_incompatible_item(item: dict[str, Any]) -> str:
    k = item.get("kind")
    if k == "probe_input_mismatch":
        return f"- Changed input for `{item['recipe']}` / `{item['probe_id']}` ({', '.join(item.get('mismatched_fields', []))})"
    if k == "recipe_mismatch":
        secs = item.get("mismatched_binding_sections") or []
        sfx = f" [sections: {', '.join(secs)}]" if secs else ""
        return f"- Incompatible recipe `{item['recipe']}`: mismatched {', '.join(item.get('mismatched_fields', []))}{sfx}"
    if k == "missing_recipe_report":
        return (
            f"- Missing recipe report in `{item['missing_from']}`: `{item['recipe']}`"
        )
    if k == "duplicate_recipe_report":
        return f"- Duplicate recipe report on `{item['side']}`: `{item['recipe']}`"
    if k == "inconsistent_decision_model":
        return f"- Inconsistent decision models on `{item['side']}`: {', '.join(_format_dm(d) for d in item.get('decision_models', []))}"
    if k == "inconsistent_runtime_config_hash":
        return f"- Runtime config_hash drifted on `{item['side']}` recipe `{item['recipe']}`: {', '.join(f'`{h}`' for h in item.get('config_hashes', []))}"
    if k == "incomplete_evaluation_results":
        return f"- Incomplete evaluation results on `{item['side']}` recipe `{item['recipe']}` ({item.get('observed_results')}/{item.get('expected_total')})"
    if k == "shard_provenance_conflict":
        return f"- Shard provenance conflict on `{item['side']}` recipe `{item['recipe']}`: {item.get('reason')}"
    if k == "unsupported_provenance_schema_version":
        return f"- Unsupported provenance schema_version `{item.get('schema_version')}` on `{item['side']}` recipe `{item['recipe']}`"
    return f"- Incompatible input (`{k}`)"


def _append_table(
    lines: list[str],
    title: str | None,
    headers: Sequence[str],
    align: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> None:
    if not rows:
        return
    if title:
        lines.extend(["", f"## {title}", ""])
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(align) + " |")
    lines.extend("| " + " | ".join(str(c) for c in row) + " |" for row in rows)


def _code_list(values: Sequence[str]) -> str:
    return ", ".join(f"`{v}`" for v in values) or "none"


def render_comparison_markdown(payload: dict[str, Any]) -> str:
    """Render a prompt-free Markdown summary of a decision-model comparison."""
    s = _mapping(payload.get("summary"))
    dms = _mapping(payload.get("decision_models"))

    def count(key: str) -> Any:
        return s.get(key, 0)

    lines = [
        "# Decision model route comparison",
        "",
        f"- Baseline decision model: {_format_dm(_mapping(dms.get('baseline')))}",
        f"- Candidate decision model: {_format_dm(_mapping(dms.get('candidate')))}",
        f"- Compatible provenance and inputs: `{payload.get('compatible', False)}`",
        (
            f"- Compared probes: {count('compared_probes')} "
            f"(same route: {count('same_route_count')}, "
            f"same backend: {count('same_backend_count')}, "
            f"exact agreement: {count('exact_agreement_count')}, "
            f"excluded: {count('excluded_probes')})"
        ),
        "",
    ]
    _append_table(
        lines,
        None,
        ("Dimension", "Count", "Notes"),
        ("---", "---:", "---"),
        [
            (
                "Backend changes",
                count("backend_change_count"),
                "Both runs identified a selected or fallback backend",
            ),
            (
                "Planned final changes",
                count("planned_final_change_count"),
                "Both runs reported planned_final",
            ),
            (
                "Selection status changes",
                count("selection_status_change_count"),
                f"Unavailable: {count('unavailable_selection_count')}, invalid: {count('invalid_selection_count')}, errors: {count('request_error_count')}",
            ),
            (
                "Decision transitions",
                count("decision_transition_count"),
                f"Same backend despite decision change: {count('decision_changes_same_backend_count')}",
            ),
            (
                "Actual recipe changes",
                count("actual_recipe_change_count"),
                "Joined by expected recipe, routed to different actual recipe",
            ),
            (
                "Signal differences",
                count("signal_difference_count"),
                f"Same route despite signal change: {count('signal_changes_same_route_count')}",
            ),
        ],
    )

    issues = [
        "- Missing provenance on `{side}` recipe `{recipe}`{probe}: {fields}".format(
            side=i["side"],
            recipe=i["recipe"],
            probe=f" probe `{i['probe_id']}`" if i.get("probe_id") else "",
            fields=", ".join(i.get("fields", [])),
        )
        for i in _sequence(payload.get("missing_provenance"))
    ]
    issues.extend(
        _format_incompatible_item(_mapping(i))
        for i in _sequence(payload.get("incompatible_inputs"))
    )
    issues.extend(
        f"- Missing probe in `{i['missing_from']}`: `{i['recipe']}` / `{i['probe_id']}`"
        for i in _sequence(payload.get("missing_pairs"))
    )
    issues.extend(
        f"- Ambiguous probe `{i['recipe']}` / `{i['probe_id']}` (baseline={i['baseline_count']}, candidate={i['candidate_count']}, {i['reason']})"
        for i in _sequence(payload.get("ambiguous_pairs"))
    )
    if issues:
        lines.extend(["", "## Provenance and input issues", "", *issues])

    align5 = ("---", "---", "---", "---:", "---")
    for title, key, from_hdr, to_hdr, fk, tk in (
        (
            "Selected backend changes",
            "backend_changes",
            "From backend",
            "To backend",
            "from_backend",
            "to_backend",
        ),
        (
            "Planned final changes",
            "planned_final_changes",
            "From model",
            "To model",
            "from_model",
            "to_model",
        ),
        (
            "Selection status changes",
            "selection_status_changes",
            "From status",
            "To status",
            "from_status",
            "to_status",
        ),
    ):
        items = _sequence(_mapping(payload.get(key)).get("transitions"))
        _append_table(
            lines,
            title,
            ("Recipe", from_hdr, to_hdr, "Count", "Probes"),
            align5,
            [
                (
                    f"`{i['recipe']}`",
                    f"`{i[fk]}`",
                    f"`{i[tk]}`",
                    i["count"],
                    _code_list(i["probe_ids"]),
                )
                for i in items
            ],
        )

    rec_items = _sequence(payload.get("actual_recipe_changes"))
    _append_table(
        lines,
        "Actual recipe changes",
        (
            "Expected recipe",
            "Probe",
            "Baseline actual recipe",
            "Candidate actual recipe",
        ),
        ("---",) * 4,
        [
            (
                f"`{i['recipe']}`",
                f"`{i['probe_id']}`",
                f"`{i['from_actual_recipe']}`",
                f"`{i['to_actual_recipe']}`",
            )
            for i in rec_items
        ],
    )

    dec_items = _sequence(
        _mapping(payload.get("decision_transitions")).get("transitions")
    )
    _append_table(
        lines,
        "Decision transitions",
        ("Recipe", "From decision", "To decision", "Count", "Same backend", "Probes"),
        ("---", "---", "---", "---:", "---:", "---"),
        [
            (
                f"`{i['recipe']}`",
                f"`{i['from_decision']}`",
                f"`{i['to_decision']}`",
                i["count"],
                i["same_backend_count"],
                _code_list(i["probe_ids"]),
            )
            for i in dec_items
        ],
    )

    sig_items = _sequence(payload.get("signal_differences"))
    _append_table(
        lines,
        "Signal differences",
        (
            "Recipe",
            "Probe",
            "Same route",
            "Added signals",
            "Removed signals",
            "Signal error changes",
        ),
        ("---",) * 6,
        [
            (
                f"`{i['recipe']}`",
                f"`{i['probe_id']}`",
                f"`{i['same_route']}`",
                _code_list(i["added_signals"]),
                _code_list(i["removed_signals"]),
                _code_list(i.get("changed_signal_error_keys", [])),
            )
            for i in sig_items
        ],
    )
    lines.append("")
    return "\n".join(lines)
