"""Run one frozen evaluation of the current RSI candidate."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from cli.rsi.engine import EvaluationSession
from cli.rsi.surface import surface_for


def evaluate_candidate(
    *,
    intent: dict[str, Any],
    workdir: Path,
    frozen_scope: dict[str, Any] | None = None,
    measure_plan: Path | None = None,
) -> dict[str, Any]:
    paths = intent.get("paths") or {}
    layer = str(intent.get("layer") or "system")
    surface = surface_for(layer)
    source_root = Path(str(paths.get("source_root") or ".")).expanduser()
    config_path = Path(str(paths.get("config") or "config.yaml")).expanduser()
    model_root = _optional_path(paths.get("model_root"))
    data_path = _optional_path(paths.get("data"))
    manifest = measure_plan or _optional_path(
        (intent.get("measure") or {}).get("manifest")
    )
    attempt = workdir / "attempts" / uuid.uuid4().hex
    session = EvaluationSession(
        config_path=config_path,
        source_root=source_root,
        workdir=attempt,
        backend=str(intent.get("backend") or "native"),
        stack_name="rsi",
        port_offset=int(intent.get("port_offset") or 0),
        startup_timeout=float(intent.get("startup_timeout") or 180),
        request_timeout=float(intent.get("request_timeout") or 30),
        surface=surface,
        layer=layer,
        model_root=model_root,
        adapter_path=surface.adapter_path(workdir)
        or _optional_path(paths.get("adapter")),
        data_path=data_path,
        measure_path=manifest,
        router_bin=_optional_path(paths.get("router_bin")),
        campaign_dir=workdir,
    )
    declared = (
        session.apply_scope(frozen_scope)
        if frozen_scope is not None
        else session.scope()
    )
    if declared.get("status") != "completed":
        return declared
    built = session.build()
    if built.get("status") not in {None, "completed"}:
        return built
    precheck = session.precheck()
    if precheck.get("passed") is not True:
        return precheck
    started = session.start_service()
    if started.get("status") != "completed":
        session.stop()
        return started
    try:
        ready = session.ready()
        if ready.get("status") != "completed":
            return ready
        warmup = session.warmup(manifest)
        if warmup.get("status") != "completed":
            return warmup
        measured = session.measure(manifest)
        if measured.get("status") != "completed":
            return measured
        quality = session.quality(None)
        if quality.get("status") != "completed":
            return quality
        identity = session.identity()
        return {
            "status": "completed",
            "attempt": str(attempt),
            "identity": identity.get("identity") or {},
            "scope": {
                "layer": declared.get("layer"),
                "mutable": declared.get("mutable"),
                "frozen": declared.get("frozen"),
            },
            "metrics": _metrics(measured, quality),
            "measure": measured,
            "quality": quality,
        }
    finally:
        session.stop()


def _metrics(measured: dict[str, Any], quality: dict[str, Any]) -> dict[str, Any]:
    return {
        "latency_p50_s": measured.get("latency_p50_s"),
        "latency_p95_s": measured.get("latency_p95_s"),
        "ttft_p50_s": measured.get("ttft_p50_s"),
        "error_rate": measured.get("error_rate"),
        "accuracy": quality.get("accuracy"),
        "requests": measured.get("requests"),
        "successes": measured.get("successes"),
    }


def _optional_path(value: Any) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    return Path(text).expanduser()
