"""Run the frozen sr-bench protocol against the live target instance."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from cli.sr_bench.contracts import load_document, plan
from cli.sr_bench.engine import Engine
from cli.sr_bench.report import make_report
from cli.sr_bench.store import TERMINAL, Store

FIXTURE_MANIFEST = {
    "version": "sr-bench-1.0",
    "name": "rsi-fixture",
    "profile": "smoke",
    "mode": "live",
    "cost_policy": "capability_only",
    "targets": [
        {
            "id": "fixture",
            "kind": "single",
            "model": "vllm-sr/auto",
            "base_url": "http://127.0.0.1/v1",
        }
    ],
    "cases": [
        {
            "id": "q1",
            "benchmark": "mmlu-pro",
            "messages": [{"role": "user", "content": "Return A"}],
            "answer": "A",
        }
    ],
    "limits": {
        "total_timeout_s": 8,
        "idle_timeout_s": 4,
        "max_run_seconds": 20,
        "case_timeout_s": 8,
    },
}


def load_manifest(path: Path | None, *, backend: str) -> dict[str, Any]:
    if path is not None:
        document = load_document(path)
        if not isinstance(document, dict):
            raise ValueError("sr-bench manifest must be a JSON or YAML object")
        return document
    if backend == "fixture":
        return copy.deepcopy(FIXTURE_MANIFEST)
    raise ValueError(
        "a frozen sr-bench manifest is required; run `vllm-sr benchmark plan` first"
    )


def freeze_measure_plan(
    intent: dict[str, Any],
    workdir: Path,
) -> dict[str, Any]:
    """Freeze the official sr-bench plan used by every RSI evaluation."""

    measure = intent.get("measure") or {}
    backend = str(intent.get("backend") or "native")
    manifest = str(measure.get("manifest") or "").strip()
    document = load_manifest(Path(manifest) if manifest else None, backend=backend)
    frozen = plan(document)
    profile = str(measure.get("profile") or frozen.get("profile") or "quick")
    if str(frozen.get("profile") or "") != profile:
        raise ValueError(f"sr-bench plan profile must be {profile}")
    destination = workdir.expanduser().resolve() / "measure.plan.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "path": str(destination),
        "profile": frozen["profile"],
        "plan_sha256": frozen["plan_sha256"],
        "name": frozen.get("name"),
    }


def bind_live_target(
    manifest: dict[str, Any],
    *,
    inference_url: str,
    management_url: str,
) -> dict[str, Any]:
    payload = copy.deepcopy(manifest)
    payload.pop("plan_sha256", None)
    base_url = _chat_base(inference_url)
    for target in payload.get("targets") or []:
        if not isinstance(target, dict):
            continue
        target["base_url"] = base_url
        if target.get("preview_url"):
            target["preview_url"] = _preview_url(management_url)
    return payload


def run_bench(
    manifest: dict[str, Any],
    *,
    inference_url: str,
    management_url: str,
    store_root: Path,
) -> dict[str, Any]:
    frozen = plan(
        bind_live_target(
            manifest,
            inference_url=inference_url,
            management_url=management_url,
        )
    )
    store_root.mkdir(parents=True, exist_ok=True)
    store = Store(store_root)
    engine = Engine(store)
    try:
        run = engine.start(frozen)
        finished = _wait_run(store, run["id"], frozen["limits"]["max_run_seconds"])
        report = make_report(store, run["id"])
    finally:
        engine.close()
    if finished["status"] != "completed":
        reason = finished.get("error") or f"sr-bench run {finished['status']}"
        raise ValueError(str(reason))
    report_path = store_root / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    mapped = map_report(report)
    mapped["report_path"] = str(report_path)
    mapped["run_id"] = run["id"]
    mapped["plan_sha256"] = frozen["plan_sha256"]
    return mapped


def map_report(report: dict[str, Any]) -> dict[str, Any]:
    targets = (report.get("summary") or {}).get("targets") or []
    if not targets:
        raise ValueError("sr-bench report has no target summary")
    score = targets[0]
    total = int(score.get("total") or 0)
    completed = int(score.get("completed") or 0)
    if total <= 0:
        raise ValueError("sr-bench report has no planned cases")
    return {
        "protocol": "sr-bench",
        "target_id": score.get("id"),
        "requests": total,
        "successes": completed,
        "accuracy": score.get("accuracy"),
        "latency_p50_s": score.get("latency_p50_s"),
        "latency_p95_s": score.get("latency_p95_s"),
        "ttft_p50_s": score.get("ttft_p50_s"),
        "error_rate": 1 - (completed / total),
        "units": {
            "accuracy": "ratio",
            "latency_p50_s": "s",
            "latency_p95_s": "s",
            "ttft_p50_s": "s",
            "error_rate": "ratio",
        },
        "report": report,
    }


def _wait_run(store: Store, run_id: str, max_run_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + float(max_run_seconds) + 5
    while time.monotonic() < deadline:
        run = store.get(run_id)
        if run["status"] in TERMINAL:
            return run
        time.sleep(0.05)
    raise ValueError("sr-bench run did not terminate")


def _chat_base(inference_url: str) -> str:
    origin = inference_url.rstrip("/")
    return origin if origin.endswith("/v1") else origin + "/v1"


def _preview_url(management_url: str) -> str:
    origin = management_url.rstrip("/")
    if origin.endswith("/api/v1/routing/preview"):
        return origin
    return origin + "/api/v1/routing/preview"
