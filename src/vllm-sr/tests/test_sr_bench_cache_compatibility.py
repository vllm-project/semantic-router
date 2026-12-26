from __future__ import annotations

import csv
import json
import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest
import requests
from cli.sr_bench import cache_probe
from cli.sr_bench.contracts import SESSION_AWARE, plan
from cli.sr_bench.service import PREFIX, Server
from cli.sr_bench.transport import normalize_usage
from test_sr_bench_cache_probe import (
    ROOT,
    Handler,
    Provider,
    benchmark_cli,
    document,
    native_cli,
    run_cli,
    running_provider,
    usage,
    wait_run,
)
from test_sr_bench_cache_probe import (
    provider as provider,  # noqa: PLC0414 - pytest fixture re-export
)
from test_sr_bench_cache_probe import (
    service as service,  # noqa: PLC0414 - pytest fixture re-export
)

from bench import cache_token_probe as native

DECLARED_REF: str = "fixture-ref"
DECLARED_IMAGE: str = "fixture-image"


def paired_document(
    *, root: Path, router: Provider, backend: Provider, repeats: int = 3
) -> dict[str, Any]:
    value = document(root=root, provider=router, repeats=repeats)
    value["targets"][0].update(id="router", kind="mom", config_hash="fixture-config")
    value["targets"].append(
        {
            "id": "direct-backend",
            "kind": "single",
            "model": "requested-model",
            "base_url": backend.base_url,
            "session_mode": SESSION_AWARE,
        }
    )
    return value


def consume_cache_artifact(
    *, artifact: Path, output: Path, reporting: str = "reported_zero"
) -> tuple[dict[str, Any], dict[str, Any]]:
    common = [
        "--cache-aggregate",
        str(artifact),
        "--min-cached-token-reporting",
        reporting,
        "--min-cached-token-field-rate",
        "1",
        "--min-cached-prompt-ratio",
        "0",
    ]
    branch = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bench/session_routing_branch_image_benchmark.py"),
            "--diagnostic-summary",
            str(output / "unprovided-diagnostic.json"),
            "--ref",
            DECLARED_REF,
            "--image-tag",
            DECLARED_IMAGE,
            "--output-dir",
            str(output / "branch"),
            *common,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    ga = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bench/session_routing_ga_report.py"),
            "--output-dir",
            str(output / "ga"),
            *common,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert branch.returncode == ga.returncode == 1, branch.stderr + ga.stderr
    branch_report = json.loads((output / "branch/summary.json").read_text())
    ga_report = json.loads((output / "ga/ga-readiness.json").read_text())
    assert branch_report["checks"]["branch_image_benchmark_ok"] is False
    assert ga_report["ga_ready"] is False
    cache_gate = next(
        row for row in ga_report["requirements"] if row["id"] == "cache_token_reporting"
    )
    return branch_report, cache_gate


@pytest.mark.parametrize("source", ["chat", "input", "deepseek"])
@pytest.mark.parametrize("cached", [0, 40])
def test_native_summary_turns_and_release_consumers_match_on_complete_evidence(
    tmp_path: Path,
    provider: Provider,
    service: Server,
    source: str,
    cached: int,
) -> None:
    with running_provider() as backend:
        provider.usage_events = backend.usage_events = [
            usage(source=source, cached=cached)
        ]
        native_directory = tmp_path / "native"
        original = native_cli(
            provider=provider,
            output=native_directory,
            repeats=3,
            extra_args=[
                "--baseline-base-url",
                backend.base_url,
                "--baseline-model",
                "requested-model",
                "--evidence-ref",
                DECLARED_REF,
                "--evidence-image-tag",
                DECLARED_IMAGE,
            ],
        )
        assert original.returncode == 0, original.stderr
        native_result = json.loads(original.stdout)["aggregate_summary"]
        provider.requests.clear()
        backend.requests.clear()
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        value["benchmark_options"] = {
            cache_probe.BENCHMARK_ID: {
                "evidence_ref": DECLARED_REF,
                "evidence_image_tag": DECLARED_IMAGE,
            }
        }
        result = run_cli(service=service, value=value)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        export = report["cache_probe_compatibility"]
        assert export["version"] == "cache-probe-compatibility-v1"
        assert export["status"] == "complete"
        assert export["validation_failures"] == []
        assert export["evidence_identity_source"] == "declared"
        assert all(
            target["scored"] == 0
            and target["sr_bench_score"] is None
            and target["accuracy"] is None
            for target in report["summary"]["targets"]
        )
        for arm, directory in (
            ("router", native_directory),
            ("baseline", native_directory / "baseline"),
        ):
            summary = export[arm]
            expected = native_result[arm]
            for key, expected_value in expected.items():
                if key not in {"latency_ms", "requests_per_second"}:
                    assert summary[key] == expected_value, (arm, key)
            assert summary["stable_prefix_sha256"] == native.probe_prompt_hash()
            assert (
                summary["stable_prefix_full_sha256"] == cache_probe.STABLE_PREFIX_SHA256
            )
            assert summary["validation_failures"] == []
            with (directory / "turns.csv").open(newline="") as stream:
                native_rows = list(csv.DictReader(stream))
            for row, expected_row in zip(summary["turns"], native_rows, strict=True):
                for key in (
                    "repeat_index",
                    "status",
                    "prompt_tokens",
                    "completion_tokens",
                    "cached_tokens",
                ):
                    assert row[key] == int(expected_row[key]), (arm, key)
                for key in ("label", "cached_token_source", "response_model", "error"):
                    assert row[key] == expected_row[key], (arm, key)
                assert row["success"] is True
                assert row["cached_token_field_present"] is True
                assert row["transport_status"] == "completed"
                assert row["latency_ms"] >= 0
            assert summary["requests_per_second"] == round(
                summary["requests"] / summary["sequence_wall_time_s"], 3
            )
        snapshot = tmp_path / "shared.json"
        snapshot.write_text(json.dumps(export))
        shared_branch, shared_ga = consume_cache_artifact(
            artifact=snapshot, output=tmp_path / "shared-consumers"
        )
        native_branch, native_ga = consume_cache_artifact(
            artifact=native_directory / "aggregate-summary.json",
            output=tmp_path / "native-consumers",
        )
        assert shared_branch["checks"]["cache_token_probe_ok"] is True
        assert shared_ga["status"] == native_ga["status"] == "passed"
        assert shared_branch["evidence"]["cache_aggregates"][0]["paths"] == (
            native_branch["evidence"]["cache_aggregates"][0]["paths"]
        )
        assert shared_ga["metrics"] == native_ga["metrics"]
        reread = benchmark_cli(service=service, args=["report", report["run_id"]])
        assert reread.returncode == 0, reread.stderr
        assert json.loads(reread.stdout)["cache_probe_compatibility"] == export


def _cache_write_snapshot(**counts: int) -> dict[str, Any]:
    return {
        **counts,
        "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
    }


@pytest.mark.parametrize(
    ("first", "final", "expected"),
    [
        (_cache_write_snapshot(prompt_tokens=100), usage(cached=None), "qualified"),
        (_cache_write_snapshot(prompt_tokens=120), usage(cached=None), "conflicting"),
        (_cache_write_snapshot(), usage(cached=None), "incomplete"),
        (
            _cache_write_snapshot(prompt_tokens=100, completion_tokens=3),
            {**usage(cached=None), "prompt_tokens_details": {"cache_write_tokens": 80}},
            "conflicting",
        ),
        (
            _cache_write_snapshot(prompt_tokens=100),
            {**usage(cached=None), "prompt_tokens_details": {"cache_write_tokens": 0}},
            "conflicting",
        ),
        (
            _cache_write_snapshot(prompt_tokens=100),
            {**usage(cached=None), "prompt_tokens_details": {"cache_write_tokens": 10}},
            "qualified",
        ),
        (
            {**usage(source="deepseek"), "prompt_cache_miss_tokens": 60},
            {**usage(cached=None), "prompt_cache_miss_tokens": 100},
            "conflicting",
        ),
        (
            {**usage(source="deepseek"), "prompt_cache_miss_tokens": 60},
            {**usage(cached=None), "prompt_cache_miss_tokens": 60},
            "qualified",
        ),
        (
            {**usage(source="deepseek"), "prompt_cache_miss_tokens": 60},
            {**usage(cached=None), "prompt_cache_miss_tokens": None},
            "malformed",
        ),
        (
            _cache_write_snapshot(prompt_tokens=100),
            {"completion_tokens": 3},
            "qualified",
        ),
    ],
    ids=[
        "omitted-writes",
        "prompt-drift",
        "missing-prompt",
        "write-drift",
        "zero-writes",
        "matching-writes",
        "miss-drift",
        "matching-misses",
        "null-misses",
        "completion-only",
    ],
)
def test_final_usage_qualifies_only_matching_cache_snapshots(
    tmp_path: Path,
    provider: Provider,
    service: Server,
    first: dict[str, Any],
    final: dict[str, Any],
    expected: str,
) -> None:
    provider.usage_events = [first, final]
    with running_provider() as backend:
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        value["benchmark_options"] = {
            cache_probe.BENCHMARK_ID: {
                "evidence_ref": DECLARED_REF,
                "evidence_image_tag": DECLARED_IMAGE,
                "thresholds": {"min_cached_prompt_ratio": 0.3},
            }
        }
        result = run_cli(service=service, value=value)
        assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    matches = expected == "qualified"
    probe = report["benchmarks"][0]["cache_observation"]
    assert probe["cached_prompt_ratio"] == (0.4 if matches else None)
    assert probe["validation"]["status"] == ("pass" if matches else "incomplete")
    observation = probe["repeats"][0]["provider_cache_observation"]
    assert observation["usage_event_index"] == 0
    assert observation["qualification"] == expected
    if matches:
        written = first.get("prompt_tokens_details", {}).get("cache_write_tokens", 0)
        assert observation["usage"] == {
            "input_tokens": 60 - written,
            "cached_input_tokens": 40,
            "cache_write_tokens": written,
            "output_tokens": 3,
        }
    export = report["cache_probe_compatibility"]
    assert export["status"] == ("complete" if matches else "incomplete")
    assert export["router"]["cached_prompt_ratio"] == probe["cached_prompt_ratio"]
    artifact = tmp_path / "cache.json"
    artifact.write_text(json.dumps(export))
    branch, ga = consume_cache_artifact(artifact=artifact, output=tmp_path / "consumer")
    assert branch["checks"]["cache_token_probe_ok"] is matches
    assert ga["status"] == ("passed" if matches else "blocked")
    reread = benchmark_cli(service=service, args=["report", report["run_id"]])
    assert reread.returncode == 0, reread.stderr
    assert json.loads(reread.stdout)["cache_probe_compatibility"] == export
    stored = service.store.calls(report["run_id"])[0]
    assert stored["raw_usage"] == final
    assert stored["response_usage"] == normalize_usage(final)
    retained = stored["provider_cache_observation"]
    if "completion_tokens" in first:
        assert retained["qualification"] == "qualified"
        assert retained["usage"]["cached_input_tokens"] == 40
    else:
        assert retained["qualification"] == "incomplete"
        assert retained["usage"] is None


@pytest.mark.parametrize(
    "problem",
    [
        "cache_missing",
        "root_unqualified",
        "usage_partial",
        "write_aliases",
        "model_missing",
        "selection_header_missing",
        "config_missing",
    ],
)
def test_unknown_evidence_cannot_pass_release_readers_via_native_defaults(
    tmp_path: Path, provider: Provider, service: Server, problem: str
) -> None:
    with running_provider() as backend:
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        value["benchmark_options"] = {
            cache_probe.BENCHMARK_ID: {
                "evidence_ref": DECLARED_REF,
                "evidence_image_tag": DECLARED_IMAGE,
            }
        }
        if problem == "cache_missing":
            provider.usage_events = [usage(cached=None)]
        elif problem == "root_unqualified":
            provider.usage_events = [usage(source="root", cached=40)]
        elif problem == "usage_partial":
            raw = usage()
            raw.pop("completion_tokens")
            provider.usage_events = [raw]
        elif problem == "write_aliases":
            raw = usage(cached=40)
            raw["prompt_tokens_details"]["cache_write_tokens"] = 10
            raw["input_tokens_details"] = {
                "cached_tokens": 40,
                "created_cache_tokens": 80,
            }
            provider.usage_events = [raw]
            value["benchmark_options"][cache_probe.BENCHMARK_ID]["thresholds"] = {
                "min_cached_prompt_ratio": 0.3
            }
        elif problem == "model_missing":
            provider.omit_model = True
        elif problem == "selection_header_missing":
            provider.omit_selection_header = backend.omit_selection_header = True
        else:
            provider.config_hash = None
        result = run_cli(service=service, value=value)
        assert result.returncode == (
            2 if problem == "config_missing" else 0
        ), result.stderr
        report = json.loads(result.stdout)
        export = report["cache_probe_compatibility"]
        assert export["status"] == "incomplete"
        assert export["validation_failures"]
        if problem in {
            "cache_missing",
            "root_unqualified",
            "usage_partial",
            "write_aliases",
        }:
            assert export["router"]["cached_prompt_ratio"] is None
        if problem == "write_aliases":
            assert (
                report["benchmarks"][0]["cache_observation"]["validation"]["status"]
                == "incomplete"
            )
            observation = export["router"]["turns"][0]["provider_cache_observation"]
            assert observation["qualification"] == "conflicting"
            call = service.store.calls(report["run_id"])[0]
            assert call["response_usage"]["cache_write_tokens"] == 10
        if problem == "cache_missing":
            assert export["router"]["prompt_tokens"] == 300
            assert export["router"]["cached_tokens"] is None
        if problem == "usage_partial":
            assert export["router"]["prompt_tokens"] == 300
            assert export["router"]["completion_tokens"] is None
        if problem == "model_missing":
            assert export["validation_failures"] == [
                "router: response model observation is incomplete"
            ]
            assert all(
                row["selected_model"] == "reported-model"
                and row["response_model"] is None
                and row["cached_tokens"] == 40
                for row in export["router"]["turns"]
            )
        if problem == "selection_header_missing":
            assert (
                "router: Router selection header is missing"
                in export["validation_failures"]
            )
            calls = service.store.calls(report["run_id"])
            assert all(
                call["selected_model"] is None and call["provider_model_observed"]
                for call in calls
                if call["target_id"] == "router"
            )
            for turn in export["router"]["turns"]:
                assert turn["response_model"] == "reported-model"
                assert turn["selected_model"] is None
                assert turn["cached_tokens"] == 40
            assert not export["baseline"]["validation_failures"]
        artifact = tmp_path / "incomplete.json"
        artifact.write_text(json.dumps(export))
        branch, ga = consume_cache_artifact(
            artifact=artifact, output=tmp_path / "consumer", reporting="missing"
        )
        assert branch["checks"]["cache_token_probe_ok"] is False
        assert ga["status"] == "blocked"
        assert ga["failures"]


def test_cache_fault_report_separates_selection_from_backend_and_quality(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    with running_provider() as backend:
        provider.omit_selection_header = True
        provider.fault = "acknowledged_delay"
        receipt = {"call_index": provider.fault_at, "delay": 0}
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        value["fault_schedules"] = {
            cache_probe.BENCHMARK_ID + "/repeated-prefix": [receipt]
        }
        result = run_cli(service=service, value=value)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)

    summary = report["fault_summary"]
    for group in ("faulted_tasks", "unfaulted_tasks"):
        assert summary[group]["total"] == summary[group]["completed"] == 1
        assert summary[group]["correct"] is None
        assert summary[group]["accuracy"] is None
    (task,) = summary["faulted_tasks"]["tasks"]
    (call,) = task["faulted_calls"]
    assert task["target_id"] == "router"
    assert call["injected_fault"] == receipt
    assert call["selected_model"] is None
    turn = report["cache_probe_compatibility"]["router"]["turns"][call["call_index"]]
    assert turn["call_id"] == call["call_id"]
    assert turn["response_model"] == "reported-model" and turn["cached_tokens"] == 40
    assert turn["selected_model"] is None


@pytest.mark.parametrize(
    ("fault", "status", "selected"),
    [("routed_error", 429, "reported-model"), ("unrouted_error", 404, None)],
)
def test_failed_repeat_keeps_only_the_reported_router_selection(
    tmp_path: Path,
    provider: Provider,
    service: Server,
    fault: str,
    status: int,
    selected: str | None,
) -> None:
    with running_provider() as backend:
        provider.fault = fault
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        result = run_cli(service=service, value=value)
        assert result.returncode == 2, result.stderr
        report = json.loads(result.stdout)
        export = report["cache_probe_compatibility"]
        assert export["status"] == "incomplete"
        _, error, undispatched = export["router"]["turns"]
        assert error["status"] == status and error["success"] is False
        assert error["selected_model"] == selected
        assert error["config_hash"] == (
            provider.config_hash if selected is not None else None
        )
        assert error["response_model"] is None and error["cached_tokens"] is None
        assert undispatched["status"] is None and undispatched["selected_model"] is None
        assert (
            "router: Router selection header is missing"
            in export["validation_failures"]
        ) == (selected is None)
        reread = benchmark_cli(service=service, args=["report", report["run_id"]])
        assert reread.returncode == 0, reread.stderr
        assert json.loads(reread.stdout)["cache_probe_compatibility"] == export


@pytest.mark.parametrize("fault", ["http", "connection", "truncated", "length"])
def test_failed_calls_and_unstarted_baseline_remain_in_compatibility_output(
    tmp_path: Path, provider: Provider, service: Server, fault: str
) -> None:
    with running_provider() as backend:
        provider.fault = fault
        provider.omit_selection_header = fault == "truncated"
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        result = run_cli(service=service, value=value)
        assert result.returncode == 2, result.stderr
        report = json.loads(result.stdout)
        export = report["cache_probe_compatibility"]
        assert export["validation_failures"]
        assert export["router"]["requests"] == export["baseline"]["requests"] == 3
        assert len(export["router"]["turns"]) == len(export["baseline"]["turns"]) == 3
        assert export["router"]["requests_per_second"] is None
        assert export["baseline"]["requests_per_second"] is None
        for row in [export["router"]["turns"][-1], *export["baseline"]["turns"]]:
            assert row["transport_status"] == "undispatched"
            assert all(
                row[key] is None
                for key in (
                    "status",
                    "success",
                    "latency_ms",
                    "prompt_tokens",
                    "completion_tokens",
                    "cached_tokens",
                    "cached_token_field_present",
                    "response_model",
                )
            )
        if fault == "connection":
            assert export["router"]["turns"][1]["status"] is None
            assert "0" not in export["router"]["status_counts"]
        failed_turn = export["router"]["turns"][1]
        expected_hash = (
            provider.config_hash if fault in {"truncated", "length"} else None
        )
        assert failed_turn["config_hash"] == expected_hash
        assert (
            service.store.calls(report["run_id"])[1].get("config_hash") == expected_hash
        )
        assert export["router"]["cached_token_source_counts"] == {
            "usage.prompt_tokens_details.cached_tokens": 1
        }
        assert failed_turn["response_model"] == (
            "reported-model" if fault in {"truncated", "length"} else None
        )
        if fault == "truncated":
            assert failed_turn["selected_model"] is None
        assert backend.requests == []


@pytest.mark.parametrize(
    ("fault", "effect"),
    [("http", {"status": 503}), ("truncated", {"stream_cut_short": True})],
    ids=["http-503", "cut-stream"],
)
def test_acknowledged_router_fault_skips_only_the_dependent_cache_arm(
    tmp_path: Path,
    provider: Provider,
    service: Server,
    fault: str,
    effect: dict[str, int | bool],
) -> None:
    case_id = cache_probe.BENCHMARK_ID + "/repeated-prefix"
    receipt = {"call_index": provider.fault_at, **effect}

    class ScheduledFault(Handler):
        def end_headers(self) -> None:
            schedule = self.headers.get("x-vsr-fault-schedule-id")
            index = self.headers.get("x-vsr-fault-call-index")
            if (schedule, index) == (case_id, str(provider.fault_at)):
                self.send_header("x-mock-fault-injected", "true")
                self.send_header("x-mock-fault-receipt", json.dumps(receipt))
            super().end_headers()

    provider.RequestHandlerClass = ScheduledFault
    provider.fault = fault
    with running_provider() as backend:
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        cache_case = json.loads(Path(value.pop("dataset")["path"]).read_text())
        control = {
            "id": "control",
            "benchmark": "mmlu-pro",
            "messages": [{"role": "user", "content": "Return A"}],
            "answer": "A",
        }
        value["cases"] = [cache_case, control]
        value["fault_schedules"] = {case_id: [receipt]}
        result = run_cli(service=service, value=value)
        assert result.returncode == 2, result.stderr
        report = json.loads(result.stdout)
        assert [request["body"]["messages"] for request in backend.requests] == [
            control["messages"]
        ]
        calls = service.store.calls(report["run_id"])
        router_calls = [
            c for c in calls if c["case_id"] == case_id and c["target_id"] == "router"
        ]
        assert len(router_calls) == provider.fault_at + 1
        assert (
            router_calls[-1]["scheduled_fault"]
            == router_calls[-1]["injected_fault"]
            == receipt
        )
        assert router_calls[-1]["status"] == "failed"
        assert router_calls[-1]["response_status"] == effect.get(
            "status", HTTPStatus.OK
        )
        assert {
            row["target_id"]: row["status"]
            for row in service.store.results(report["run_id"])
            if row["case_id"] == "control"
        } == {"router": "completed", "direct-backend": "completed"}
        direct = next(
            b["cache_observation"]
            for b in report["benchmarks"]
            if b["benchmark"] == cache_probe.BENCHMARK_ID
            and b["target_id"] == "direct-backend"
        )
        assert direct["attempted_repeats"] == 0
        assert direct["undispatched_repeats"] == direct["planned_repeats"] == 3
        assert direct["cached_prompt_ratio"] is None


def test_direct_only_and_mixed_runs_do_not_claim_a_native_router_pair(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    value = document(root=tmp_path, provider=provider, repeats=1)
    result = run_cli(service=service, value=value)
    assert result.returncode == 0, result.stderr
    export = json.loads(result.stdout)["cache_probe_compatibility"]
    assert export["status"] == "unsupported"
    assert export["validation_failures"]
    assert "router" not in export
    value = plan(value)
    for key in ("dataset", "adapter_versions", "plan_sha256"):
        value.pop(key)
    value["cases"].append(
        {
            "id": "binary",
            "benchmark": "mmlu-pro",
            "messages": [{"role": "user", "content": "Return A"}],
            "answer": "A",
        }
    )
    path = service.store.root / "mixed.json"
    path.write_text(json.dumps(value))
    result = benchmark_cli(
        service=service,
        args=[
            "run",
            "--manifest",
            str(path),
            "--idempotency-key",
            "mixed-compatibility",
        ],
    )
    assert result.returncode == 0, result.stderr
    export = json.loads(result.stdout)["cache_probe_compatibility"]
    assert export["status"] == "unsupported"
    assert "router" not in export


@pytest.mark.parametrize(
    "problem",
    [
        "conflicting_cache",
        "malformed_cache",
        "null_cache",
        "null_cache_alias",
        "zero_prompt",
        "prompt_aliases",
        "output_aliases",
        "snapshot_drift",
        "snapshot_aliases",
    ],
)
def test_unsupported_usage_never_becomes_complete_compatibility(
    tmp_path: Path, provider: Provider, service: Server, problem: str
) -> None:
    with running_provider() as backend:
        raw = usage()
        if problem == "conflicting_cache":
            raw["prompt_cache_hit_tokens"] = 41
        elif problem == "malformed_cache":
            raw = usage(source="deepseek", cached="40")
        elif problem == "null_cache":
            raw["prompt_tokens_details"]["cached_tokens"] = None
        elif problem == "null_cache_alias":
            raw["input_tokens_details"] = {"cached_tokens": None}
        elif problem == "zero_prompt":
            raw.update(prompt_tokens=0, prompt_tokens_details={"cached_tokens": 0})
        elif problem == "prompt_aliases":
            raw["input_tokens"] = 200
        elif problem == "output_aliases":
            raw["output_tokens"] = 4
        provider.usage_events = [raw]
        if problem == "snapshot_drift":
            provider.usage_events.append(
                {"prompt_tokens": 1000, "completion_tokens": 3}
            )
        elif problem == "snapshot_aliases":
            provider.usage_events.append(
                {"prompt_tokens": 100, "input_tokens": 200, "completion_tokens": 3}
            )
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        value["benchmark_options"] = {
            cache_probe.BENCHMARK_ID: {"thresholds": {"min_cached_prompt_ratio": 0.3}}
        }
        result = run_cli(service=service, value=value)
        assert result.returncode == (2 if problem == "null_cache" else 0), result.stderr
        report = json.loads(result.stdout)
        export = report["cache_probe_compatibility"]
        assert export["status"] == "incomplete"
        assert export["validation_failures"]
        if problem in {
            "conflicting_cache",
            "malformed_cache",
            "null_cache",
            "null_cache_alias",
            "zero_prompt",
            "snapshot_drift",
        }:
            assert export["router"]["cached_prompt_ratio"] is None
        if problem == "null_cache_alias":
            turn = export["router"]["turns"][0]
            observation = turn["provider_cache_observation"]
            assert observation["qualification"] == "malformed"
            assert turn["cached_token_field_present"] is True
            assert observation["values"] == {
                "usage.prompt_tokens_details.cached_tokens": 40,
                "usage.input_tokens_details.cached_tokens": None,
            }
        if problem == "prompt_aliases":
            assert export["router"]["prompt_tokens"] is None
        if problem == "output_aliases":
            assert export["router"]["completion_tokens"] is None
        if problem == "snapshot_drift":
            assert export["router"]["prompt_tokens"] == 3000
            assert any(
                "snapshots differ" in reason for reason in export["validation_failures"]
            )
        if problem in {
            "prompt_aliases",
            "output_aliases",
            "snapshot_drift",
            "snapshot_aliases",
        }:
            router, direct = [row["cache_observation"] for row in report["benchmarks"]]
            assert router["cached_prompt_ratio"] is None
            assert router["validation"]["status"] == "incomplete"
            assert (
                router["validation"]["predicates"]["min_cached_prompt_ratio"]["status"]
                == "incomplete"
            )
            assert direct["cached_prompt_ratio"] == 0.4
            assert direct["validation"]["status"] == "pass"
            if problem.startswith("snapshot_"):
                observation = router["repeats"][0]["provider_cache_observation"]
                assert observation["usage_event_index"] == 0
                assert (
                    observation["values"]["usage.prompt_tokens_details.cached_tokens"]
                    == 40
                )
        original_calls = service.store.calls(report["run_id"])
        rendered = benchmark_cli(service=service, args=["report", report["run_id"]])
        assert rendered.returncode == 0, rendered.stderr
        assert json.loads(rendered.stdout)["benchmarks"] == report["benchmarks"]
        assert service.store.calls(report["run_id"]) == original_calls


@pytest.mark.parametrize(
    "fields",
    [
        {"input_tokens": 200},
        {
            "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
            "input_tokens_details": {"cached_tokens": 40, "created_cache_tokens": 80},
        },
        {"prompt_tokens_details": {}, "prompt_cache_miss_tokens": 100},
        {"prompt_tokens_details": {"cached_tokens": 41}},
    ],
    ids=["prompt-aliases", "write-aliases", "miss-drift", "hit-drift"],
)
def test_report_rechecks_final_counts_in_previously_qualified_receipts(
    tmp_path: Path, provider: Provider, service: Server, fields: dict[str, Any]
) -> None:
    value = document(root=tmp_path, provider=provider, repeats=1)
    value["benchmark_options"] = {
        cache_probe.BENCHMARK_ID: {"thresholds": {"min_cached_prompt_ratio": 0.3}}
    }
    result = run_cli(service=service, value=value)
    assert result.returncode == 0, result.stderr
    run_id = json.loads(result.stdout)["run_id"]
    (call,) = service.store.calls(run_id)
    observation = call["provider_cache_observation"].copy()
    assert observation["qualification"] == "qualified"
    # Older collectors saved only the selected snapshot.
    observation.pop("stream_prompt_buckets")
    service.store.finish_call(
        call["id"],
        "completed",
        {
            "raw_usage": {**call["raw_usage"], **fields},
            "provider_cache_observation": observation,
        },
    )
    saved = service.store.calls(run_id)
    reopened = benchmark_cli(service=service, args=["report", run_id])
    assert reopened.returncode == 0, reopened.stderr
    probe = json.loads(reopened.stdout)["benchmarks"][0]["cache_observation"]
    assert probe["cached_prompt_ratio"] is None
    assert probe["validation"]["status"] == "incomplete"
    assert service.store.calls(run_id) == saved


@pytest.mark.parametrize("initial_write", [None, 10], ids=["omitted", "positive"])
def test_legacy_normalized_writes_do_not_invent_field_presence(
    tmp_path: Path, provider: Provider, service: Server, initial_write: int | None
) -> None:
    first = usage()
    if initial_write is not None:
        first["prompt_tokens_details"]["cache_write_tokens"] = initial_write
    provider.usage_by_request = [
        [
            first,
            {**usage(cached=None), "prompt_tokens_details": {"cache_write_tokens": 20}},
        ],
        [usage()],
    ]
    with running_provider() as backend:
        value = paired_document(
            root=tmp_path, router=provider, backend=backend, repeats=2
        )
        value["benchmark_options"] = {
            cache_probe.BENCHMARK_ID: {
                "evidence_ref": DECLARED_REF,
                "evidence_image_tag": DECLARED_IMAGE,
                "thresholds": {"min_cached_prompt_ratio": 0.3},
            }
        }
        result = run_cli(service=service, value=value)
        assert result.returncode == 0, result.stderr
    run_id = json.loads(result.stdout)["run_id"]
    call = service.store.calls(run_id)[0]
    legacy = {**call["provider_cache_observation"], "event_issues": {}}
    legacy.pop("stream_prompt_buckets")
    service.store.finish_call(
        call["id"], "completed", {"provider_cache_observation": legacy}
    )
    saved = service.store.calls(run_id)

    reread = benchmark_cli(service=service, args=["report", run_id])
    assert reread.returncode == 0, reread.stderr
    report = json.loads(reread.stdout)
    probe = report["benchmarks"][0]["cache_observation"]
    matches = initial_write is None
    assert probe["cached_prompt_ratio"] == (0.4 if matches else None)
    assert probe["validation"]["status"] == ("pass" if matches else "incomplete")
    if matches:
        assert (
            probe["repeats"][0]["provider_cache_observation"]["usage"][
                "cache_write_tokens"
            ]
            == 20
        )
    export = report["cache_probe_compatibility"]
    assert export["status"] == ("complete" if matches else "incomplete")
    artifact = tmp_path / "cache.json"
    artifact.write_text(json.dumps(export))
    branch, ga = consume_cache_artifact(artifact=artifact, output=tmp_path / "consumer")
    assert branch["checks"]["cache_token_probe_ok"] is matches
    assert ga["status"] == ("passed" if matches else "blocked")
    assert service.store.calls(run_id) == saved


def test_report_reconciles_separately_saved_cache_read_usage(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    provider.usage_events = [
        {**usage(cached=0), "completion_tokens": 1},
        {**usage(source="deepseek", cached=40), "completion_tokens": 2},
        {"completion_tokens": 3},
    ]
    value = document(root=tmp_path, provider=provider, repeats=1)
    value["benchmark_options"] = {
        cache_probe.BENCHMARK_ID: {"thresholds": {"min_cached_prompt_ratio": 0.3}}
    }
    result = run_cli(service=service, value=value)
    assert result.returncode == 0, result.stderr
    run_id = json.loads(result.stdout)["run_id"]
    (call,) = service.store.calls(run_id)
    assert call["cache_read_usage"] == {
        "input_tokens": 100,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 1,
    }
    assert call["raw_usage"] == {"completion_tokens": 3}
    selected = call["provider_cache_observation"].copy()
    assert selected["usage_event_index"] == 1
    assert selected["cached_tokens"] == 40
    assert selected["source"] == "usage.prompt_cache_hit_tokens"
    # Older collectors kept the selected event without checking it against earlier reads.
    selected.pop("stream_prompt_buckets")
    selected["event_issues"] = {}
    service.store.finish_call(
        call["id"], "completed", {"provider_cache_observation": selected}
    )
    saved = service.store.calls(run_id)

    reread = benchmark_cli(service=service, args=["report", run_id])
    assert reread.returncode == 0, reread.stderr
    probe = json.loads(reread.stdout)["benchmarks"][0]["cache_observation"]
    assert probe["cached_prompt_ratio"] is None
    assert probe["validation"]["status"] == "incomplete"
    assert (
        probe["repeats"][0]["provider_cache_observation"]["qualification"]
        == "conflicting"
    )
    assert service.store.calls(run_id) == saved


def test_declared_evidence_is_frozen_and_not_runtime_provenance(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    with running_provider() as backend:
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        original = plan(value)
        value["benchmark_options"] = {
            cache_probe.BENCHMARK_ID: {
                "evidence_ref": DECLARED_REF,
                "evidence_image_tag": DECLARED_IMAGE,
            }
        }
        frozen = plan(value)
        assert original["case_sha256"] == frozen["case_sha256"]
        assert original["plan_sha256"] != frozen["plan_sha256"]
        result = run_cli(service=service, value=frozen)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        export = report["cache_probe_compatibility"]
        assert export["evidence_identity_source"] == "declared"
        assert export["router"]["evidence_ref"] == DECLARED_REF
        assert export["router"]["evidence_image_tag"] == DECLARED_IMAGE
        assert "evidence_ref" not in export["baseline"]
        assert "evidence_image_tag" not in export["baseline"]
        assert all(
            row["config_hash"] == "fixture-config" for row in export["router"]["turns"]
        )
        assert report["provenance"]["runner"].get("evidence_image_tag") is None


@pytest.mark.parametrize("configured", [False, True], ids=["absent", "partial"])
def test_dashboard_rerun_checks_frozen_options_before_dispatch(
    tmp_path: Path, provider: Provider, service: Server, configured: bool
) -> None:
    value = document(root=tmp_path, provider=provider, repeats=1)
    config = (
        {
            "thresholds": {"min_cached_prompt_ratio": 0.75},
            "evidence_ref": DECLARED_REF,
            "evidence_image_tag": DECLARED_IMAGE,
        }
        if configured
        else {}
    )
    key = cache_probe.BENCHMARK_ID
    saved = service.engine.start({**value, "benchmark_options": {key: config}}, "alice")
    assert wait_run(service.store, saved["id"])["status"] == "completed"
    policy = service.store.root / "benchmark-options.json"
    if configured:
        policy.write_text(json.dumps({key: config}))
    (service.store.root / "targets.json").write_text(json.dumps(value["targets"]))
    service.token = "cache-test-token"
    url = f"http://127.0.0.1:{service.server_port}{PREFIX}"
    review = {"manifest": value, "match_options_from_run": saved["id"]}
    with requests.Session() as client:
        client.headers.update(
            {
                "Authorization": "Bearer cache-test-token",
                "X-SR-Bench-Actor-ID": "alice",
                "X-SR-Bench-Actor-Role": "write",
            }
        )
        response = client.post(url + "/plans", json=review, timeout=3)
        assert response.status_code == HTTPStatus.OK, response.text
        frozen = response.json()["manifest"]
        assert frozen["benchmark_options"] == saved["manifest"]["benchmark_options"]
        submitted = client.post(url + "/runs", json={"manifest": frozen}, timeout=3)
        assert submitted.status_code == HTTPStatus.CREATED, submitted.text
        rerun = wait_run(service.store, submitted.json()["id"])
        assert rerun["status"] == "completed"
        assert rerun["manifest"]["plan_sha256"] == frozen["plan_sha256"]
        equivalent = {key: {**config, "probe_version": cache_probe.PROBE_VERSION}}
        same = client.post(
            url + "/plans",
            json={"manifest": {**value, "benchmark_options": equivalent}},
            timeout=3,
        )
        assert same.status_code == HTTPStatus.OK, same.text
        assert same.json()["plan_sha256"] == frozen["plan_sha256"]
        for changed in (
            {"thresholds": {"min_cached_prompt_ratio": 1}},
            {"evidence_ref": "other-ref"},
            {"evidence_image_tag": "other-image"},
        ):
            policy.write_text(json.dumps({key: {**config, **changed}}))
            response = client.post(url + "/plans", json=review, timeout=3)
            assert response.status_code == HTTPStatus.BAD_REQUEST
            assert (
                "Benchmark options differ from the saved run"
                in response.json()["error"]
            )
            stale = client.post(url + "/runs", json={"manifest": frozen}, timeout=3)
            assert stale.status_code == HTTPStatus.FORBIDDEN
        fresh = client.post(url + "/plans", json={"manifest": value}, timeout=3)
        assert fresh.status_code == HTTPStatus.OK
        assert (
            fresh.json()["manifest"]["benchmark_options"][key]["evidence_image_tag"]
            == "other-image"
        )
        client.headers["X-SR-Bench-Actor-ID"] = "bob"
        assert (
            client.post(url + "/plans", json=review, timeout=3).status_code
            == HTTPStatus.NOT_FOUND
        )
    assert len(provider.requests) == 2
    assert len(service.store.list()) == 2


@pytest.mark.parametrize("field", ["evidence_ref", "evidence_image_tag"])
@pytest.mark.parametrize("value", [None, "", 42, "a\nb", " leading", "a" * 257])
def test_invalid_declared_identity_is_rejected_before_dispatch(
    tmp_path: Path, provider: Provider, field: str, value: object
) -> None:
    document_value = document(root=tmp_path, provider=provider)
    document_value["benchmark_options"] = {cache_probe.BENCHMARK_ID: {field: value}}
    with pytest.raises(ValueError, match=field):
        plan(document_value)
    assert provider.requests == []


@pytest.mark.parametrize("problem", ["unpriced_usage", "cost_budget"])
def test_compatibility_does_not_override_accounting_or_budget_failures(
    tmp_path: Path, provider: Provider, service: Server, problem: str
) -> None:
    with running_provider() as backend:
        value = paired_document(root=tmp_path, router=provider, backend=backend)
        value["cost_policy"] = "require_priced"
        prices = {
            name: {"input": 1, "cached_input": 0.1, "cache_write": 2, "output": 3}
            for name in ("requested-model", "reported-model")
        }
        for target in value["targets"]:
            target["prices"] = prices
        value["targets"][0]["max_inference_calls"] = 1
        if problem == "unpriced_usage":
            raw = usage()
            raw.pop("completion_tokens")
            provider.usage_events = [raw]
        else:
            value["limits"]["max_cost_usd"] = 0.00000001
        result = run_cli(service=service, value=value)
        assert result.returncode == 2, result.stderr
        report = json.loads(result.stdout)
        assert report["status"] == "failed"
        export = report["cache_probe_compatibility"]
        assert export["status"] == "incomplete"
        assert export["validation_failures"]
        assert report["summary"]["targets"][0]["scored"] == 0
        assert report["summary"]["targets"][0]["sr_bench_score"] is None
        assert len(provider.requests) == (1 if problem == "unpriced_usage" else 0)
        assert backend.requests == []
        assert all(row["status"] is None for row in export["baseline"]["turns"])


def test_cancelled_sequence_keeps_every_native_slot_without_zero_defaults(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    with running_provider() as backend:
        provider.fault = "cancel"
        result = run_cli(
            service=service,
            value=paired_document(root=tmp_path, router=provider, backend=backend),
            detach=True,
        )
        assert result.returncode == 0, result.stderr
        run_id = json.loads(result.stdout)["id"]
        assert provider.entered.wait(timeout=5)
        response = benchmark_cli(service=service, args=["cancel", run_id])
        assert response.returncode == 0, response.stderr
        provider.release.set()
        assert wait_run(service.store, run_id)["status"] == "cancelled"
        rendered = benchmark_cli(service=service, args=["report", run_id])
        assert rendered.returncode == 0, rendered.stderr
        export = json.loads(rendered.stdout)["cache_probe_compatibility"]
        assert export["status"] == "incomplete"
        assert len(export["router"]["turns"]) == len(export["baseline"]["turns"]) == 3
        assert export["router"]["turns"][1]["transport_status"] == "cancelled"
        assert export["router"]["turns"][2]["status"] is None
        assert export["router"]["turns"][2]["response_model"] is None
        assert all(row["cached_tokens"] is None for row in export["baseline"]["turns"])
        assert backend.requests == []


def test_recovered_baseline_cannot_be_projected_as_a_complete_native_pair(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    with running_provider() as backend:
        provider.fault = "http"
        result = run_cli(
            service=service,
            value=paired_document(root=tmp_path, router=provider, backend=backend),
        )
        assert result.returncode == 2, result.stderr
        parent = json.loads(result.stdout)["run_id"]
        original_calls = service.store.calls(parent)
        path = tmp_path / "recovery.json"
        proposed = benchmark_cli(
            service=service, args=["recover-plan", parent, "--output", str(path)]
        )
        assert proposed.returncode == 0, proposed.stderr
        cells = json.loads(proposed.stdout)["eligible_cells"]
        assert cells == [
            {
                "case_id": cache_probe.BENCHMARK_ID + "/repeated-prefix",
                "target_id": "direct-backend",
            }
        ]
        recovered = benchmark_cli(
            service=service,
            args=[
                "recover",
                parent,
                "--plan",
                str(path),
                "--idempotency-key",
                "cache-baseline-recovery",
            ],
        )
        assert recovered.returncode == 0, recovered.stderr
        child = json.loads(recovered.stdout)["id"]
        assert wait_run(service.store, child)["status"] == "completed"
        rendered = benchmark_cli(service=service, args=["report", child])
        assert rendered.returncode == 0, rendered.stderr
        export = json.loads(rendered.stdout)["cache_probe_compatibility"]
        assert export["status"] == "unsupported"
        assert "router" not in export
        assert export["validation_failures"]
        assert service.store.calls(parent) == original_calls
        assert len(provider.requests) == 2
        assert len(backend.requests) == 3


class PreviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        server = self.server
        assert isinstance(server, Provider)
        server.requests.append(
            {
                "path": self.path,
                "body": json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                ),
            }
        )
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {"config_hash": server.config_hash, "selected_model": "reported-model"}
            ).encode()
        )


def test_preview_does_not_invent_live_native_cache_observations(
    tmp_path: Path, provider: Provider, service: Server
) -> None:
    provider.RequestHandlerClass = PreviewHandler
    value = document(root=tmp_path, provider=provider)
    value["mode"] = "preview"
    value["targets"][0].update(
        kind="mom",
        config_hash="fixture-config",
        preview_url=provider.base_url + "/preview",
    )
    result = run_cli(service=service, value=value)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["cache_probe_compatibility"]["status"] == "unsupported"
    assert "router" not in report["cache_probe_compatibility"]
    assert report["cache_probe_compatibility"]["validation_failures"]
    assert service.store.calls(report["run_id"]) == []
    assert [row["path"] for row in provider.requests] == ["/v1/preview"]
