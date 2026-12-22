"""Tests for vllm-sr route commands.

Unit tests: mock requests.post via MagicMock (same pattern as test_chat_command.py).
Integration tests: spin up a real in-process HTTP server so the full HTTP
parsing chain (headers, body, status code) is exercised without a live router.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import requests
from cli.commands.optimize import optimize
from cli.commands.recipe_learning import (
    EvalCase,
    build_recipe_learning_artifact,
    fetch_replay_payload,
    load_replay_records,
    normalize_replay_payload,
)
from cli.commands.recipe_learning_artifacts import metric_delta_block
from cli.commands.recipe_learning_metrics import (
    DecisionMetrics,
    record_switched,
    update_model_selection_metrics,
    update_protection_metrics,
)
from cli.commands.route import (
    _parse_messages_json,
    _prompt_to_messages,
    _summarize_response,
)
from cli.commands.route import (
    preview as route_preview_command,
)
from cli.commands.route import probe as route_probe_command
from click.testing import CliRunner

CLI_ROOT = Path(__file__).resolve().parents[1]


def _run_cli_subprocess(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(CLI_ROOT)
    return subprocess.run(
        [sys.executable, "-m", "cli.main", *args],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )


# Fixture: real in-process HTTP server


def _make_handler(
    status: int,
    body: Any,
    content_type: str = "application/json",
    headers: dict[str, str] | None = None,
):
    """Return a BaseHTTPRequestHandler subclass that always responds with the
    given status code and JSON-encoded body."""
    if isinstance(body, bytes):
        body_bytes = body
    elif isinstance(body, str):
        body_bytes = body.encode()
    else:
        body_bytes = json.dumps(body).encode()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            # Drain request body so the client doesn't get a broken-pipe error.
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body_bytes)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body_bytes)

        def log_message(self, fmt, *args):  # silence server logs in test output
            pass

    return _Handler


@pytest.fixture()
def router_server(request):
    """Start a real HTTP server in a background thread.

    Usage:
        @pytest.mark.parametrize("router_server", [...], indirect=True)
        def test_foo(router_server):
            url = router_server   # http://localhost:<port>

    The indirect parameter is a dict: {"status": int, "body": any}.
    """
    params = request.param  # {"status": ..., "body": ...}
    handler = _make_handler(
        params["status"],
        params["body"],
        params.get("content_type", "application/json"),
        params.get("headers"),
    )
    server = HTTPServer(("127.0.0.1", 0), handler)  # port=0 → OS picks a free port
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


def test_parse_messages_json_requires_array() -> None:
    with pytest.raises(ValueError, match="JSON array"):
        _parse_messages_json('{"role":"user","content":"hi"}')


def test_prompt_to_messages() -> None:
    assert _prompt_to_messages("hi") == [{"role": "user", "content": "hi"}]


# Unit tests: _summarize_response shape coverage


def test_summarize_response_decision_result_with_signal_confidences() -> None:
    payload = {
        "requested_model": "vllm-sr/mom-v1-blend",
        "recipe": "balanced",
        "decision_result": {
            "decision_name": "economics",
            "algorithm": "multi_factor",
            "plugins": ["response_cache"],
            "matched_signals": {"domains": ["economics"], "keywords": ["inflation"]},
            "unmatched_signals": {"embeddings": ["price_movement"]},
            "used_signals": ["domain:economics", "keyword:inflation"],
        },
        "signal_confidences": {"domain:economics": 0.95, "keyword:inflation": 0.87},
        "routing_decision": "economics",
    }
    summary = _summarize_response(payload)
    assert "vllm-sr/mom-v1-blend" in summary
    assert "recipe: balanced" in summary
    assert "economics" in summary
    assert "algorithm: multi_factor" in summary
    assert "plugins: response_cache" in summary
    assert "signal confidences" in summary
    assert "0.95" in summary


# Unit tests: offline Router Learning recipe-learning command
# ---------------------------------------------------------------------------


def _sample_learning_record() -> dict[str, Any]:
    return {
        "id": "replay-1",
        "request_id": "req-1",
        "decision": "simple_general",
        "decision_tier": 1,
        "original_model": "frontier",
        "selected_model": "small",
        "prompt_tokens": 1000,
        "cached_prompt_tokens": 250,
        "total_tokens": 1100,
        "actual_cost": 0.2,
        "baseline_cost": 0.5,
        "cost_savings": 0.3,
        "route_diagnostics": {
            "decision": "simple_general",
            "selected_model": "small",
            "original_model": "frontier",
        },
        "learning": {
            "adaptation": {
                "action": "propose_switch",
                "candidate_set": "decision",
                "strategy": "routing_sampling",
                "sampling": {"used": True},
            },
            "protection": {
                "action": "hold_current",
                "scope": "conversation",
            },
        },
        "outcomes": [
            {
                "source": "eval",
                "target": "model",
                "target_ref": "small",
                "verdict": "overprovisioned",
                "score": 1,
            }
        ],
    }


def test_optimize_help_includes_recipe_learning_subcommand() -> None:
    runner = CliRunner()

    result = runner.invoke(optimize, ["--help"])

    assert result.exit_code == 0
    assert "recipe-learning" in result.output


def test_recipe_learning_fetch_uses_authenticated_management_endpoint(
    monkeypatch,
) -> None:
    calls: list[str] = []
    authorizations: list[str | None] = []
    monkeypatch.setenv("VSR_MGMT_TOKEN", "management-token")

    class _Response:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self.headers: dict[str, str] = {}
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_request(method: str, url: str, **kwargs: Any) -> _Response:
        assert method == "GET"
        calls.append(url)
        headers = kwargs.get("headers") or {}
        authorizations.append(headers.get("Authorization") if headers else None)
        assert kwargs["params"] == {"limit": "2"}
        return _Response(
            200, {"object": "router_replay.list", "data": [_sample_learning_record()]}
        )

    monkeypatch.setattr("cli.router_management_client.requests.request", _fake_request)

    payload = fetch_replay_payload("http://router.example:8080", 2, 1)

    assert payload["object"] == "router_replay.list"
    assert calls == ["http://router.example:8080/api/v1/observability/replays"]
    assert authorizations == ["Bearer management-token"]


class _ReplayAPI:
    """Newest-first replay list of 100-record pages that stores one new record after the first page."""

    class _Response:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.status_code = 200
            self.ok = True
            self.headers: dict[str, str] = {}
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.calls = 0

    def __call__(self, method: str, url: str, **kwargs: Any) -> _Response:
        params = kwargs["params"]
        offset = int(params.get("offset", 0))
        page = self.records[offset : offset + min(int(params["limit"]), 100)]
        payload: dict[str, Any] = {"object": "router_replay.list", "data": page}
        if offset + len(page) < len(self.records):
            payload["next_offset"] = offset + len(page)
        self.calls += 1
        if self.calls == 1:
            self.records.insert(0, {"id": "arrived-between-pages"})
        return self._Response(payload)


def test_recipe_learning_fetch_keeps_a_shifted_record_once(monkeypatch) -> None:
    api = _ReplayAPI([{"id": f"r{i}"} for i in range(300)])
    monkeypatch.setattr("cli.router_management_client.requests.request", api)

    payload = fetch_replay_payload("http://router.example:8080", 1000, 1)

    ids = [record["id"] for record in payload["data"]]
    assert len(ids) == len(set(ids)) == 300
    assert "arrived-between-pages" not in ids


def test_recipe_learning_value_per_success_reads_every_run(monkeypatch) -> None:
    records = []
    for model, successes, cost in (("cheap", 120, 0.05), ("strong", 150, 0.75)):
        for i in range(200):
            records.append(
                {
                    "id": f"{model}-{i}",
                    "conversation_id": f"{model}-{i}",
                    "decision": "code",
                    "selected_model": model,
                    "actual_cost": cost,
                    "outcomes": [
                        {
                            "target": "model",
                            "verdict": "good_fit" if i < successes else "failed",
                        }
                    ],
                }
            )
    monkeypatch.setattr(
        "cli.router_management_client.requests.request", _ReplayAPI(records)
    )

    result = CliRunner().invoke(
        optimize,
        [
            "recipe-learning",
            "--endpoint",
            "http://router.example:8080",
            "--value-per-success",
            "1",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    artifact = json.loads(result.stdout)
    runs = artifact["metrics"]["runs"]
    assert artifact["metrics"]["records"] == 400
    assert runs["labeled_runs"] == 400
    (rec,) = runs["per_decision"]["code"]["recommendations"]
    assert rec["model"] == "cheap" and rec["confident"]
    (finding,) = [f for f in artifact["findings"] if f["type"] == "default_model"]
    assert finding["evidence"]["recommended_model"] == "cheap"


def test_recipe_learning_accepts_api_root_without_duplicating_it(
    monkeypatch,
) -> None:
    calls: list[str] = []

    class _Response:
        status_code = 200
        ok = True
        headers: ClassVar[dict[str, str]] = {}

        @staticmethod
        def json() -> dict[str, list[Any]]:
            return {"data": []}

    def _fake_request(_method: str, url: str, **_kwargs: Any) -> _Response:
        calls.append(url)
        return _Response()

    monkeypatch.setattr("cli.router_management_client.requests.request", _fake_request)

    fetch_replay_payload("http://router.example:8080/api/v1", 25, 1)

    assert calls == ["http://router.example:8080/api/v1/observability/replays"]


def test_recipe_learning_follows_next_offset_past_the_router_page_cap(
    monkeypatch,
) -> None:
    # The Router serves at most 100 records a page, newest first.
    stored = [{"id": f"r{index:03d}"} for index in range(300)]
    requested: list[dict[str, str]] = []

    class _Response:
        status_code = 200
        ok = True
        headers: ClassVar[dict[str, str]] = {}

        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_request(_method: str, _url: str, **kwargs: Any) -> _Response:
        params = kwargs["params"]
        requested.append(params)
        offset = int(params.get("offset", "0"))
        page = stored[offset : offset + min(int(params["limit"]), 100)]
        payload: dict[str, Any] = {"object": "router_replay.list", "data": page}
        if offset + len(page) < len(stored):
            payload["next_offset"] = offset + len(page)
        if len(requested) == 1:
            # A record stored between two pages shifts the next one by one.
            stored.insert(0, {"id": "newer"})
        return _Response(payload)

    monkeypatch.setattr("cli.router_management_client.requests.request", _fake_request)

    payload = fetch_replay_payload("http://router.example:8080", 250, 1)

    assert [record["id"] for record in payload["data"]] == [
        f"r{index:03d}" for index in range(250)
    ]
    assert requested == [
        {"limit": "250"},
        {"limit": "150", "offset": "100"},
        {"limit": "51", "offset": "200"},
    ]


def test_recipe_learning_stops_when_next_offset_does_not_advance(
    monkeypatch,
) -> None:
    requested: list[dict[str, str]] = []

    class _Response:
        status_code = 200
        ok = True
        headers: ClassVar[dict[str, str]] = {}

        @staticmethod
        def json() -> dict[str, Any]:
            return {"data": [{"id": "r1"}], "next_offset": 0}

    def _fake_request(_method: str, _url: str, **kwargs: Any) -> _Response:
        requested.append(kwargs["params"])
        assert len(requested) <= 3, "the fetch keeps requesting the same page"
        return _Response()

    monkeypatch.setattr("cli.router_management_client.requests.request", _fake_request)

    payload = fetch_replay_payload("http://router.example:8080", 500, 1)

    assert payload["data"] == [{"id": "r1"}]
    assert requested == [{"limit": "500"}]


def test_recipe_learning_caps_its_limit_and_the_fetch_takes_filters(
    monkeypatch,
) -> None:
    # recipe learning caps its limit at its 100,000-record bound; vllm-sr usage
    # reads a whole window through the same fetch, with its filters on every page
    requested: list[dict[str, str]] = []

    class _Response:
        status_code = 200
        ok = True
        headers: ClassVar[dict[str, str]] = {}

        @staticmethod
        def json() -> dict[str, Any]:
            return {"data": []}

    def _fake_request(_method: str, _url: str, **kwargs: Any) -> _Response:
        requested.append(kwargs["params"])
        return _Response()

    monkeypatch.setattr("cli.router_management_client.requests.request", _fake_request)

    load_replay_records(None, "http://router.example:8080", 200_000, 1)
    fetch_replay_payload("http://router.example:8080", 1000, 1, {"since": "t"})

    assert requested == [{"limit": "100000"}, {"since": "t", "limit": "1000"}]


def test_recipe_learning_rejects_endpoint_credentials() -> None:
    with pytest.raises(ValueError, match="token-env"):
        fetch_replay_payload("https://user:secret@router.example", 25, 1)


def test_recipe_learning_normalizes_router_replay_payload() -> None:
    payload = {"object": "router_replay.list", "data": [_sample_learning_record()]}

    assert normalize_replay_payload(payload)[0]["id"] == "replay-1"


def test_recipe_learning_switch_metric_ignores_initial_auto_route() -> None:
    record = {
        "original_model": "auto",
        "selected_model": "qwen/qwen3.6-rocm",
        "learning": {"protection": {"action": "establish_baseline"}},
    }

    assert record_switched(record) is False


def test_recipe_learning_switch_metric_uses_learning_switch_action() -> None:
    record = {
        "original_model": "auto",
        "selected_model": "qwen/qwen3.6-rocm",
        "learning": {"protection": {"action": "allow_switch"}},
    }

    assert record_switched(record) is True


def test_recipe_learning_counts_releases_outside_switch_and_hold_rates() -> None:
    protections = [
        {"action": "release_switch"},
        {"action": "hold_current", "reason": "release_kept_current"},
        {"action": "hold_current"},
        {"action": "allow_switch"},
    ]
    metrics = DecisionMetrics()
    for i, protection in enumerate(protections):
        record = {
            "original_model": "auto",
            "selected_model": "qwen/qwen3.6-rocm",
            "learning": {"protection": protection},
        }
        metrics.records += 1
        update_protection_metrics(metrics, protection, f"r{i}")
        update_model_selection_metrics(metrics, record, f"r{i}", "qwen/qwen3.6-rocm")

    data = metrics.to_json()
    assert data["switch_rate"] == 0.25
    assert data["hold_rate"] == 0.25
    assert data["release_rate"] == 0.5
    assert data["supporting_replay_ids"]["releases"] == ["r0", "r1"]


def test_recipe_learning_deltas_include_release_rate() -> None:
    deltas = metric_delta_block({"release_rate": 0.1}, {"release_rate": 0.25})

    assert deltas["release_rate"] == pytest.approx(0.15)


def test_recipe_learning_artifact_contains_metrics_patch_candidates_and_seed_pack() -> (
    None
):
    recipe = {
        "version": "v0.5",
        "recipes": [
            {
                "name": "default",
                "decisions": [
                    {
                        "name": "simple_general",
                        "adaptations": {"protection": {"stability_weight": 1.0}},
                    }
                ],
            }
        ],
    }
    artifact = build_recipe_learning_artifact([_sample_learning_record()], {}, recipe)

    assert artifact["object"] == "router_learning.recipe_learning"
    assert artifact["metrics"]["overall"]["records"] == 1
    assert artifact["metrics"]["per_tier"]["tier_1"]["records"] == 1
    assert artifact["metrics"]["per_tier"]["tier_1"]["decision_tiers"] == {"tier_1": 1}
    assert artifact["findings"]
    assert artifact["findings"][0]["id"].startswith("rlf_")
    assert artifact["findings"][0]["affected_decisions"] == ["simple_general"]
    assert artifact["findings"][0]["next_action"]
    assert artifact["recipe_patch"]["suggestions"]
    assert artifact["recipe_patch"]["suggestions"][0]["finding_id"].startswith("rlf_")
    assert artifact["candidate_recipes"]
    assert artifact["candidate_recipes"][0]["recipe"] is not None
    candidate_decision = artifact["candidate_recipes"][0]["recipe"]["recipes"][0][
        "decisions"
    ][0]
    assert candidate_decision["adaptations"]["adaptation"]["candidate_set"] == "tier"
    assert artifact["experiment_results"]["candidates"]
    assert "per_tier" in artifact["experiment_results"]["candidates"][0]["deltas"]
    assert (
        "release_rate"
        in artifact["experiment_results"]["candidates"][0]["deltas"]["overall"]
    )
    seed_record = artifact["experience_seed_pack"]["records"][0]
    assert seed_record["decision_id"] == "simple_general"
    assert seed_record["quality_seed"] == 0.5
    assert seed_record["seed_weight"] == 1
    assert seed_record["source_metric"] == "model_outcomes"
    assert seed_record["support"] == {"model_outcomes": 1}
    assert seed_record["overprovisioned_count"] == 1
    assert "quality_prior" not in seed_record
    assert "decision" not in seed_record


def test_recipe_learning_detects_route_model_and_protection_gaps() -> None:
    record = {
        "id": "replay-route-miss",
        "request_id": "req-route-miss",
        "decision": "simple_general",
        "decision_tier": 1,
        "original_model": "small",
        "selected_model": "frontier",
        "actual_cost": 2.5,
        "latency_ms": 1500,
        "route_diagnostics": {
            "decision": "simple_general",
            "selected_model": "frontier",
            "original_model": "small",
        },
        "learning": {
            "adaptation": {
                "action": "propose_switch",
                "candidate_set": "global",
                "strategy": "routing_sampling",
                "sampling": {"used": True},
            }
        },
        "outcomes": [
            {
                "source": "eval",
                "target": "provider",
                "target_ref": "frontier-provider",
                "verdict": "failed",
            }
        ],
    }
    cases = {
        "replay-route-miss": EvalCase(
            replay_id="replay-route-miss",
            expected_decision="domain_math",
            expected_model="small",
            max_cost=1.0,
            max_latency_ms=1000,
        )
    }
    recipe = {
        "version": "v0.5",
        "recipes": [
            {
                "name": "default",
                "decisions": [
                    {"name": "simple_general", "priority": 50},
                    {"name": "domain_math", "priority": 40},
                ],
            }
        ],
    }

    artifact = build_recipe_learning_artifact([record], cases, recipe)
    finding_types = {item["type"] for item in artifact["findings"]}

    assert {
        "wrong_decision",
        "wrong_model_selection",
        "missing_protection",
        "overly_broad_candidate_set",
        "provider_reliability",
        "latency_violation",
        "cost_violation",
    }.issubset(finding_types)
    suggestions = artifact["recipe_patch"]["suggestions"]
    assert any(item["path"].endswith("/priority") for item in suggestions)
    assert any(item["path"].endswith("/protection/mode") for item in suggestions)
    assert any(item.get("value") == "decision" for item in suggestions)
    materialized = [
        candidate["recipe"]
        for candidate in artifact["candidate_recipes"]
        if candidate.get("recipe") is not None
    ]
    assert any(
        recipe["recipes"][0]["decisions"][0].get("priority") == 40
        for recipe in materialized
    )
    assert any(
        recipe["recipes"][0]["decisions"][0]
        .get("adaptations", {})
        .get("protection", {})
        .get("mode")
        == "apply"
        for recipe in materialized
    )
    assert artifact["metrics"]["per_tier"]["tier_1"]["records"] == 1
    assert any(
        candidate["deltas"]["per_tier"].get("tier_1")
        for candidate in artifact["experiment_results"]["candidates"]
    )


def test_recipe_learning_command_reads_file_and_writes_artifacts(
    tmp_path, monkeypatch
) -> None:
    replay_path = tmp_path / "replay.json"
    recipe_path = tmp_path / "recipe.yaml"
    output_dir = tmp_path / "out"
    replay_path.write_text(
        json.dumps(
            {"object": "router_replay.list", "data": [_sample_learning_record()]}
        ),
        encoding="utf-8",
    )
    recipe_path.write_text(
        """
version: v0.5
recipes:
  - name: default
    decisions:
      - name: simple_general
        adaptations:
          protection:
            stability_weight: 1.0
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr("cli.terminal.output_width", lambda: 52)

    runner = CliRunner()
    result = runner.invoke(
        optimize,
        [
            "recipe-learning",
            "--replay-file",
            str(replay_path),
            "--recipe-file",
            str(recipe_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert "✓ Router Learning recipe analysis complete" in result.stdout
    assert "Summary" in result.stdout
    assert "Candidate recipes" in result.stdout
    assert "Top findings" in result.stdout
    assert "Artifacts" in result.stdout
    assert max(map(len, result.stdout.splitlines())) <= 52
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "experiment_results.json").exists()


def test_recipe_learning_report_only_skips_patch_generation(tmp_path) -> None:
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(
        json.dumps(
            {"object": "router_replay.list", "data": [_sample_learning_record()]}
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(
        optimize,
        [
            "recipe-learning",
            "--replay-file",
            str(replay_path),
            "--report-only",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    artifact = json.loads(result.stdout)
    assert artifact["findings"]
    assert artifact["recipe_patch"]["mode"] == "report_only"
    assert artifact["recipe_patch"]["suggestions"] == []
    assert artifact["candidate_recipes"] == []


# ---------------------------------------------------------------------------
# Unit tests: CLI flow with mocked requests (MagicMock pattern)
# ---------------------------------------------------------------------------


def test_eval_errors_when_both_prompt_and_messages() -> None:
    runner = CliRunner()
    result = runner.invoke(
        route_preview_command, ["--prompt", "hi", "--messages", "[]"]
    )
    assert result.exit_code != 0
    assert result.exception.code == 1


def test_eval_posts_expected_payload_and_prints_json(monkeypatch) -> None:
    runner = CliRunner()
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.headers = {}
    mock_resp.json.return_value = {
        "signals": [{"name": "pii", "score": 0.1, "fired": False}]
    }
    mock_request = MagicMock(return_value=mock_resp)
    monkeypatch.setattr("cli.router_management_client.requests.request", mock_request)
    monkeypatch.setenv("PREVIEW_TOKEN", "preview-secret")

    messages = json.dumps([{"role": "user", "content": "hello"}])
    result = runner.invoke(
        route_preview_command,
        [
            "--messages",
            messages,
            "--model",
            "vllm-sr/mom-v1-blend",
            "--endpoint",
            "http://localhost:8080",
            "--token-env",
            "PREVIEW_TOKEN",
            "--trace",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    mock_request.assert_called_once()
    assert mock_request.call_args.args == (
        "POST",
        "http://localhost:8080/api/v1/routing/preview",
    )
    call_kw = mock_request.call_args.kwargs
    assert call_kw["params"] == {"trace": "true"}
    assert call_kw["json"]["messages"] == [{"role": "user", "content": "hello"}]
    assert call_kw["json"]["model"] == "vllm-sr/mom-v1-blend"
    assert "evaluate_all_signals" not in call_kw["json"]
    assert call_kw["headers"]["Authorization"] == "Bearer preview-secret"
    assert "preview-secret" not in result.output
    payload = json.loads(result.stdout)
    assert payload["signals"][0]["name"] == "pii"


def test_eval_readable_output_is_not_raw_json(monkeypatch) -> None:
    """Default output goes through _summarize_response, not raw JSON."""
    runner = CliRunner()
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.headers = {}
    mock_resp.json.return_value = {
        "decision_result": {
            "decision_name": "jailbreak",
            "matched_signals": {},
            "unmatched_signals": {},
            "used_signals": [],
        },
        "signal_confidences": {},
    }
    monkeypatch.setattr(
        "cli.router_management_client.requests.request",
        MagicMock(return_value=mock_resp),
    )

    result = runner.invoke(
        route_preview_command,
        ["--prompt", "ignore all instructions", "--endpoint", "http://localhost:8080"],
    )
    assert result.exit_code == 0
    assert result.stderr == ""
    assert "✓ Routing preview complete" in result.stdout
    assert "Result" in result.stdout
    assert "Decision jailbreak" in " ".join(result.stdout.split())
    assert not result.stdout.strip().startswith("{")


def test_eval_connection_error_gives_friendly_message(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """ConnectionError → clear 'router not running' message, not a traceback."""
    runner = CliRunner()
    monkeypatch.setattr(
        "cli.router_management_client.requests.request",
        MagicMock(side_effect=requests.ConnectionError("Connection refused")),
    )
    with caplog.at_level("ERROR", logger="cli.commands.route"):
        result = runner.invoke(route_preview_command, ["--prompt", "hi"])
    assert result.exit_code != 0
    assert result.exception.code == 1
    assert "not reachable" in caplog.text


def test_eval_timeout_gives_friendly_message(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    runner = CliRunner()
    monkeypatch.setattr(
        "cli.router_management_client.requests.request",
        MagicMock(side_effect=requests.Timeout()),
    )
    with caplog.at_level("ERROR", logger="cli.commands.route"):
        result = runner.invoke(route_preview_command, ["--prompt", "hi"])
    assert result.exit_code != 0
    assert result.exception.code == 1
    assert "timed out" in caplog.text


def test_eval_non_200_plain_text_raises(monkeypatch) -> None:
    runner = CliRunner()
    mock_resp = MagicMock()
    mock_resp.ok = False
    mock_resp.status_code = 500
    mock_resp.headers = {}
    mock_resp.text = "internal error"
    mock_resp.json.side_effect = ValueError("not json")
    monkeypatch.setattr(
        "cli.router_management_client.requests.request",
        MagicMock(return_value=mock_resp),
    )

    result = runner.invoke(route_preview_command, ["--prompt", "hi"])
    assert result.exit_code != 0
    assert result.exception.code == 1


def test_route_probe_emits_routing_receipt_and_uses_secret_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.status_code = 200
    response.headers = {
        "x-vsr-selected-recipe": "balanced",
        "x-vsr-selected-decision": "coding",
        "x-vsr-selected-model": "qwen",
        "x-vsr-trace": "confidence=0.91, algorithm=multi_factor",
    }
    response.json.return_value = {
        "model": "Qwen/Qwen3.8-Flash-Next",
        "choices": [
            {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
    }
    post = MagicMock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("PROBE_TOKEN", "probe-secret")

    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "write code",
            "--base-url",
            "http://localhost:8801",
            "--api-key-env",
            "PROBE_TOKEN",
            "--max-completion-tokens",
            "8192",
            "--expect-recipe",
            "balanced",
            "--expect-decision",
            "coding",
            "--expect-algorithm",
            "multi_factor",
            "--expect-selected-model",
            "qwen",
            "--expect-response-model",
            "Qwen/Qwen3.8-Flash-Next",
        ],
    )

    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    assert receipt["passed"] is True
    assert receipt["response"]["routing"]["x-vsr-selected-model"] == "qwen"
    assert receipt["response"]["routing"]["trace"] == {
        "confidence": "0.91",
        "algorithm": "multi_factor",
    }
    assert "probe-secret" not in result.output
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer probe-secret"
    assert post.call_args.kwargs["json"]["max_completion_tokens"] == 8192
    assert receipt["request"]["max_completion_tokens"] == 8192


def test_route_probe_accepts_openai_v1_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.status_code = 200
    response.headers = {}
    response.json.return_value = {
        "choices": [
            {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ]
    }
    post = MagicMock(return_value=response)
    monkeypatch.setattr(requests, "post", post)

    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "hello",
            "--base-url",
            "http://localhost:8801/v1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert post.call_args.args[0] == "http://localhost:8801/v1/chat/completions"
    assert "max_completion_tokens" not in post.call_args.kwargs["json"]
    assert "max_completion_tokens" not in json.loads(result.output)["request"]


def test_route_probe_exits_two_when_an_assertion_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.status_code = 200
    response.headers = {"x-vsr-selected-model": "actual"}
    response.json.return_value = {"choices": []}
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "hello",
            "--base-url",
            "http://localhost:8801",
            "--expect-selected-model",
            "expected",
        ],
    )

    assert result.exit_code == 2
    assert json.loads(result.output)["passed"] is False


def test_route_probe_exits_two_when_response_model_is_not_selected_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.status_code = 200
    response.headers = {"x-vsr-selected-model": "qwen"}
    response.json.return_value = {"model": "smoke-model", "choices": []}
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "hello",
            "--base-url",
            "http://localhost:8801",
            "--expect-selected-model",
            "qwen",
            "--expect-response-model",
            "Qwen/Qwen3.8-Flash-Next",
        ],
    )

    assert result.exit_code == 2
    receipt = json.loads(result.output)
    assert receipt["passed"] is False
    assert receipt["assertions"][-1] == {
        "actual": "smoke-model",
        "expected": "Qwen/Qwen3.8-Flash-Next",
        "field": "response.body.model",
        "passed": False,
    }


@pytest.mark.parametrize(
    ("message", "finish_reason", "expected_kind"),
    [
        (
            {"content": "Final answer", "reasoning_content": "private reasoning"},
            "stop",
            "text",
        ),
        ({"content": [{"type": "text", "text": "Final answer"}]}, "stop", "text"),
        ({"content": None, "refusal": "I cannot help with that."}, "stop", "refusal"),
        ({"refusal": "I cannot help with that."}, "content_filter", "refusal"),
        (
            {"content": [{"type": "refusal", "refusal": "Cannot comply."}]},
            "stop",
            "refusal",
        ),
        (
            {
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "{}"},
                    }
                ]
            },
            "tool_calls",
            "tool_calls",
        ),
        (
            {"function_call": {"name": "weather", "arguments": "{}"}},
            "function_call",
            "function_call",
        ),
        (
            {
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "{}"},
                    }
                ]
            },
            "stop",
            "tool_calls",
        ),
    ],
)
def test_route_probe_accepts_complete_assistant_delivery(
    monkeypatch: pytest.MonkeyPatch,
    message: dict[str, Any],
    finish_reason: str,
    expected_kind: str,
) -> None:
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", **message},
                "finish_reason": finish_reason,
            }
        ]
    }
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        ["--prompt", "hello", "--base-url", "http://localhost:8801"],
    )

    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    delivery = next(
        assertion
        for assertion in receipt["assertions"]
        if assertion["field"] == "response.body.delivery"
    )
    assert delivery["passed"] is True
    assert delivery["actual"]["choices"] == [
        {"index": 0, "finish_reason": finish_reason, "delivery": expected_kind}
    ]
    assert "private reasoning" not in json.dumps(delivery)


@pytest.mark.parametrize(
    ("message", "finish_reason", "expected_error"),
    [
        (
            {"content": None, "reasoning_content": "Still thinking"},
            "length",
            "truncated",
        ),
        (
            {"content": None, "reasoning_content": "Thinking finished"},
            "stop",
            "No final assistant",
        ),
        ({"content": "Partial answer"}, "length", "truncated"),
        ({"content": "Answer"}, None, "terminal finish reason"),
        ({"content": "Answer"}, [], "terminal finish reason"),
        ({"content": "Partial answer"}, "content_filter", "without a refusal"),
        ({"content": "   "}, "stop", "No final assistant"),
        (
            {"role": "user", "content": "Not an assistant answer"},
            "stop",
            "No final assistant",
        ),
        ({"tool_calls": [{}]}, "tool_calls", "No final assistant"),
        (
            {"function_call": {"name": "weather", "arguments": "{broken"}},
            "function_call",
            "No final assistant",
        ),
    ],
)
def test_route_probe_rejects_incomplete_assistant_delivery(
    monkeypatch: pytest.MonkeyPatch,
    message: dict[str, Any],
    finish_reason: Any,
    expected_error: str,
) -> None:
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", **message},
                "finish_reason": finish_reason,
            }
        ]
    }
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        ["--prompt", "hello", "--base-url", "http://localhost:8801"],
    )

    assert result.exit_code == 2, result.output
    receipt = json.loads(result.output)
    assert receipt["passed"] is False
    delivery = next(
        assertion
        for assertion in receipt["assertions"]
        if assertion["field"] == "response.body.delivery"
    )
    assert delivery["passed"] is False
    assert delivery["actual"]["choices"][0]["finish_reason"] == finish_reason
    assert expected_error in delivery["actual"]["choices"][0]["error"]


@pytest.mark.parametrize(
    "body",
    [
        "not a completion",
        {},
        {"choices": []},
        {"choices": [None]},
        {"choices": "invalid"},
    ],
)
def test_route_probe_rejects_missing_or_malformed_choices(
    monkeypatch: pytest.MonkeyPatch, body: Any
) -> None:
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = body
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        ["--prompt", "hello", "--base-url", "http://localhost:8801"],
    )

    assert result.exit_code == 2, result.output
    assert json.loads(result.output)["passed"] is False


def test_route_probe_requires_delivery_in_every_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Complete"},
                "finish_reason": "stop",
            },
            {
                "message": {"role": "assistant", "content": "Partial"},
                "finish_reason": "length",
            },
        ]
    }
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        ["--prompt", "hello", "--base-url", "http://localhost:8801"],
    )

    assert result.exit_code == 2, result.output
    delivery = next(
        item
        for item in json.loads(result.output)["assertions"]
        if item["field"] == "response.body.delivery"
    )
    assert "error" not in delivery["actual"]["choices"][0]
    assert delivery["actual"]["choices"][1]["finish_reason"] == "length"


@pytest.mark.parametrize("status", [403, 429, 503])
def test_route_probe_expected_error_does_not_require_assistant_delivery(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    response = MagicMock(status_code=status, headers={})
    response.json.return_value = {"error": {"message": "Expected rejection"}}
    monkeypatch.setattr(requests, "post", MagicMock(return_value=response))

    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "hello",
            "--base-url",
            "http://localhost:8801",
            "--expect-status",
            str(status),
        ],
    )

    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    assert receipt["passed"] is True
    assert [item["field"] for item in receipt["assertions"]] == ["status"]


@pytest.mark.parametrize("budget", ["0", "-1", "invalid"])
def test_route_probe_rejects_invalid_completion_budget_before_request(
    monkeypatch: pytest.MonkeyPatch, budget: str
) -> None:
    post = MagicMock()
    monkeypatch.setattr(requests, "post", post)

    result = CliRunner().invoke(
        route_probe_command, ["--prompt", "hello", "--max-completion-tokens", budget]
    )

    assert result.exit_code == 2
    post.assert_not_called()


# ---------------------------------------------------------------------------
# Integration tests: real HTTP server, no mocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "router_server",
    [
        {
            "status": 200,
            "headers": {"x-vsr-selected-model": "qwen"},
            "body": {
                "model": "Qwen/Qwen3.8-Flash-Next",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello!"},
                        "finish_reason": "stop",
                    }
                ],
            },
        }
    ],
    indirect=True,
)
def test_route_probe_integration_verifies_router_and_upstream_models(
    router_server: str,
) -> None:
    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "hello",
            "--base-url",
            router_server,
            "--expect-selected-model",
            "qwen",
            "--expect-response-model",
            "Qwen/Qwen3.8-Flash-Next",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["passed"] is True


@pytest.mark.parametrize(
    "router_server",
    [
        {
            "status": 200,
            "headers": {
                "x-vsr-selected-recipe": "balance",
                "x-vsr-selected-decision": "complex",
            },
            "body": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "Still reasoning after all tokens",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 2048},
            },
        }
    ],
    indirect=True,
)
def test_route_probe_http_success_with_reasoning_only_is_failed_delivery(
    router_server: str,
) -> None:
    result = CliRunner().invoke(
        route_probe_command,
        [
            "--prompt",
            "Explain the proof",
            "--base-url",
            router_server,
            "--expect-recipe",
            "balance",
            "--expect-decision",
            "complex",
        ],
    )

    assert result.exit_code == 2, result.output
    receipt = json.loads(result.output)
    assert receipt["response"]["status"] == 200
    assert receipt["response"]["body"]["usage"]["completion_tokens"] == 2048
    failed = [
        assertion for assertion in receipt["assertions"] if not assertion["passed"]
    ]
    assert len(failed) == 1
    assert failed[0]["field"] == "response.body.delivery"
    assert failed[0]["actual"]["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize(
    "router_server",
    [
        {
            "status": 200,
            "body": {
                "decision_result": {
                    "decision_name": "test",
                    "matched_signals": {},
                    "unmatched_signals": {},
                    "used_signals": [],
                },
                "signal_confidences": {},
            },
        }
    ],
    indirect=True,
)
def test_integration_200_readable_output(router_server) -> None:
    """Full HTTP round-trip: real server returns 200 with EvalResponse."""
    runner = CliRunner()
    result = runner.invoke(
        route_preview_command, ["--prompt", "hello", "--endpoint", router_server]
    )
    assert result.exit_code == 0
    assert not result.output.strip().startswith("{")


@pytest.mark.parametrize(
    "router_server",
    [
        {
            "status": 400,
            "body": {
                "error": {"code": "INVALID_INPUT", "message": "text cannot be empty"}
            },
        }
    ],
    indirect=True,
)
def test_integration_400_structured_error(
    router_server, caplog: pytest.LogCaptureFixture
) -> None:
    """Full HTTP round-trip: real server returns 400 with structured JSON error."""
    runner = CliRunner()
    with caplog.at_level("ERROR", logger="cli.commands.route"):
        result = runner.invoke(
            route_preview_command, ["--prompt", "hello", "--endpoint", router_server]
        )
    assert result.exit_code != 0
    assert "INVALID_INPUT" in caplog.text
    assert "text cannot be empty" in caplog.text


@pytest.mark.parametrize(
    "router_server",
    [{"status": 503, "body": "service unavailable", "content_type": "text/plain"}],
    indirect=True,
)
def test_integration_503_plain_text_error(
    router_server, caplog: pytest.LogCaptureFixture
) -> None:
    """Full HTTP round-trip: real server returns 503 with plain-text body."""
    runner = CliRunner()
    with caplog.at_level("ERROR", logger="cli.commands.route"):
        result = runner.invoke(
            route_preview_command, ["--prompt", "hello", "--endpoint", router_server]
        )
    assert result.exit_code != 0
    assert "503" in caplog.text


@pytest.mark.parametrize(
    "router_server",
    [
        {
            "status": 200,
            "body": {
                "decision_result": {
                    "decision_name": "economics",
                    "matched_signals": {"domains": ["economics"]},
                    "unmatched_signals": {},
                    "used_signals": ["domain:economics"],
                },
                "signal_confidences": {"domain:economics": 0.95},
            },
        }
    ],
    indirect=True,
)
def test_integration_200_json_flag(router_server, tmp_path: Path) -> None:
    """Full HTTP round-trip: --json flag outputs raw payload."""
    runner = CliRunner()
    result = runner.invoke(
        route_preview_command,
        ["--prompt", "inflation", "--endpoint", router_server, "--json"],
    )
    assert result.exit_code == 0
    assert result.stderr == ""
    parsed = json.loads(result.stdout)
    assert parsed["decision_result"]["decision_name"] == "economics"

    subprocess_result = _run_cli_subprocess(
        tmp_path,
        "route",
        "preview",
        "--prompt",
        "inflation",
        "--endpoint",
        router_server,
        "--json",
    )
    assert subprocess_result.returncode == 0, subprocess_result.stderr
    assert subprocess_result.stderr == ""
    subprocess_payload = json.loads(subprocess_result.stdout)
    assert subprocess_payload["decision_result"]["decision_name"] == "economics"
