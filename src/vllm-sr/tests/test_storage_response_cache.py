"""Tests for ``vllm-sr storage response-cache``.

The command manages the router's response cache via:
- GET /api/v1/storage/response-cache/capabilities
- GET /api/v1/storage/response-cache/stats
- GET /api/v1/storage/response-cache/health
- POST /api/v1/storage/response-cache/flush
- POST /api/v1/storage/response-cache/invalidate
"""

from __future__ import annotations

import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import click
import pytest
from click.testing import CliRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

main = importlib.import_module("cli.main").main
management_client = importlib.import_module("cli.router_management_client")

_PARTITION_KEYS = (
    "recipe",
    "decision",
    "request_model",
    "selected_model",
    "protocol",
    "namespace",
    "epoch",
)

_SAMPLE_CAPABILITIES = {
    "backend": "redis",
    "exact": True,
    "semantic": True,
    "per_entry_ttl": True,
    "stats": True,
    "invalidate": True,
    "flush": True,
    "shared": True,
    "consistency_model": "eventual",
}
_SAMPLE_HEALTH = {"status": "healthy", "capabilities": _SAMPLE_CAPABILITIES}
_SAMPLE_STATS = {
    "total_entries": 120,
    "hit_count": 48,
    "miss_count": 52,
    "hit_ratio": 0.48,
    "exact_hit_count": 32,
    "semantic_hit_count": 16,
    "l1_hit_count": 20,
    "l2_hit_count": 28,
    "l1_entries": 60,
    "singleflight_waiters": 0,
    "invalidation_count": 3,
    "stale_miss_count": 4,
    "fail_open_count": 2,
}
_GET_SAMPLES = {
    "/api/v1/storage/response-cache/capabilities": _SAMPLE_CAPABILITIES,
    "/api/v1/storage/response-cache/stats": _SAMPLE_STATS,
    "/api/v1/storage/response-cache/health": _SAMPLE_HEALTH,
}

_CORE_PARTITION = {
    "recipe": "default",
    "decision": "route",
    "request_model": "vllm-sr/auto",
    "selected_model": "qwen-2.5",
    "protocol": "openai.chat.v1:body",
}
_FULL_PARTITION = {
    "recipe": "code-fast",
    "decision": "decision-1",
    "request_model": "gpt-4o",
    "selected_model": "qwen-2.5",
    "protocol": "openai.chat.v1:body",
    "namespace": "team-a",
    "epoch": "v2",
}


def _partition_args(partition: dict[str, str]) -> list[str]:
    return [
        token
        for key, value in partition.items()
        for token in (f"--{key.replace('_', '-')}", value)
    ]


_CORE_ARGS = _partition_args(_CORE_PARTITION)
_FULL_ARGS = _partition_args(_FULL_PARTITION)


def _partition_key(partition: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(partition.get(key, "")) for key in _PARTITION_KEYS)


def _invoke(mock_router: Any, *args: str, input_text: str | None = None) -> Any:
    return CliRunner().invoke(
        main,
        ["storage", "response-cache", *args, "--endpoint", mock_router.base_url],
        input=input_text,
    )


@pytest.fixture()
def mock_router():
    """In-process mocked Router management HTTP server with exact-partition epochs."""
    lock = threading.Lock()
    state: dict[str, Any] = {
        "global_epoch": 0,
        "partition_epochs": {},
        "entries": {},
        "requests": [],
        "forced_error": None,
        "count_unknown": True,
        "fixed_counts": (0, 0),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _record(self, method: str, body: dict[str, Any] | None) -> bool:
            with lock:
                state["requests"].append(
                    {
                        "method": method,
                        "path": self.path,
                        "headers": dict(self.headers),
                        "json": body,
                    }
                )
                forced = state["forced_error"]
            if forced is not None:
                self._send_json(forced[0], forced[1])
                return True
            return False

        def do_GET(self) -> None:
            if not self._record("GET", None):
                self._send_json(200, _GET_SAMPLES[self.path])

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = (
                json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            )
            if self._record("POST", payload):
                return

            partition = (payload.get("selector") or {}).get("partition")
            is_invalidate = self.path.endswith("/invalidate")
            dry_run = bool(payload.get("dry_run", True)) if is_invalidate else False

            with lock:
                if not dry_run:
                    if partition is None:
                        state["global_epoch"] += 1
                    else:
                        pkey = _partition_key(partition)
                        state["partition_epochs"][pkey] = (
                            state["partition_epochs"].get(pkey, 0) + 1
                        )
                matched, deleted = state["fixed_counts"]
                count_unknown = state["count_unknown"]

            resp: dict[str, Any] = {
                "dry_run": dry_run,
                "matched_estimate": matched,
                "deleted": 0 if dry_run else deleted,
            }
            if count_unknown:
                resp["count_unknown"] = True
            self._send_json(200, resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    server.base_url = f"http://{host}:{port}"
    server.state = state

    def _entry_key(partition: dict[str, Any], fingerprint: str) -> tuple[Any, ...]:
        pkey = _partition_key(partition)
        return (
            pkey,
            state["global_epoch"],
            state["partition_epochs"].get(pkey, 0),
            fingerprint,
        )

    def _store(partition: dict[str, Any], fingerprint: str, body: str) -> None:
        with lock:
            state["entries"][_entry_key(partition, fingerprint)] = body

    def _lookup(partition: dict[str, Any], fingerprint: str) -> str | None:
        with lock:
            return state["entries"].get(_entry_key(partition, fingerprint))

    server.store = _store
    server.lookup = _lookup
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_response_cache_help_and_exact_partition_docs():
    runner = CliRunner()
    storage_help = runner.invoke(main, ["storage", "--help"])
    assert storage_help.exit_code == 0
    assert "response-cache" in storage_help.output

    for subcommand in ("invalidate", "flush"):
        result = runner.invoke(
            main, ["storage", "response-cache", subcommand, "--help"]
        )
        assert result.exit_code == 0
        assert "exact partition key" in result.output
        assert "openai.chat.v1:body" in result.output


@pytest.mark.parametrize(
    ("subcommand", "expected_snippets"),
    [
        (
            "capabilities",
            [
                "Response cache capabilities",
                "Backend            redis",
                "Exact              true",
                "Semantic           true",
                "Per-entry TTL      true",
                "Consistency model  eventual",
            ],
        ),
        (
            "stats",
            [
                "Response cache statistics",
                "Total entries         120",
                "Hit count             48",
                "Miss count            52",
                "Hit ratio             0.48",
                "Exact hit count       32",
                "Semantic hit count    16",
                "L1 hit count          20",
                "L2 hit count          28",
                "L1 entries            60",
                "Singleflight waiters  0",
                "Invalidation count    3",
                "Stale miss count      4",
                "Fail-open count       2",
            ],
        ),
        (
            "health",
            [
                "Response cache health",
                "Status   healthy",
                "Backend  redis",
            ],
        ),
    ],
)
def test_response_cache_get_formatted(
    mock_router: Any, subcommand: str, expected_snippets: list[str]
):
    result = _invoke(mock_router, subcommand)

    assert result.exit_code == 0
    for snippet in expected_snippets:
        assert snippet in result.output


@pytest.mark.parametrize(
    ("subcommand", "expected"),
    [
        ("capabilities", _SAMPLE_CAPABILITIES),
        ("stats", _SAMPLE_STATS),
        ("health", _SAMPLE_HEALTH),
    ],
)
def test_response_cache_get_json(
    mock_router: Any, subcommand: str, expected: dict[str, Any]
):
    result = _invoke(mock_router, subcommand, "--json")

    assert result.exit_code == 0
    assert json.loads(result.output) == expected


@pytest.mark.parametrize(
    ("args", "count_unknown", "fixed_counts", "expected_lines", "expected_payload"),
    [
        (
            ["flush", "--yes"],
            True,
            (0, 0),
            [
                "Response cache flushed",
                "Deleted           unknown",
                "Matched estimate  unknown",
            ],
            {"confirm": "flush response cache"},
        ),
        (
            ["flush", "--yes"],
            False,
            (15, 15),
            [
                "Response cache flushed",
                "Deleted           15",
                "Matched estimate  15",
            ],
            {"confirm": "flush response cache"},
        ),
        (
            ["invalidate", *_CORE_ARGS],
            True,
            (0, 0),
            [
                "Response cache invalidation (dry-run)",
                "Matched estimate  unknown",
                "Deleted           unknown",
                "Pass --execute to perform actual invalidation.",
            ],
            {"dry_run": True, "selector": {"partition": _CORE_PARTITION}},
        ),
        (
            ["invalidate", "--execute", *_CORE_ARGS],
            True,
            (0, 0),
            [
                "Response cache invalidation completed",
                "Deleted           unknown",
                "Matched estimate  unknown",
            ],
            {"dry_run": False, "selector": {"partition": _CORE_PARTITION}},
        ),
        (
            ["invalidate", "--execute", *_CORE_ARGS],
            False,
            (10, 10),
            [
                "Response cache invalidation completed",
                "Deleted           10",
                "Matched estimate  10",
            ],
            {"dry_run": False, "selector": {"partition": _CORE_PARTITION}},
        ),
    ],
)
def test_response_cache_mutation_counts_display(
    mock_router: Any,
    args: list[str],
    count_unknown: bool,
    fixed_counts: tuple[int, int],
    expected_lines: list[str],
    expected_payload: dict[str, Any],
):
    mock_router.state["count_unknown"] = count_unknown
    mock_router.state["fixed_counts"] = fixed_counts

    result = _invoke(mock_router, *args)

    assert result.exit_code == 0
    for line in expected_lines:
        assert line in result.output
    assert len(mock_router.state["requests"]) == 1
    assert mock_router.state["requests"][0]["json"] == expected_payload


@pytest.mark.parametrize(
    ("args", "expected_dry_run", "expected_selector"),
    [
        (["flush", "--yes", "--json"], False, None),
        (["invalidate", *_FULL_ARGS, "--json"], True, {"partition": _FULL_PARTITION}),
    ],
)
def test_response_cache_mutation_json_preserves_raw_response(
    mock_router: Any,
    args: list[str],
    expected_dry_run: bool,
    expected_selector: dict[str, Any] | None,
):
    result = _invoke(mock_router, *args)

    assert result.exit_code == 0
    assert json.loads(result.output) == {
        "dry_run": expected_dry_run,
        "matched_estimate": 0,
        "deleted": 0,
        "count_unknown": True,
    }
    assert mock_router.state["requests"][0]["json"].get("selector") == expected_selector


@pytest.mark.parametrize(
    ("extra_args", "expected_prompt"),
    [
        ([], "global response-cache epoch"),
        (_CORE_ARGS, "exact response-cache partition"),
    ],
)
def test_response_cache_flush_interactive_confirm_keeps_json_stdout_clean(
    monkeypatch: pytest.MonkeyPatch,
    mock_router: Any,
    extra_args: list[str],
    expected_prompt: str,
):
    monkeypatch.setattr("cli.commands.response_cache._is_interactive", lambda: True)

    result = _invoke(mock_router, "flush", *extra_args, "--json", input_text="y\n")

    assert result.exit_code == 0
    assert expected_prompt in result.stderr
    assert json.loads(result.stdout)["count_unknown"] is True
    assert len(mock_router.state["requests"]) == 1


@pytest.mark.parametrize("input_text", ["n\n", ""])
def test_response_cache_flush_interactive_abort(
    monkeypatch: pytest.MonkeyPatch, mock_router: Any, input_text: str
):
    monkeypatch.setattr("cli.commands.response_cache._is_interactive", lambda: True)

    result = _invoke(mock_router, "flush", "--json", input_text=input_text)

    assert result.exit_code == 1
    assert "Aborted!" in result.stderr
    assert "Error:" not in result.stderr
    assert result.stdout == ""
    assert mock_router.state["requests"] == []


def test_response_cache_flush_non_tty_abort(mock_router: Any):
    result = _invoke(mock_router, "flush")

    assert result.exit_code != 0
    assert (
        "Confirmation required. Run with --yes in non-interactive environments."
        in result.output
    )
    assert mock_router.state["requests"] == []


@pytest.mark.parametrize(
    ("args", "expected_substring"),
    [
        (["flush", "--yes", "--recipe", ""], "--recipe must not be empty."),
        (["flush", "--yes", "--recipe", "   "], "--recipe must not be empty."),
        (
            ["flush", "--yes", *_CORE_ARGS, "--namespace", ""],
            "--namespace must not be empty.",
        ),
        (
            ["flush", "--yes", *_CORE_ARGS, "--epoch", "   "],
            "--epoch must not be empty.",
        ),
        (["flush", "--recipe", ""], "--recipe must not be empty."),
        (["flush", "--recipe", "code-fast"], "Exact partition key required"),
        (["flush", "--yes", "--recipe", "code-fast"], "Exact partition key required"),
        (["flush", "--yes", "--epoch", "v2"], "Exact partition key required"),
        (["flush", "--yes", *_CORE_ARGS[:-2]], "--protocol"),
        (["invalidate", "--recipe", ""], "--recipe must not be empty."),
        (["invalidate", "--decision", ""], "--decision must not be empty."),
        (
            ["invalidate", *_CORE_ARGS, "--namespace", ""],
            "--namespace must not be empty.",
        ),
        (["invalidate", "--execute"], "Exact partition key required"),
        (
            ["invalidate", "--execute", "--recipe", "code-fast"],
            "Exact partition key required",
        ),
        (
            ["invalidate", "--execute", "--decision", "decision-1"],
            "Exact partition key required",
        ),
        (
            ["invalidate", "--execute", "--namespace", "team-a"],
            "Exact partition key required",
        ),
    ],
)
def test_response_cache_rejects_empty_and_incomplete_selectors_before_prompt_or_http(
    monkeypatch: pytest.MonkeyPatch,
    mock_router: Any,
    args: list[str],
    expected_substring: str,
):
    def _fail_confirm(*a: Any, **k: Any) -> bool:
        raise AssertionError("click.confirm should not be called on invalid selector")

    monkeypatch.setattr("cli.commands.response_cache._is_interactive", lambda: True)
    monkeypatch.setattr(click, "confirm", _fail_confirm)

    result = _invoke(mock_router, *args)

    assert result.exit_code != 0
    assert expected_substring in result.output
    assert "Confirmation required" not in result.output
    assert mock_router.state["requests"] == []


def test_populated_cache_entry_invalidation_and_flush_regression(mock_router: Any):
    """Verify partial rejection, exact-partition invalidation/flush, and global flush."""
    partition_a = _FULL_PARTITION
    partition_b = {**_FULL_PARTITION, "decision": "decision-2"}
    unscoped = _CORE_PARTITION
    no_decision = {k: v for k, v in _CORE_PARTITION.items() if k != "decision"}

    mock_router.store(partition_a, "fp-a", '{"answer":"from-a"}')
    mock_router.store(partition_b, "fp-b", '{"answer":"from-b"}')
    mock_router.store(unscoped, "fp-u", '{"answer":"from-u"}')
    mock_router.store(no_decision, "fp-nd", '{"answer":"from-nd"}')

    # 1. Partial selector (--recipe alone) fails before HTTP; cached entries remain.
    partial = _invoke(mock_router, "invalidate", "--execute", "--recipe", "code-fast")
    assert partial.exit_code != 0
    assert mock_router.state["requests"] == []
    assert mock_router.lookup(partition_a, "fp-a") == '{"answer":"from-a"}'

    # 2. Dry-run with exact partition leaves cached entries intact.
    dry_run = _invoke(mock_router, "invalidate", *_FULL_ARGS)
    assert dry_run.exit_code == 0
    assert "Matched estimate  unknown" in dry_run.output
    assert mock_router.lookup(partition_a, "fp-a") == '{"answer":"from-a"}'

    # 3. Execute with full exact partition invalidates only partition_a.
    executed = _invoke(mock_router, "invalidate", "--execute", *_FULL_ARGS)
    assert executed.exit_code == 0
    assert mock_router.lookup(partition_a, "fp-a") is None
    assert mock_router.lookup(partition_b, "fp-b") == '{"answer":"from-b"}'
    assert mock_router.lookup(unscoped, "fp-u") == '{"answer":"from-u"}'
    assert mock_router.lookup(no_decision, "fp-nd") == '{"answer":"from-nd"}'

    # 4. Omitting optional --decision targets Decision=="" (e.g. global.plugins) only.
    no_dec_res = _invoke(
        mock_router, "invalidate", "--execute", *_partition_args(no_decision)
    )
    assert no_dec_res.exit_code == 0
    assert mock_router.lookup(no_decision, "fp-nd") is None
    assert mock_router.lookup(unscoped, "fp-u") == '{"answer":"from-u"}'

    # 5. Exact-partition flush with --decision invalidates only unscoped.
    scoped_flush = _invoke(mock_router, "flush", "--yes", *_CORE_ARGS)
    assert scoped_flush.exit_code == 0
    assert mock_router.lookup(unscoped, "fp-u") is None
    assert mock_router.lookup(partition_b, "fp-b") == '{"answer":"from-b"}'

    # 6. Global flush (no partition flags) invalidates remaining partition_b.
    global_flush = _invoke(mock_router, "flush", "--yes")
    assert global_flush.exit_code == 0
    assert mock_router.lookup(partition_b, "fp-b") is None


def test_selector_preserves_surrounding_whitespace_in_partition_values(
    mock_router: Any,
):
    """Non-blank selector values keep their original surrounding whitespace."""
    padded = {**_CORE_PARTITION, "decision": " route "}
    trimmed = _CORE_PARTITION
    mock_router.store(padded, "fp-padded", '{"answer":"padded"}')
    mock_router.store(trimmed, "fp-trimmed", '{"answer":"trimmed"}')

    result = _invoke(mock_router, "invalidate", "--execute", *_partition_args(padded))

    assert result.exit_code == 0
    assert mock_router.state["requests"][0]["json"]["selector"] == {"partition": padded}
    assert mock_router.lookup(padded, "fp-padded") is None
    assert mock_router.lookup(trimmed, "fp-trimmed") == '{"answer":"trimmed"}'


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (401, "UNAUTHORIZED", "unauthorized access"),
        (403, "FORBIDDEN", "insufficient permissions"),
        (503, "CACHE_UNAVAILABLE", "Response cache is unavailable"),
    ],
)
def test_response_cache_reports_http_errors(
    caplog, mock_router: Any, status: int, code: str, message: str
):
    mock_router.state["forced_error"] = (
        status,
        {"error": {"code": code, "message": message}},
    )

    with caplog.at_level("ERROR"):
        result = _invoke(mock_router, "stats")

    assert result.exit_code == 1
    combined = "\n".join(record.message for record in caplog.records)
    assert f"HTTP {status}" in combined
    assert code in combined
    assert message in combined


def test_response_cache_reports_unreachable_router(
    caplog, monkeypatch: pytest.MonkeyPatch
):
    def _boom(*a: Any, **k: Any) -> Any:
        raise management_client.requests.ConnectionError("connection refused")

    monkeypatch.setattr(management_client.requests, "request", _boom)

    with caplog.at_level("ERROR"):
        result = CliRunner().invoke(main, ["storage", "response-cache", "stats"])

    assert result.exit_code == 1
    combined = "\n".join(record.message for record in caplog.records)
    assert "Router management API is not reachable at http://localhost:8080" in combined


def test_response_cache_uses_canonical_path_and_token_env(
    monkeypatch: pytest.MonkeyPatch, mock_router: Any
):
    monkeypatch.setenv("CUSTOM_MGMT_TOKEN", "secret-bearer-token")

    result = CliRunner().invoke(
        main,
        [
            "storage",
            "response-cache",
            "stats",
            "--endpoint",
            f"{mock_router.base_url}/api/v1",
            "--token-env",
            "CUSTOM_MGMT_TOKEN",
        ],
    )

    assert result.exit_code == 0
    assert len(mock_router.state["requests"]) == 1
    req = mock_router.state["requests"][0]
    assert req["method"] == "GET"
    assert req["path"] == "/api/v1/storage/response-cache/stats"
    assert req["headers"]["Authorization"] == "Bearer secret-bearer-token"
    assert "secret-bearer-token" not in result.output
