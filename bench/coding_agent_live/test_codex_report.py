"""Offline Codex reporting against Harbor's trial and exec JSONL formats."""

import io
import json
import subprocess
import sys
from http.client import IncompleteRead
from pathlib import Path

import pytest

from . import codex_report, report


def trial(job, name, events=(), reward=1, exception=None):
    path = job / name
    (path / "agent").mkdir(parents=True)
    result = {
        "task_name": "fix-git",
        "trial_name": name,
        "agent_info": {"name": "codex", "version": "configured"},
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": {"exception_type": exception} if exception else None,
    }
    (path / "result.json").write_text(json.dumps(result))
    (path / "agent/codex.txt").write_text(
        "warning\n" + "".join(json.dumps(e) + "\n" for e in events) + '{"partial"'
    )
    return path


def rollout(path, session, source="exec"):
    folder = path / "agent/sessions/2026/12/01"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"id": session, "cli_version": "0.179.0", "source": source}
    (folder / f"rollout-2026-12-01T12-00-00-{session}.jsonl").write_text(
        json.dumps({"type": "session_meta", "payload": payload}) + "\n"
    )


def started(session):
    return {"type": "thread.started", "thread_id": session}


def test_script_reports_only_trials_and_ignores_tool_output(tmp_path):
    item = {"type": "command_execution", "aggregated_output": "API Error: 500"}
    path = trial(
        tmp_path, "a", [started("root"), {"type": "item.completed", "item": item}]
    )
    rollout(path, "root")
    rollout(path, "child", {"subagent": {"thread_spawn": {}}})
    (tmp_path / "unfinished").mkdir()
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("codex_report.py")),
            str(tmp_path),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    row, summary = map(json.loads, result.stdout.splitlines())
    assert (row["task"], row["trial"], row["reward"]) == ("fix-git", "a", 1)
    assert row["session_id"] == "root"
    assert row["codex_version"] == "0.179.0"
    assert row["api_errors"] == []
    assert row["replay_status"] == "disabled"
    assert summary["summary"]["passed"] == 1


@pytest.mark.parametrize("failure", [TimeoutError("offline"), IncompleteRead(b"")])
def test_second_lookup_failure_keeps_reward_and_retry_errors(
    failure, tmp_path, monkeypatch, capsys
):
    retry = {"type": "error", "message": "Reconnecting... 1/5 (503)"}
    trial(tmp_path, "a", [started("one"), retry, {"type": "turn.completed"}])
    trial(tmp_path, "b", [started("two")], 1, "AgentTimeoutError")
    calls = []

    def lookup(url, session, token):
        calls.append(session)
        if session == "two":
            raise failure
        return [
            {
                "selected_model": "provider/model",
                "response_status": status,
                "total_tokens": 5,
                "session_policy": {"identity": {"agent": {"status": "present"}}},
            }
            for status in (503, 200)
        ]

    monkeypatch.setattr(report, "fetch_replays", lookup)
    assert codex_report.main([str(tmp_path), "--replay-url", "http://localhost"]) == 0
    first, second, end = map(json.loads, capsys.readouterr().out.splitlines())
    assert calls == ["one", "two"]
    assert first["replay_status"] == "ok"
    assert first["router"]["calls"] == {"provider/model": 2}
    assert first["router"]["tokens"] == {"provider/model": 10}
    assert first["router"]["statuses"] == {"200": 1, "503": 1}
    assert first["api_errors"] == [retry["message"]]
    assert not first["ended_on_api_error"]
    assert second["reward"] == 1 and second["exception"] == "AgentTimeoutError"
    assert second["codex_version"] is None
    assert second["replay_status"] == "error"
    assert type(failure).__name__ in second["router_error"]
    assert (end["summary"]["trials"], end["summary"]["passed"]) == (2, 2)
    assert end["summary"]["with_api_errors"] == 1
    assert end["summary"]["with_http_errors"] == 1


@pytest.mark.parametrize("ids,roots", [([], []), (["a"], ["b"])])
def test_uncertain_session_never_queries_replay(tmp_path, ids, roots):
    path = trial(tmp_path, "a", [started(i) for i in ids])
    for root in roots:
        rollout(path, root)
    row = codex_report.trial_row(path, lambda _: pytest.fail("unexpected lookup"))
    assert row["session_id"] is None
    assert row["replay_status"] == "missing_session"


@pytest.mark.parametrize(
    "message",
    [
        "429 Too Many Requests",
        "exceeded retry limit, last status: 429 Too Many Requests",
        "exceeded retry limit, last status: 502 Bad Gateway, request id: req-1",
        "Selected model is at capacity. Please try a different model.",
        "Policy-restricted capacity is unavailable. Please try again later.",
        "Flex capacity unavailable.",
        "Error while reading the server response: connection reset",
        "failed to parse response",
        "Incomplete response returned, reason: max_output_tokens",
    ],
)
def test_failed_turn_reports_api_error(tmp_path, message):
    event = {"type": "turn.failed", "error": {"message": message}}
    row = codex_report.trial_row(trial(tmp_path, "a", [event], 0), None)
    assert row["api_errors"] == [message]
    assert row["ended_on_api_error"]
    assert codex_report.summarize_job([row])["with_api_errors"] == 1


def test_empty_replay_and_terminal_failure_are_distinct_from_unsolved(tmp_path):
    error = {"message": json.dumps({"error": {"code": "unknown_parameter"}})}
    events = [{"type": "error", **error}, {"type": "turn.failed", "error": error}]
    path = trial(tmp_path, "a", events, 0)
    rollout(path, "one")
    failed = codex_report.trial_row(path, {"one": []}.__getitem__)
    assert failed["replay_status"] == "empty"
    assert failed["api_errors"] == [error["message"]]
    assert failed["ended_on_api_error"]
    clean = trial(tmp_path, "b", [started("two"), {"type": "turn.completed"}], 0)
    rows = [failed, codex_report.trial_row(clean, None)]
    summary = codex_report.summarize_job(rows)
    assert summary["ended_on_api_error"] == summary["unsolved"] == 1


def test_local_failure_and_interrupted_retry_do_not_count_as_unsolved(tmp_path):
    local = {"type": "turn.failed", "error": {"message": "failed to spawn sandbox"}}
    retry = {"type": "error", "message": "stream disconnected before completion"}
    a = trial(tmp_path, "a", [local], 0)
    b = trial(tmp_path, "b", [retry], 0)
    rows = [codex_report.trial_row(path, None) for path in (a, b)]
    assert rows[0]["api_errors"] == []
    assert rows[0]["client_errors"] == ["failed to spawn sandbox"]
    assert rows[1]["api_errors"] == [retry["message"]]
    assert codex_report.summarize_job(rows)["unsolved"] == 0


def test_invalid_replay_row_preserves_trial(tmp_path):
    path = trial(tmp_path, "a", [started("root")])

    def lookup(session):
        return report.fetch_replays(
            "http://localhost",
            session,
            opener=lambda *_args, **_kw: io.BytesIO(b'{"data":["bad row"]}'),
        )

    row = codex_report.trial_row(path, lookup)
    assert row["reward"] == 1 and row["replay_status"] == "error"
