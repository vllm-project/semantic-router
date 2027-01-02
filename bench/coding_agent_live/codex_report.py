"""Report a Codex CLI Harbor job, one row per trial, joined to Router Replay."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from typing import Any

if __package__:
    from . import report
else:
    import report


# Codex exec emits both JSON provider errors and plain transport messages.
HTTP_ERRORS = tuple(
    f"{s.value} {s.phrase}" for s in HTTPStatus if s.value >= HTTPStatus.BAD_REQUEST
)
API_ERROR = re.compile(
    r"\b(?:unexpected status|http(?: status)? [45]\d\d|api error|reconnecting|"
    r"exceeded retry limit, last status: [45]\d\d|error while reading the server response|"
    r"selected model is at capacity|policy-restricted capacity is unavailable|"
    r"flex capacity unavailable|"
    r"failed to (?:parse|decode) response|incomplete response returned|"
    r"stream (?:disconnected|error)|error sending request|rate limit|quota exceeded|"
    r"invalid_request_error|server_error|unsupported_capability|lossy_translation)\b",
    re.IGNORECASE,
)


def is_api_error(message: str) -> bool:
    if message.startswith("{"):
        try:
            payload = json.loads(message)
        except ValueError:
            pass
        else:
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                return True
    return message.startswith(HTTP_ERRORS) or bool(API_ERROR.search(message))


def session_meta(path: Path) -> dict[str, Any]:
    """Read only the rollout header, skipping child threads."""
    with path.open(errors="replace") as stream:
        events = report.stream_events([stream.readline()])
    if not events or events[0].get("type") != "session_meta":
        return {}
    meta = events[0].get("payload")
    if not isinstance(meta, dict):
        return {}
    for source in (meta.get("source"), meta.get("thread_source")):
        if source == "subagent" or (isinstance(source, dict) and "subagent" in source):
            return {}
    return meta


def root_session(
    agent: Path, events: list[dict[str, Any]]
) -> tuple[str | None, str | None]:
    """Only a unique root thread can stand in for the session-id header."""
    roots = {
        event["thread_id"]
        for event in events
        if event.get("type") == "thread.started"
        and isinstance(event.get("thread_id"), str)
        and event["thread_id"].strip()
    }
    versions = set()
    for path in (agent / "sessions").rglob("rollout-*.jsonl"):
        meta = session_meta(path)
        session = meta.get("id") or meta.get("session_id")
        if isinstance(session, str) and session.strip():
            roots.add(session)
            version = meta.get("cli_version")
            if isinstance(version, str) and version and version != "unknown":
                versions.add(version)
    if len(roots) != 1:
        return None, None
    return roots.pop(), versions.pop() if len(versions) == 1 else None


def trial_row(trial_dir: Path, replays: report.ReplayLookup | None) -> dict[str, Any]:
    agent = trial_dir / "agent"
    stream = agent / "codex.txt"
    events = []
    if stream.exists():
        with stream.open(errors="replace") as lines:
            events = report.stream_events(lines)
    session, version = root_session(agent, events)
    errors = []
    terminal = None
    ended_on_api_error = False
    for event in events:
        kind = event.get("type")
        if kind in ("turn.completed", "turn.failed"):
            terminal = kind
            ended_on_api_error = False
        if kind not in ("error", "turn.failed"):
            continue
        error = event if kind == "error" else event.get("error")
        message = error.get("message") if isinstance(error, dict) else None
        if isinstance(message, str) and message:
            if message not in errors:
                errors.append(message)
            if kind == "turn.failed":
                ended_on_api_error = is_api_error(message)

    row = {
        **report.trial_fields(trial_dir),
        "session_id": session,
        "codex_version": version,
        "terminal_reason": terminal,
        "client_errors": errors,
        "api_errors": [message for message in errors if is_api_error(message)],
        "ended_on_api_error": ended_on_api_error,
    }
    # A root Codex request also carries thread-id. Group by model alone.
    row["replay_status"] = report.attach_replays(row, replays, split_agents=False)
    return row


def summarize_job(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        **report.trial_counts(rows),
        "with_api_errors": sum(bool(row["api_errors"]) for row in rows),
        "with_http_errors": sum(
            any(
                re.fullmatch(r"[45]\d\d", status)
                for status in row.get("router", {}).get("statuses", {})
            )
            for row in rows
        ),
        "unsolved": sum(
            row["reward"] == 0
            and not row["exception"]
            and row["terminal_reason"] == "turn.completed"
            for row in rows
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    return report.run_report(report.parse_args(argv, __doc__), trial_row, summarize_job)


if __name__ == "__main__":
    sys.exit(main())
