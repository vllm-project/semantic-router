"""Report a Claude Code lane job, one row per trial, joined to Router Replay.

For each Harbor trial the row carries the verifier reward, Harbor's exception
type (a timeout still keeps the reward), Claude Code's own result event (session
id, terminal reason, turns, duration, subagents spawned by type), the API error
messages Claude Code printed, and the Router's replay records for that session:
calls and tokens per selected model, split into main agent and subagent calls
when the records carry agent identity, response statuses, and protection
actions. Replay records come from the management API, filtered by the session
id, which the Router takes from ``x-claude-code-session-id``. A run Harbor cut
off before its result event still joins replay through its init event.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

PAGE_LIMIT: int = 100


def last_result_event(lines: Iterable[str]) -> dict[str, Any]:
    """Claude Code's final stream-json ``result`` event, or an empty dict."""
    found: dict[str, Any] = {}
    for line in lines:
        if not line.startswith("{") or '"type":"result"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "result":
            found = event
    return found


def init_session_id(lines: Iterable[str]) -> str | None:
    """The session id of Claude Code's init event, which every run prints first."""
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("subtype") == "init":
            return event.get("session_id")
    return None


# Tools that make a model call of their own, so their errors are API errors.
MODEL_CALLING_TOOLS: frozenset[str] = frozenset({"WebSearch", "WebFetch"})
SUBAGENT_TOOLS: frozenset[str] = frozenset({"Agent", "Task"})
API_ERROR: str = "API Error"
SUBAGENT_API_ERROR: str = "terminated early due to an API error"


def stream_events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """JSON object events in order, ignoring diagnostics and partial lines."""
    events = []
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(block) for block in content)
    if isinstance(content, dict) and content.get("type") in ("text", None):
        return str(content.get("text") or "")
    return ""


def api_errors(lines: Iterable[str]) -> list[str]:
    """Distinct API error messages Claude Code reported, in order of appearance.

    Claude Code reports an API error in four places: a reply it marks with
    ``is_api_error_message``, a failed result of a tool that calls a model
    itself, a subagent that stopped on one, and a failed compaction. Command
    output, file contents and replies that only quote such a message are not
    API errors.
    """
    seen: list[str] = []
    tools: dict[str, str] = {}

    def add(text: str) -> None:
        start = text.find(API_ERROR)
        message = text[start:].split("\n", 1)[0][:200] if start >= 0 else ""
        if message and message not in seen:
            seen.append(message)

    for event in stream_events(lines):
        message = event.get("message")
        blocks = message.get("content") if isinstance(message, dict) else None
        blocks = (
            [b for b in blocks if isinstance(b, dict)]
            if isinstance(blocks, list)
            else []
        )
        if event.get("type") == "assistant":
            tools.update(
                (b.get("id"), b.get("name"))
                for b in blocks
                if b.get("type") == "tool_use"
            )
            if event.get("is_api_error_message"):
                add(_text(blocks))
        elif event.get("type") == "user":
            for block in blocks:
                if block.get("type") != "tool_result":
                    continue
                tool = tools.get(block.get("tool_use_id"))
                text = _text(block.get("content"))
                if (tool in MODEL_CALLING_TOOLS and block.get("is_error")) or (
                    tool in SUBAGENT_TOOLS and SUBAGENT_API_ERROR in text
                ):
                    add(text)
        elif event.get("type") == "system":
            add(str(event.get("compact_error") or ""))
            if event.get("status") == "failed":
                add(str(event.get("summary") or ""))
    return seen


def ended_on_api_error(lines: Sequence[str], result: dict[str, Any]) -> bool:
    """The run's result is an error and its last reply was an API error."""
    if result.get("api_error_status") is not None:
        return True
    replies = [e for e in stream_events(lines) if e.get("type") == "assistant"]
    return (
        result.get("is_error") is True
        and bool(replies)
        and bool(replies[-1].get("is_api_error_message"))
    )


def agent_kind(record: dict[str, Any]) -> str:
    """main or sub when the record carries agent identity, else all."""
    identity = (record.get("session_policy") or {}).get("identity") or {}
    agent = identity.get("agent")
    if not isinstance(agent, dict):
        return "all"
    return "sub" if agent.get("status") == "present" else "main"


def summarize_replays(
    records: Iterable[dict[str, Any]], *, split_agents: bool = True
) -> dict[str, Any]:
    calls: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    for record in records:
        key = record.get("selected_model") or "?"
        if split_agents:
            key = f"{agent_kind(record)}:{key}"
        calls[key] += 1
        tokens[key] += record.get("total_tokens") or 0
        statuses[str(record.get("response_status") or "none")] += 1
        actions[(record.get("session_policy") or {}).get("action") or "none"] += 1
    return {
        "calls": dict(sorted(calls.items())),
        "tokens": dict(sorted(tokens.items())),
        "statuses": dict(sorted(statuses.items())),
        "protection_actions": dict(sorted(actions.items())),
    }


def fetch_replays(
    base_url: str,
    session_id: str,
    token: str | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> list[dict[str, Any]]:
    """Every replay record of one session, following the API's pagination."""
    records: list[dict[str, Any]] = []
    offset = 0
    while True:
        query = urllib.parse.urlencode(
            {"session_id": session_id, "limit": PAGE_LIMIT, "offset": offset}
        )
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/v1/observability/replays?{query}"
        )
        if token:
            request.add_header("Authorization", "Bearer " + token)
        with opener(request, timeout=30) as response:
            page = json.load(response)
        batch = page.get("data") if isinstance(page, dict) else None
        if not isinstance(batch, list) or not all(
            isinstance(row, dict) for row in batch
        ):
            raise ValueError("invalid Replay page")
        records.extend(batch)
        if not page.get("has_more"):
            return records
        next_offset = page.get("next_offset")
        if not isinstance(next_offset, int) or next_offset <= offset:
            raise ValueError("invalid Replay next_offset")
        offset = next_offset


ReplayLookup = Callable[[str], list[dict[str, Any]]]


def trial_fields(trial_dir: Path) -> dict[str, Any]:
    result = json.loads((trial_dir / "result.json").read_text())
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    exception = result.get("exception_info") or {}
    return {
        "task": result.get("task_name"),
        "trial": result.get("trial_name") or trial_dir.name,
        "reward": rewards.get("reward"),
        "exception": exception.get("exception_type"),
    }


def attach_replays(
    row: dict[str, Any], replays: ReplayLookup | None, *, split_agents: bool
) -> str:
    """Keep the trial result even when its Replay lookup fails."""
    if replays is None:
        return "disabled"
    if not row["session_id"]:
        return "missing_session"
    try:
        records = replays(row["session_id"])
        row["router"] = summarize_replays(records, split_agents=split_agents)
        return "ok" if records else "empty"
    except (OSError, ValueError, http.client.HTTPException) as error:
        row["router_error"] = f"{type(error).__name__}: {error}"
        return "error"


def trial_row(trial_dir: Path, replays: ReplayLookup | None) -> dict[str, Any]:
    stream = trial_dir / "agent" / "claude-code.txt"
    lines = stream.read_text(errors="replace").splitlines() if stream.exists() else []
    event = last_result_event(lines)
    stats = event.get("subagent_stats") or {}
    row: dict[str, Any] = {
        **trial_fields(trial_dir),
        "session_id": event.get("session_id") or init_session_id(lines),
        "terminal_reason": event.get("terminal_reason"),
        "turns": event.get("num_turns"),
        "minutes": round((event.get("duration_ms") or 0) / 60000, 1),
        "subagents_spawned": stats.get("spawned"),
        "subagents_by_type": stats.get("by_type"),
        "api_errors": api_errors(lines),
        "ended_on_api_error": ended_on_api_error(lines, event),
    }
    attach_replays(row, replays, split_agents=True)
    return row


def trial_dirs(job_dir: Path) -> list[Path]:
    """Trial directories: those whose result.json names a task."""
    found = []
    for path in sorted(job_dir.glob("*/result.json")):
        if "task_name" in json.loads(path.read_text()):
            found.append(path.parent)
    return found


def trial_counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    exceptions = Counter(row["exception"] for row in rows if row["exception"])
    return {
        "trials": len(rows),
        "passed": sum(1 for row in rows if row["reward"] == 1),
        "ended_on_api_error": sum(1 for row in rows if row["ended_on_api_error"]),
        "exceptions": dict(sorted(exceptions.items())),
    }


def summarize_job(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        **trial_counts(rows),
        "subagents_spawned": sum(row["subagents_spawned"] or 0 for row in rows),
    }


def parse_args(
    argv: Sequence[str] | None = None, description: str = __doc__.splitlines()[0]
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("job_dir", type=Path, help="Harbor job directory")
    parser.add_argument(
        "--replay-url",
        help="Router management API base URL, for example http://127.0.0.1:8080; "
        "without it the rows carry no Router fields",
    )
    parser.add_argument(
        "--replay-token", help="Bearer token for a management API with auth on"
    )
    return parser.parse_args(argv)


def run_report(
    args: argparse.Namespace,
    build_row: Callable[[Path, ReplayLookup | None], dict[str, Any]],
    summarize: Callable[[Sequence[dict[str, Any]]], dict[str, Any]],
) -> int:
    replays = None
    if args.replay_url:

        def replays(session_id: str) -> list[dict[str, Any]]:
            return fetch_replays(args.replay_url, session_id, args.replay_token)

    rows = [build_row(path, replays) for path in trial_dirs(args.job_dir)]
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    print(json.dumps({"summary": summarize(rows)}, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_report(parse_args(argv), trial_row, summarize_job)


if __name__ == "__main__":
    sys.exit(main())
