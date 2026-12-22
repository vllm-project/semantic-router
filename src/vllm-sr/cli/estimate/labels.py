"""Normalize gateway replay records and harness plugin events into labels.

Gateway replay already holds the LLM labels: completion tokens, prompt tokens
and call duration. Codex and Claude Code plugins add the tool labels the
gateway cannot time on its own: tool name, start, end and status. Plugins
never send a tool's input or output, and this module rejects those fields.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

FORBIDDEN_TOOL_FIELDS = frozenset(
    {
        "arguments",
        "command",
        "input",
        "output",
        "tool_input",
        "tool_output",
        "tool_response",
        "summary",
    }
)
PLUGIN_HARNESSES = frozenset({"codex", "claude", "claude-code"})


def _parse_time(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _ms_between(started: Any, ended: Any) -> float | None:
    start, end = _parse_time(started), _parse_time(ended)
    if start is None or end is None:
        return None
    delta = (end - start).total_seconds() * 1000.0
    return delta if delta >= 0 else None


def _reject_private_fields(payload: dict) -> None:
    leaked = sorted(key for key in payload if key in FORBIDDEN_TOOL_FIELDS)
    if leaked:
        raise ValueError("tool labels cannot carry " + ", ".join(leaked))


def _text(value) -> str:
    if value is None or isinstance(value, (dict, list)):
        return ""
    return str(value)


def _replay_agent(record: dict) -> dict:
    agent = record.get("agent")
    return agent if isinstance(agent, dict) else {}


def labels_from_replay_record(record: dict) -> dict | None:
    """LLM labels from one Router Replay call. Missing usage is not a label."""
    completion = record.get("completion_tokens")
    if completion is None:
        return None
    duration = record.get("duration_ms")
    agent = _replay_agent(record)
    harness = (
        _text(record.get("harness"))
        or _text(record.get("agent_type"))
        or _text(agent.get("harness"))
        or _text(agent.get("type"))
        or _text(agent.get("kind"))
        or _text(record.get("agent"))
    )
    return {
        "kind": "llm",
        "source": "replay",
        "session_id": record.get("session_id") or record.get("run_id"),
        "harness": harness,
        "model": _text(record.get("model")) or _text(record.get("selected_model")),
        "request_class": (
            _text(record.get("request_class"))
            or _text(agent.get("request_class"))
            or _text(record.get("request_kind"))
        ),
        "prompt_tokens": record.get("prompt_tokens"),
        "cached_prompt_tokens": record.get("cached_prompt_tokens"),
        "completion_tokens": int(completion),
        "duration_ms": None if duration is None else float(duration),
        "record_id": record.get("record_id") or record.get("id"),
    }


def tool_label_from_plugin_event(batch: dict, event: dict) -> dict:
    """One tool label from a Codex or Claude Code plugin tool-events payload."""
    _reject_private_fields(event)
    started, ended = event.get("started_at"), event.get("ended_at")
    tool_ms = event.get("tool_ms")
    if tool_ms is None:
        tool_ms = _ms_between(started, ended)
    harness = str(batch.get("harness") or event.get("harness") or "")
    return {
        "kind": "tool",
        "source": "plugin",
        "session_id": batch.get("session_id") or event.get("session_id"),
        "harness": "claude" if harness == "claude-code" else harness,
        "tool_call_id": event.get("tool_call_id"),
        "tool_name": event.get("tool") or event.get("tool_name"),
        "status": event.get("status"),
        "started_at": started,
        "ended_at": ended,
        "approval_requested_at": event.get("approval_requested_at"),
        "exec_ms": None if tool_ms is None else float(tool_ms),
        "model": event.get("model") or batch.get("model") or "",
    }


def plugin_batch(record: dict) -> dict:
    """Accept a plugin POST body, or a collector line that wraps that body."""
    body = record.get("body")
    if isinstance(body, dict) and ("events" in body or "session_id" in body):
        return body
    return record


def labels_from_plugin_batch(batch: dict) -> list[dict]:
    """Tool labels from one plugin POST body. Empty when the batch has no events."""
    batch = plugin_batch(batch)
    _reject_private_fields(batch)
    events = batch.get("events") or []
    labels = []
    for event in events:
        if not isinstance(event, dict):
            continue
        label = tool_label_from_plugin_event(batch, event)
        if label["session_id"] and label["tool_call_id"] and label["tool_name"]:
            labels.append(label)
    return labels


def join_session_labels(llm_labels: list[dict], tool_labels: list[dict]) -> list[dict]:
    """Attach plugin tool labels to the LLM calls of the same session."""
    by_session: dict[str, list[dict]] = {}
    for label in tool_labels:
        session = str(label.get("session_id") or "")
        if session:
            by_session.setdefault(session, []).append(label)
    joined = []
    for llm in llm_labels:
        session = str(llm.get("session_id") or "")
        tools = by_session.get(session, [])
        timed = [row for row in tools if row.get("exec_ms") is not None]
        joined.append(
            {
                **llm,
                "plugin_tool_labels": len(tools),
                "plugin_tool_ms": (
                    sum(float(row["exec_ms"]) for row in timed) if timed else None
                ),
                "plugin_tools": [row.get("tool_name") for row in tools],
            }
        )
    return joined


def acquire_labels(
    replay_records: list[dict] | None = None,
    plugin_batches: list[dict] | None = None,
) -> dict:
    """Collect the labels the estimator trains on.

    Replay supplies LLM labels. Codex and Claude Code plugins supply tool
    labels. The estimator itself never talks to a harness.
    """
    llm = [
        label
        for record in replay_records or []
        if (label := labels_from_replay_record(record)) is not None
    ]
    tools = []
    for batch in plugin_batches or []:
        tools.extend(labels_from_plugin_batch(batch))
    return {
        "llm": llm,
        "tool": tools,
        "joined": join_session_labels(llm, tools),
        "plugin_tool_labels": len(tools),
        "plugin_timed_tool_labels": sum(
            1 for row in tools if row.get("exec_ms") is not None
        ),
    }
