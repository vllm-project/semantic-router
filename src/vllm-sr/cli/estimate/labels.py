"""Normalize gateway replay records and harness plugin events into labels.

Gateway replay already holds the LLM labels: completion tokens, prompt tokens
and call duration. Default replay also holds request structure: turn index,
turn kind, reasoning effort, tool names and step types. With
``prompt_capture: raw``, replay can add request text and tool arguments.
This module keeps only derived sizes and command stats from that text.

Codex and Claude Code plugins add the tool labels the gateway cannot time on
its own: tool name, start, end and status. Plugins never send a tool's input
or output, and this module rejects those fields.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from cli.estimate.remaining import remaining_labels_from_replay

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
COMMAND_KEYS = ("cmd", "command", "file_path", "path", "pattern", "query")
USER_STEP_TYPES = frozenset({"user_input", "user_message"})
TOOL_CALL_TYPES = frozenset({"assistant_tool_call"})
TOOL_RESULT_TYPES = frozenset({"client_tool_result"})
RESPONSE_SOURCES = frozenset({"response", "stream"})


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


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _trace(record: dict) -> tuple[dict, list[dict]]:
    trace = record.get("tool_trace")
    if not isinstance(trace, dict):
        return {}, []
    steps = [step for step in (trace.get("steps") or []) if isinstance(step, dict)]
    return trace, steps


def _content_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_content_text(item) for item in value)
    if isinstance(value, dict):
        for key in (
            "Text",
            "text",
            "input_text",
            "output_text",
            "content",
            "Content",
            "output",
        ):
            if key in value and value.get(key) not in (None, ""):
                text = _content_text(value.get(key))
                if text:
                    return text
        tool_result = value.get("ToolResult") or value.get("tool_result")
        if tool_result:
            return _content_text(tool_result)
    return ""


def _command_text(arguments: Any) -> str:
    if arguments in (None, ""):
        return ""
    parsed = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    if isinstance(parsed, dict):
        for key in COMMAND_KEYS:
            if parsed.get(key):
                value = parsed.get(key)
                if isinstance(value, list):
                    return " ".join(str(item) for item in value)
                return str(value)
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True)
    if isinstance(parsed, list):
        return " ".join(str(item) for item in parsed)
    return str(parsed)


def command_stats(arguments: Any) -> dict[str, float]:
    """Derive command size features. The command text itself is discarded."""
    command = _command_text(arguments)
    if not command:
        return {}
    segments = [
        part
        for part in command.replace("&&", "\n")
        .replace("||", "\n")
        .replace(";", "\n")
        .split("\n")
        if part.strip()
    ]
    return {
        "cmd_chars": float(len(command)),
        "n_segments": float(len(segments) or 1),
        "has_pipe": 1.0 if "|" in command else 0.0,
    }


def _step_text(step: dict) -> str:
    for key in ("text", "output", "raw_output"):
        value = step.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _request_step(step: dict) -> bool:
    source = _text(step.get("source"))
    return source in {"", "request"}


def _features_from_steps(steps: list[dict]) -> dict[str, Any]:
    request_steps = [step for step in steps if _request_step(step)]
    features: dict[str, Any] = {
        "n_trace_steps": len(request_steps),
        "n_tool_results": sum(
            1 for step in request_steps if step.get("type") in TOOL_RESULT_TYPES
        ),
        "n_user_messages": sum(
            1 for step in request_steps if step.get("type") in USER_STEP_TYPES
        ),
    }
    last_tool_name = ""
    last_tool_chars = None
    last_len = None
    user_len = None
    prompt_chars = 0
    saw_text = False
    had_tool_call = False
    for step in steps:
        if (
            step.get("type") in TOOL_CALL_TYPES
            and step.get("source") in RESPONSE_SOURCES
        ):
            had_tool_call = True
        if not _request_step(step):
            continue
        text = _step_text(step)
        if text:
            saw_text = True
            prompt_chars += len(text)
            last_len = len(text)
        if step.get("type") in USER_STEP_TYPES and text:
            user_len = len(text)
        if step.get("type") in TOOL_CALL_TYPES:
            last_tool_name = _text(step.get("tool_name")) or last_tool_name
        if step.get("type") in TOOL_RESULT_TYPES:
            last_tool_name = _text(step.get("tool_name")) or last_tool_name
            output = step.get("output") or step.get("raw_output") or ""
            if isinstance(output, str) and output:
                last_tool_chars = len(output)
                saw_text = True
    if last_tool_name:
        features["last_tool_name"] = last_tool_name
    if features["n_tool_results"]:
        features["in_tool_loop"] = True
    if had_tool_call:
        features["had_tool_call"] = True
    if saw_text:
        features["prompt_chars"] = float(prompt_chars)
        if last_len is not None:
            features["last_len"] = last_len
        if user_len is not None:
            features["user_len"] = user_len
        if last_tool_chars is not None:
            features["last_tool_chars"] = last_tool_chars
        features["text_len"] = float((last_len or 0) + (user_len or 0))
        features["n_messages"] = len(request_steps)
    elif request_steps:
        features["n_messages"] = len(request_steps)
    return features


def _message_role(message: dict) -> str:
    return _text(message.get("Role") or message.get("role")).lower()


def _message_parts(message: dict) -> list[Any]:
    content = message.get("Content")
    if content is None:
        content = message.get("content")
    if isinstance(content, list):
        return content
    if content in (None, ""):
        return []
    return [content]


def _features_from_messages(messages: list[Any]) -> dict[str, Any]:
    n_messages = 0
    n_user = 0
    n_tool = 0
    prompt_chars = 0
    last_len = 0
    user_len = 0
    last_tool_chars = 0
    last_tool_name = ""
    saw_text = False
    for message in messages:
        if not isinstance(message, dict):
            text = _content_text(message)
            if not text:
                continue
            n_messages += 1
            prompt_chars += len(text)
            last_len = len(text)
            saw_text = True
            continue
        n_messages += 1
        role = _message_role(message)
        text = _content_text(
            message.get("content") or message.get("Content") or message.get("text")
        )
        tool_calls = message.get("tool_calls") or message.get("ToolCalls") or []
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, dict):
                    last_tool_name = (
                        _text(
                            call.get("name")
                            or call.get("Name")
                            or (call.get("function") or {}).get("name")
                        )
                        or last_tool_name
                    )
        for part in _message_parts(message):
            if not isinstance(part, dict):
                continue
            tool_call = part.get("ToolCall") or part.get("tool_call")
            if isinstance(tool_call, dict):
                last_tool_name = (
                    _text(tool_call.get("Name") or tool_call.get("name"))
                    or last_tool_name
                )
            tool_result = part.get("ToolResult") or part.get("tool_result")
            if isinstance(tool_result, dict):
                result_text = _content_text(
                    tool_result.get("Content") or tool_result.get("content")
                )
                if result_text:
                    text = result_text
                    last_tool_chars = len(result_text)
                    saw_text = True
        if role in {"tool", "function"} or message.get("type") in {
            "function_call_output",
            "tool_result",
        }:
            n_tool += 1
            if text:
                last_tool_chars = len(text)
        if role == "user":
            n_user += 1
            if text:
                user_len = len(text)
        if text:
            prompt_chars += len(text)
            last_len = len(text)
            saw_text = True
        output = message.get("output")
        if not text and output:
            text = _content_text(output)
            if text:
                prompt_chars += len(text)
                last_len = len(text)
                last_tool_chars = len(text)
                n_tool += 1
                saw_text = True
    features: dict[str, Any] = {
        "n_messages": n_messages,
        "n_user_messages": n_user,
        "n_tool_results": n_tool,
    }
    if n_tool:
        features["in_tool_loop"] = True
    if last_tool_name:
        features["last_tool_name"] = last_tool_name
    if saw_text:
        features["prompt_chars"] = float(prompt_chars)
        features["last_len"] = last_len
        features["user_len"] = user_len
        features["last_tool_chars"] = last_tool_chars
        features["text_len"] = float(last_len + user_len)
    return features


def _request_messages(record: dict) -> list[Any]:
    body = record.get("request_body")
    parsed = body if isinstance(body, dict) else _as_dict(body)
    for key in ("Messages", "messages", "input"):
        value = parsed.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, str) and value:
            return [{"role": "user", "content": value}]
    return []


def replay_request_features(record: dict) -> dict[str, Any]:
    """Derive estimator inputs from one replay record. Raw text is not kept."""
    trace, steps = _trace(record)
    features = _features_from_steps(steps)
    offered = trace.get("offered_tools") or record.get("tool_definitions") or []
    if isinstance(offered, str):
        parsed = _as_dict(offered)
        offered = parsed if isinstance(parsed, list) else []
        if not offered:
            try:
                loaded = json.loads(record.get("tool_definitions") or "[]")
            except (TypeError, json.JSONDecodeError):
                loaded = []
            offered = loaded if isinstance(loaded, list) else []
    if isinstance(offered, list) and offered:
        features["n_offered_tools"] = len(offered)
    turn_kind = _text(record.get("turn_kind"))
    if turn_kind:
        features["turn_kind"] = turn_kind
        if turn_kind == "tool":
            features["in_tool_loop"] = True
    reasoning = _text(record.get("reasoning_effort"))
    if reasoning:
        features["reasoning_effort"] = reasoning
    if record.get("turn_index") is not None:
        features["turn_index"] = record.get("turn_index")
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt:
        features["user_len"] = len(prompt)
        features.setdefault("last_len", len(prompt))
        features["text_len"] = float(
            (features.get("last_len") or 0) + features["user_len"]
        )
        features.setdefault("prompt_chars", float(len(prompt)))
        features.setdefault("n_user_messages", 1)
    messages = _request_messages(record)
    if messages:
        body_features = _features_from_messages(messages)
        features.update(
            {key: value for key, value in body_features.items() if value is not None}
        )
    return features


def tool_features_from_replay_record(record: dict) -> list[dict]:
    """Command-size features from raw replay tool calls. No argument text."""
    _trace_obj, steps = _trace(record)
    session_id = record.get("session_id") or record.get("run_id")
    agent = _replay_agent(record)
    harness = (
        _text(record.get("harness"))
        or _text(agent.get("harness"))
        or _text(record.get("agent_type"))
    )
    model = _text(record.get("model")) or _text(record.get("selected_model"))
    rows = []
    seen: set[str] = set()
    for step in steps:
        if step.get("type") not in TOOL_CALL_TYPES:
            continue
        call_id = _text(step.get("tool_call_id"))
        arguments = step.get("arguments") or step.get("raw_arguments")
        stats = command_stats(arguments)
        if not call_id or not stats or call_id in seen:
            continue
        seen.add(call_id)
        rows.append(
            {
                "kind": "tool_features",
                "source": "replay",
                "session_id": session_id,
                "harness": harness,
                "model": model,
                "tool_call_id": call_id,
                "tool_name": _text(step.get("tool_name")),
                **stats,
            }
        )
    body = record.get("response_body")
    parsed = body if isinstance(body, dict) else _as_dict(body)
    for item in parsed.get("output") or []:
        if not isinstance(item, dict):
            continue
        call_id = _text(item.get("call_id") or item.get("id"))
        stats = command_stats(item.get("arguments"))
        if not call_id or not stats or call_id in seen:
            continue
        seen.add(call_id)
        rows.append(
            {
                "kind": "tool_features",
                "source": "replay",
                "session_id": session_id,
                "harness": harness,
                "model": model,
                "tool_call_id": call_id,
                "tool_name": _text(item.get("name")),
                **stats,
            }
        )
    return rows


def merge_tool_command_features(
    tool_labels: list[dict], replay_features: list[dict]
) -> list[dict]:
    """Attach replay command sizes to plugin tool labels by call id."""
    by_id = {
        (str(row.get("session_id") or ""), str(row.get("tool_call_id") or "")): row
        for row in replay_features
        if row.get("tool_call_id")
    }
    merged = []
    for label in tool_labels:
        item = dict(label)
        extra = by_id.get(
            (str(label.get("session_id") or ""), str(label.get("tool_call_id") or ""))
        )
        if extra:
            for key in ("cmd_chars", "n_segments", "has_pipe"):
                if extra.get(key) is not None:
                    item[key] = extra[key]
            if extra.get("tool_name") and not item.get("tool_name"):
                item["tool_name"] = extra["tool_name"]
        merged.append(item)
    return merged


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
    label = {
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
    label.update(replay_request_features(record))
    return label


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
    replay_records = replay_records or []
    llm = [
        label
        for record in replay_records
        if (label := labels_from_replay_record(record)) is not None
    ]
    tools = []
    for batch in plugin_batches or []:
        tools.extend(labels_from_plugin_batch(batch))
    replay_tool_features = []
    for record in replay_records:
        replay_tool_features.extend(tool_features_from_replay_record(record))
    tools = merge_tool_command_features(tools, replay_tool_features)
    remaining = remaining_labels_from_replay(replay_records)
    return {
        "llm": llm,
        "tool": tools,
        "remaining": remaining,
        "joined": join_session_labels(llm, tools),
        "plugin_tool_labels": len(tools),
        "plugin_timed_tool_labels": sum(
            1 for row in tools if row.get("exec_ms") is not None
        ),
        "replay_tool_feature_labels": len(replay_tool_features),
        "remaining_labels": len(remaining),
    }
