"""Request-visible features for the observe estimator. Harness is an input."""

from __future__ import annotations

CAT_FIELDS = (
    "harness",
    "model",
    "request_class",
    "turn_kind",
    "reasoning_effort",
    "last_tool_name",
)
NUM_FIELDS = (
    "in_tool_loop",
    "first_turn",
    "n_messages",
    "n_tool_results",
    "turn_index",
    "prompt_tokens",
    "prompt_chars",
    "cached_prompt_tokens",
    "cache_ratio",
    "last_len",
    "user_len",
    "prev_completion",
    "last_tool_chars",
    "text_len",
    "newly_append_tokens",
    "n_user_messages",
    "n_offered_tools",
    "n_trace_steps",
    "spent_instruction_requests",
    "session_history_len",
)


def _num(row: dict, key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def encode_maps(rows: list[dict]) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for field in CAT_FIELDS:
        values = sorted({str(row.get(field) or "") for row in rows})
        maps[field] = {value: index for index, value in enumerate(values)}
    return maps


def feature_row(row: dict, maps: dict[str, dict[str, int]]) -> list[float]:
    prompt = _num(row, "prompt_tokens_feat", _num(row, "prompt_tokens"))
    cached = _num(row, "cached_prompt_tokens")
    prev = row.get("prev_completion")
    values = []
    for field in CAT_FIELDS:
        table = maps[field]
        key = str(row.get(field) or "")
        values.append(float(table[key]) if key in table else float(len(table)))
    values.extend(
        [
            1.0 if row.get("in_tool_loop") else 0.0,
            1.0 if (row.get("turn_index") or 0) == 0 else 0.0,
            _num(row, "n_messages"),
            _num(row, "n_tool_results"),
            _num(row, "turn_index"),
            prompt,
            _num(row, "prompt_chars"),
            cached,
            (cached / prompt) if prompt > 0 else 0.0,
            _num(row, "last_len"),
            _num(row, "user_len"),
            float(prev) if prev is not None else -1.0,
            _num(row, "last_tool_chars"),
            _num(row, "text_len"),
            _num(row, "newly_append_tokens", max(0.0, prompt - cached)),
            _num(row, "n_user_messages"),
            _num(row, "n_offered_tools"),
            _num(row, "n_trace_steps"),
            _num(row, "spent_instruction_requests"),
            _num(row, "session_history_len"),
        ]
    )
    return values


def tool_feature_row(row: dict, maps: dict[str, dict[str, int]]) -> list[float]:
    values = []
    for field in ("harness", "model", "tool_name"):
        table = maps.get(field) or {}
        key = str(row.get(field) or "")
        values.append(float(table[key]) if key in table else float(len(table)))
    values.extend(
        [
            _num(row, "cmd_chars"),
            _num(row, "n_segments", 1.0),
            _num(row, "has_pipe"),
            _num(row, "file_bytes", -1.0),
        ]
    )
    return values


def encode_tool_maps(rows: list[dict]) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for field in ("harness", "model", "tool_name"):
        values = sorted({str(row.get(field) or "") for row in rows})
        maps[field] = {value: index for index, value in enumerate(values)}
    return maps
