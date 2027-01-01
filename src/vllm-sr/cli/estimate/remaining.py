"""Remaining-trajectory labels and the cold-start step fallback.

The live remaining-turn and remaining-step predictions come from
ForecastEstimator. This module only labels Replay and keeps the session-history
fallback used before a GBM head has enough rows.
"""

from __future__ import annotations

from statistics import median

DEFAULT_REMAINING_TURNS = 3.0
DEFAULT_REMAINING_STEPS = 5.0
RECENT_LOOPS = 8
LOOP_WEIGHT = 4.0


def _text(value) -> str:
    if value is None or isinstance(value, (dict, list)):
        return ""
    return str(value)


def _session_id(record: dict) -> str:
    return _text(record.get("session_id") or record.get("run_id"))


def _agent_id(record: dict) -> str:
    agent = record.get("agent")
    if isinstance(agent, dict):
        return _text(agent.get("id") or agent.get("agent_id") or agent.get("thread_id"))
    return _text(record.get("agent_id"))


def _scope_key(record: dict) -> tuple[str, str]:
    session = _session_id(record)
    agent = _agent_id(record)
    request_class = _text(record.get("request_class"))
    if isinstance(record.get("agent"), dict):
        request_class = request_class or _text(record["agent"].get("request_class"))
    is_subagent = request_class in {"subagent", "child"} or (
        bool(agent) and agent != session
    )
    scope = "subagent" if is_subagent else "main"
    return session, f"{scope}:{agent or session}"


def _turn_index(record: dict):
    value = record.get("turn_index")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _completion_tokens(record: dict) -> float:
    value = record.get("completion_tokens")
    if value is None:
        return 0.0
    return float(value)


def _ordered(records: list[dict]) -> list[dict]:
    indexed = list(enumerate(records))

    def key(item):
        index, record = item
        timestamp = _text(record.get("timestamp") or record.get("started_at"))
        return (timestamp, index)

    return [record for _, record in sorted(indexed, key=key)]


def remaining_labels_from_replay(records: list[dict] | None = None) -> list[dict]:
    """Label each replay call with remaining turns, steps, and tokens."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for record in records or []:
        if not isinstance(record, dict) or not _session_id(record):
            continue
        grouped.setdefault(_scope_key(record), []).append(record)

    labels = []
    for (session_id, scope_key), group in grouped.items():
        ordered = _ordered(group)
        turn_ids = []
        seen_turns = []
        for record in ordered:
            turn = _turn_index(record)
            if turn is None:
                turn_ids.append(None)
                continue
            if turn not in seen_turns:
                seen_turns.append(turn)
            turn_ids.append(turn)
        for index, record in enumerate(ordered):
            later = ordered[index:]
            current_turn = turn_ids[index]
            if current_turn is None:
                instruction = later
            else:
                instruction = [
                    item
                    for item, turn in zip(later, turn_ids[index:], strict=False)
                    if turn == current_turn
                ]
            remaining_steps = float(len(instruction))
            remaining_tokens = sum(_completion_tokens(item) for item in instruction)
            remaining_turns = None
            if current_turn is not None:
                later_turns = {
                    turn
                    for turn in turn_ids[index:]
                    if turn is not None and turn != current_turn
                }
                remaining_turns = float(len(later_turns))
            scope, _, agent = scope_key.partition(":")
            labels.append(
                {
                    "kind": "remaining",
                    "source": "replay",
                    "session_id": session_id,
                    "scope": scope,
                    "agent_id": agent if scope == "subagent" else "",
                    "record_id": record.get("record_id") or record.get("id"),
                    "turn_index": current_turn,
                    "remaining_steps": remaining_steps,
                    "remaining_turns": remaining_turns,
                    "remaining_tokens": remaining_tokens,
                    "category": _text(record.get("category") or record.get("decision")),
                    "model": _text(record.get("model") or record.get("selected_model")),
                }
            )
    return labels


def remaining_steps_from_history(
    instruction_request_counts: list[float] | None = None,
    spent: float = 0,
    default: float = DEFAULT_REMAINING_STEPS,
    weight: float = LOOP_WEIGHT,
) -> float:
    """Shrunk median remaining requests among loops that reached `spent`."""
    spent = max(float(spent), 0.0)
    default_remain = max(default - spent, 1.0)
    counts = [
        float(value)
        for value in (instruction_request_counts or [])[-RECENT_LOOPS:]
        if value and float(value) > 0
    ]
    if not counts:
        return default_remain
    survivors = [value - spent for value in counts if value > spent]
    if not survivors:
        return 1.0
    return (default_remain * weight + median(survivors) * len(survivors)) / (
        weight + len(survivors)
    )
