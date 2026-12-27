"""Keep the router's per-request signal values as offline routing evidence.

The router replay record already carries what a routing signature needs: the
matched decision, the selected model, the observed duration and the signal
values the decision model produced. The window signature only reads the wire
shape, so it cannot replay edits on choice, score or projection signals.

This module normalizes those records into one deterministic packet. A record
that did not carry a field is reported as excluded with a reason instead of
being treated as an observed value.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from http import HTTPStatus
from pathlib import Path

from recipe_lab.core import durable
from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.evidence.session_cases import record_phase_of

SCHEMA = "recipe-lab-signal-evidence-v1"

SIGNAL_LISTS = (
    "keyword",
    "domain",
    "fact_check",
    "user_feedback",
    "turn_relation",
    "language",
    "context",
    "complexity",
    "modality",
    "authz",
    "jailbreak",
    "safety",
    "pii",
    "conversation",
    "metadata",
    "input_modality",
    "agent",
    "decision",
)


def load_records(path):
    """Read replay records from a JSON array or a JSONL file."""
    raw = Path(path).read_text(encoding="utf-8")
    stripped = raw.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise ValueError("replay file must hold a JSON array or JSONL objects")
        return [row for row in data if isinstance(row, dict)]
    records = []
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        check(isinstance(row, dict), "replay JSONL lines must be objects")
        records.append(row)
    return records


def _signal_lists(record):
    signals = record.get("signals")
    if not isinstance(signals, dict):
        return {}
    kept = {}
    for key in SIGNAL_LISTS:
        value = signals.get(key)
        # An explicit empty match list is different from a missing capture.
        if isinstance(value, list):
            kept[key] = [item for item in value if isinstance(item, str)]
    return {key: kept[key] for key in sorted(kept)}


def _float_map(record, key):
    value = record.get(key)
    if not isinstance(value, dict):
        return {}
    kept = {}
    for name, score in value.items():
        if (
            isinstance(name, str)
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
        ):
            kept[name] = float(score)
    return {name: kept[name] for name in sorted(kept)}


def _exclusion(record, *, canceled=False):
    state = record.get("lifecycle_state")
    if not canceled and isinstance(state, str) and state and state != "completed":
        return f"lifecycle_{state}"
    if not record.get("decision"):
        return "no_decision"
    if not record.get("selected_model"):
        return "no_selected_model"
    duration = record.get("duration_ms")
    if type(duration) is not int or duration < 0:
        return "no_duration"
    return None


def _provider_bound_demand(diagnostics):
    """Keep one unambiguous router estimate for the dispatched request."""
    snapshots = diagnostics.get("request_demand_snapshots")
    if not isinstance(snapshots, list):
        return {}
    bound = [
        row
        for row in snapshots
        if isinstance(row, dict) and row.get("stage") == "provider_bound"
    ]
    if len(bound) != 1 or bound[0].get("total_demand_known") is not True:
        return {}
    total = bound[0].get("total_demand_tokens")
    reserve = bound[0].get("reserved_output_tokens")
    if type(total) is not int or total < 0:
        return {}
    fields = {"provider_bound_demand_tokens": total}
    if reserve is not None:
        if type(reserve) is not int or not 0 <= reserve <= total:
            return {}
        fields["provider_bound_reserved_output_tokens"] = reserve
    return fields


def _generation(record):
    """Carry only observed scalar limits and terminal evidence from the served call."""
    accounting = record.get("cost_accounting")
    if not isinstance(accounting, dict):
        return {}
    raw = accounting.get("generation", {})
    if not isinstance(raw, dict):
        return {}
    observed = {}
    for field in ("reasoning_budget_tokens", "output_limit"):
        value = raw.get(field)
        if type(value) is int and value >= (1 if field == "output_limit" else 0):
            observed[field] = value
    if raw and not observed:
        return {}
    if (
        accounting.get("partial_usage") is not True
        and record.get("lifecycle_state", "completed") == "completed"
    ):
        for field in ("reasoning_budget_reached", "truncated", "no_answer"):
            if type(raw.get(field)) is bool:
                observed[field] = raw[field]
        for source, field in (
            (accounting, "reasoning_tokens"),
            (record, "completion_tokens"),
        ):
            value = source.get(field)
            if type(value) is int and value >= 0:
                observed[field] = value
    return {"generation": observed} if observed else {}


def stream_offsets(record):
    """Only compare upstream milestones inside the observed interval."""
    diagnostics = record.get("route_diagnostics")
    stages = diagnostics.get("stage_timings") if isinstance(diagnostics, dict) else None
    timing = stages.get("upstream") if isinstance(stages, dict) else None
    if not isinstance(timing, dict):
        return {}

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    start = timing.get("start_ms")
    duration = timing.get("duration_ms")
    if not (finite(start) and finite(duration) and duration >= 0):
        return {}
    result = {"duration_ms": duration}
    for field in (
        "first_byte_ms",
        "first_event_ms",
        "first_token_ms",
        "first_reasoning_ms",
        "first_answer_ms",
        "first_tool_item_ms",
        "first_live_release_ms",
    ):
        value = timing.get(field)
        if finite(value) and start <= value <= start + duration + 0.001:
            result[field] = round(value - start, 3)
    comments = timing.get("hold_keepalives")
    if type(comments) is int and comments > 0:
        result["hold_keepalives"] = comments
    return result


def _incomplete_progress(record):
    """Keep a coarse observation only. A cancellation alone says nothing about why."""
    cost = record.get("cost_accounting")
    partial = isinstance(cost, dict) and cost.get("partial_usage") is True
    if record.get("from_cache") or not (
        partial or record.get("lifecycle_state") == "aborted"
    ):
        return {}
    timing = stream_offsets(record)
    if "first_answer_ms" in timing or "first_tool_item_ms" in timing:
        state = "answer_started"
    elif "first_event_ms" in timing and "first_reasoning_ms" in timing:
        state = "reasoning_without_answer"
    elif timing.get("hold_keepalives"):
        state = "held_stream"
    else:
        state = "unknown"
    return {"generation_progress": state}


def client_fingerprint(record):
    """Match the Router's client and request class without copying raw headers."""
    agent = record.get("agent")
    if isinstance(agent, dict) and agent.get("harness"):
        return digest(
            json.dumps([agent["harness"], agent.get("request_class")]).encode()
        )
    return None


def route_event(row):
    """Separate decision opportunities from consequences of a pinned choice."""
    move = row.get("ladder_move")
    if move in ("handoff", "return", "hold"):
        return move
    if row.get("selection_method") == "hold_decision":
        # A new instruction with no reading starts on its configured binding.
        return "no_reading" if move == "fresh" else "hold"
    if row.get("selection_method") == "retention_move":
        return "retention"
    return "decision"


def opportunity_counts(rows, *, legacy=False):
    """Order by session reach, then decisions. Unkeyed evidence stays useful."""
    decisions = Counter()
    sessions = defaultdict(set)
    for row in rows:
        name = row.get("decision")
        decisions[name] += 1
        if not legacy and row.get("session_sha256"):
            sessions[name].add(row["session_sha256"])
    # Encode the two sort keys together so absent lanes still sort as zero.
    return Counter(
        {
            name: len(sessions[name]) * (len(rows) + 1) + count
            for name, count in decisions.items()
        }
    )


def _diagnostic_fields(record):
    """Keep trace references and observed input stage without copying prompt text."""
    diagnostics = record.get("route_diagnostics") or {}
    check(isinstance(diagnostics, dict), "route_diagnostics must be an object")
    extra = _provider_bound_demand(diagnostics)
    extra.update(_generation(record))
    extra.update(_incomplete_progress(record))
    policy = record.get("session_policy")
    gate = policy.get("fresh_gate") if isinstance(policy, dict) else None
    if isinstance(gate, dict) and gate.get("mode") in ("observe", "apply"):
        extra["fresh_gate"] = {
            k: gate[k]
            for k in (
                "code",
                "score",
                "threshold",
                "mode",
                "calibration_id",
                "type_source",
                "applied",
            )
            if k in gate and isinstance(gate[k], (float, int, str, bool))
        }
    if identity := client_fingerprint(record):
        extra["client_sha256"] = identity
    session = record.get("session_id") or record.get("conversation_id")
    if isinstance(session, str) and session:
        extra["session_sha256"] = digest(session.encode())
    method = record.get("selection_method") or diagnostics.get("selection_method")
    if isinstance(method, str) and method:
        extra["selection_method"] = method
    errors = diagnostics.get("signal_errors") or {}
    if errors:
        extra["signal_errors"] = {
            name: (
                "timeout"
                if any(
                    term in str(reason).lower()
                    for term in ("timeout", "timed out", "deadline")
                )
                else "error"
            )
            for name, reason in errors.items()
        }
    phase = diagnostics.get("session_phase") or record_phase_of(
        {"session_policy": record.get("session_policy")}
    )
    body = record.get("request_body")
    if phase:
        extra["stage"] = f"session:{phase}"
    elif body and not record.get("request_body_truncated"):
        try:
            wire = json.loads(body) if isinstance(body, str) else body
        except ValueError:
            wire = None
        messages = wire.get("messages") if isinstance(wire, dict) else None
        if isinstance(messages, list) and messages and isinstance(messages[-1], dict):
            role = messages[-1].get("role")
            if role in ("system", "developer", "user", "assistant", "tool", "function"):
                extra["stage"] = f"last_message:{role}"
    for key in (
        "request_body_truncated",
        "prompt_truncated",
        "prompt_original_bytes",
        "prompt_tokens",
        "completion_tokens",
    ):
        if key in record:
            extra[key] = record[key]
    for key in ("reasoning_mode", "reasoning_effort", "ladder_move", "turn_kind"):
        value = record.get(key)
        if isinstance(value, str) and value:
            extra[key] = value
    if isinstance(record.get("projections"), list):
        extra["projection_matches_recorded"] = True
    if isinstance(record.get("scan_coverage"), dict):
        extra["scan_coverage"] = dict(record["scan_coverage"])
    ranking = diagnostics.get("decision_ranking") or {}
    if ranking.get("strategy"):
        extra["decision_strategy"] = ranking["strategy"]
    if ranking.get("tiered"):
        extra["tiered_ranking"] = True
    return extra


def _replay_id(record):
    """Store exports use id and Router completion logs use replay_id."""
    identities = {
        value
        for value in (record.get("id"), record.get("replay_id"))
        if isinstance(value, str) and value
    }
    if len(identities) > 1:
        raise ValueError("conflicting replay IDs on one request")
    return next(iter(identities), None)


def normalize(records, *, client_canceled=frozenset()):
    """Return one packet with the observed routing facts per request."""
    rows, excluded, seen = [], {}, set()
    for record in records:
        check(isinstance(record, dict), "replay record must be an object")
        request_id = record.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("replay record lacks a request_id")
        if request_id in seen:
            raise ValueError(f"duplicate request_id {request_id!r}")
        seen.add(request_id)
        canceled = bool(client_canceled) and _replay_id(record) in client_canceled
        if canceled:
            check(
                record.get("lifecycle_state") == "aborted"
                and record.get("terminal_reason") == "client_canceled"
                and record.get("response_status") == HTTPStatus.OK,
                "unverified client cancellation",
            )
        reason = _exclusion(record, canceled=canceled)
        if reason is not None:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        rows.append(
            {
                "request_id": request_id,
                "replay_id": _replay_id(record),
                **({"client_canceled": True} if canceled else {}),
                "decision": record["decision"],
                "decision_priority": record.get("decision_priority"),
                "selected_model": record["selected_model"],
                "duration_ms": record["duration_ms"],
                "signals": _signal_lists(record),
                "signal_values": _float_map(record, "signal_values"),
                "projections": sorted(
                    item
                    for item in (record.get("projections") or [])
                    if isinstance(item, str)
                ),
                "projection_scores": _float_map(record, "projection_scores"),
                **_diagnostic_fields(record),
            }
        )
    rows.sort(key=lambda row: row["request_id"])
    return {
        "schema": SCHEMA,
        "requests": rows,
        "coverage": {
            "records": len(records),
            "included": len(rows),
            "excluded": {key: excluded[key] for key in sorted(excluded)},
        },
    }


def request_key(row):
    """Join normalized packets to harness logs by replay ID when available."""
    replay_id = row.get("replay_id")
    return replay_id if isinstance(replay_id, str) and replay_id else row["request_id"]


def load_packet(path, *, expected_config=None):
    """Read one signal-evidence packet and its per-request rows."""
    raw = Path(path).read_bytes()
    packet = json.loads(raw)
    check(
        packet.get("schema") == SCHEMA,
        "expected a signal-evidence packet",
    )
    check(
        packet.get("split", "dev") == "dev",
        "search requires development signal evidence",
    )
    if expected_config is not None:
        check(
            packet.get("router_config_sha256", expected_config) == expected_config,
            "signal evidence belongs to another parent config",
        )
    rows = packet.get("requests")
    check(isinstance(rows, list), "signal-evidence packet lacks requests")
    seen = set()
    for row in rows:
        check(
            isinstance(row, dict)
            and isinstance(row.get("request_id"), str)
            and row["request_id"]
            and isinstance(row.get("decision"), str)
            and row["decision"],
            "signal-evidence rows need a request_id and a recorded decision",
        )
        key = request_key(row)
        check(key not in seen, f"duplicate signal-evidence request identity: {key}")
        seen.add(key)
    return raw, rows


def choice_profile(recipe, rows):
    """Compare raw option winners with recorded matches on the parent requests."""
    report = {}
    for rule in (recipe.get("signals") or {}).get("systemone") or []:
        question = rule.get("question") or {}
        if question.get("type") != "choice":
            continue
        keys = [item["key"] for item in question.get("choices") or []]
        if not keys:
            continue
        report[rule["name"]] = _choice_counts(rule["name"], keys, rows)
    return report


def _choice_counts(name, keys, rows):
    options = {
        key: {"wins": 0, "recorded_matches": 0, "min": None, "max": None}
        for key in keys
    }
    incomplete = ties = 0
    for row in rows:
        matches = (row.get("signals") or {}).get("decision") or []
        values = row.get("signal_values") or {}
        scores = {}
        for key, stats in options.items():
            if f"{name}:{key}" in matches:
                stats["recorded_matches"] += 1
            value = values.get(f"systemone:{name}:{key}")
            if type(value) not in (int, float) or not 0 <= value <= 1:
                continue
            scores[key] = value
            if stats["min"] is None or value < stats["min"]:
                stats["min"] = value
            if stats["max"] is None or value > stats["max"]:
                stats["max"] = value
        if len(scores) != len(keys):
            incomplete += 1
            continue
        best = max(scores.values())
        winners = [key for key, value in scores.items() if value == best]
        if len(winners) == 1:
            options[winners[0]]["wins"] += 1
        else:
            ties += 1
    return {
        "requests": len(rows),
        "incomplete": incomplete,
        "ties": ties,
        "options": options,
    }


def write(packet, path):
    """Write the packet with a stable key order and one trailing newline."""
    text = json.dumps(packet, indent=2, ensure_ascii=False, sort_keys=True)
    durable.publish(Path(path), (text + "\n").encode("utf-8"), replace=True)
    return path
