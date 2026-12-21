"""Audit a recorded parent policy in dispatch order, never score an edit.

The Router owns the feedback and suppression predicates. We replay their
effects against the parent rules and carry the *predicted* window forward.
Actual decisions, models, step numbers and selection methods are not inputs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256

from recipe_lab.evidence import signal_evidence
from recipe_lab.search import parent_diagnostics, rule_replay

_MAX_HOLD_STEPS = 32


@dataclass
class _Window:
    turn: int
    decision: dict
    origin: str
    last: str
    limit: int
    step: int = 0
    closed: bool = False


class _UnknownError(Exception):
    """A missing observation cannot be used to advance a window."""


def _eligible(node, suppressed):
    """Drop consumed positive leaves from this decision only. Preserve NOT."""
    if node.get("type"):
        key = f"{node['type']}:{node.get('name')}"
        return None if key in suppressed else node
    conditions = node.get("conditions")
    if not conditions or node.get("operator") == "NOT":
        return node
    kept = []
    for child in conditions:
        fresh = _eligible(child, suppressed)
        if fresh is not None:
            kept.append(fresh)
        elif node.get("operator") != "OR":
            return None
    return dict(node, conditions=kept) if kept else None


def _evaluate(recipe, row, previous=None, suppressed=None, *, exclude=False):
    # Only after the state checks may we evaluate ordinary conditions.
    decisions = []
    for decision in recipe["decisions"]:
        candidate = dict(decision)
        candidate.pop("tool_turn_hold", None)
        if previous and decision["name"] == previous.decision["name"]:
            if exclude:
                continue
            rules = _eligible(decision.get("rules") or {}, suppressed or {})
            if rules is None:
                continue
            candidate["rules"] = rules
        decisions.append(candidate)
    if (
        row.get("tiered_ranking")
        or row.get("decision_strategy", "priority") != "priority"
    ):
        raise _UnknownError("unsupported_ranking")
    if not any(row.get(k) for k in ("signals", "signal_values", "projections")):
        raise _UnknownError("missing_signals")
    evidence = {
        key: row[key]
        for key in (
            "signals",
            "signal_values",
            "signal_errors",
            "projections",
            "projection_matches_recorded",
        )
        if key in row
    }
    sources = parent_diagnostics.projection_sources(recipe)

    def read(parent, packet, leaf):
        return parent_diagnostics.leaf_value(parent, packet, leaf, sources)

    match, uncertain = rule_replay.select_status(
        dict(recipe, decisions=decisions), evidence, evaluate_leaf=read
    )
    if uncertain or not match:
        raise _UnknownError("unknown_rule")
    if (
        (match.get("algorithm") or {}).get("type", "static") != "static"
        or len(match.get("modelRefs") or []) != 1
        or not rule_replay.route(match)[1]
    ):
        raise _UnknownError("unsupported_selection")
    return next(d for d in recipe["decisions"] if d["name"] == match["name"])


def _advance(recipe, row, trace, prior):
    turn = trace["turn"]
    batch = trace.get("batch", "")
    previous = trace.get("previous")
    reason = trace.get("exit")
    if trace["action"] == "protection":
        raise _UnknownError("unsupported_protection")
    if previous:
        if (
            not prior
            or prior.turn != turn
            or previous != prior.last
            or trace.get("origin") != prior.origin
            or reason in ("prefix", "instruction")
        ):
            raise _UnknownError("missing_window_prefix")
    elif trace.get("origin") or (
        prior
        and not prior.closed
        and trace["active"]
        and reason not in ("prefix", "instruction")
    ):
        raise _UnknownError("unlinked_window")
    if previous and trace["active"] and not prior.closed:
        hold = prior.decision["tool_turn_hold"]
        if trace.get("retry_pending"):
            if not hold.get("retry_steps") or prior.step < hold["steps"]:
                raise _UnknownError("inconsistent_retry")
            if prior.step == prior.limit == hold["steps"] and batch != prior.last:
                prior.limit += hold["retry_steps"]
        elif prior.limit > hold["steps"] and prior.step < prior.limit:
            if reason != "retry_end":
                raise _UnknownError("missing_retry_evidence")
    if reason == "retry_end" and (
        not previous
        or prior.closed
        or not trace["active"]
        or trace.get("retry_pending")
        or prior.limit <= prior.decision["tool_turn_hold"]["steps"]
    ):
        raise _UnknownError("inconsistent_retry")
    if reason in (
        "recovered",
        "changed_feedback",
        "timeout_alternative",
        "limit",
        "retry_end",
    ):
        if not previous or prior.closed or not trace["active"]:
            raise _UnknownError("inconsistent_exit")
        if (reason == "limit") != (prior.step >= prior.limit):
            raise _UnknownError("inconsistent_limit")
    if trace.get("suppressed") and not previous:
        raise _UnknownError("unlinked_suppression")
    if previous and trace["active"] and not prior.closed and prior.step < prior.limit:
        if not reason:
            if not batch or trace.get("suppressed"):
                raise _UnknownError("inconsistent_hold")
            prior.step += int(prior.last != batch)
            prior.last = batch
            return prior.decision, prior, "hold"
    elif previous and trace["active"] and not prior.closed and not reason:
        raise _UnknownError("missing_exit")
    decision = _evaluate(
        recipe, row, prior if previous else None, trace.get("suppressed")
    )
    limit = (decision.get("tool_turn_hold") or {}).get("steps")
    if limit and batch and trace["active"]:
        return decision, _Window(turn, decision, batch, batch, limit), "open"
    if prior:
        prior.closed = True
    return decision, prior, "evaluate"


def _advance_legacy(recipe, row, trace, prior):
    # Old SR emitted separate pre-selection events. A hold reuses the
    # predicted owner, never the decision/model carried by the log event.
    # A non-window dispatch in the old store did not erase the last
    # consumed owner. Only a matching turn may refer to it. A different
    # turn can replace it by opening a new window.
    gate = trace.get("gate")
    if gate and (not prior or prior.turn != trace["turn"]):
        raise _UnknownError("missing_window_prefix")
    if gate == "hold":
        if prior.closed or prior.step >= prior.limit:
            raise _UnknownError("inconsistent_hold")
        prior.step += 1
        return prior.decision, prior, "hold"
    decision = _evaluate(recipe, row, prior, exclude=gate == "filter")
    limit = (decision.get("tool_turn_hold") or {}).get("steps")
    if limit:
        return decision, _Window(trace["turn"], decision, "", "", limit), "open"
    if prior and prior.turn == trace["turn"]:
        prior.closed = True
    return decision, prior, "filter" if gate else "evaluate"


def _legacy_traces(records, events):
    # This input is explicit. Absence of a trace in a modern capture never
    # silently selects an old policy.
    gates = {}
    kinds = {
        "tool_turn_window_held": "hold",
        "tool_turn_window_stale_escalation": "filter",
    }
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("legacy event must be an object")
        key = event.get("request_id")
        kind = kinds.get(event.get("event"))
        if not isinstance(key, str) or not key or not kind:
            continue
        if key in gates:
            raise ValueError("ambiguous tool-window events for one request")
        gates[key] = kind
    if not any(record["request_id"] in gates for record in records):
        raise ValueError("no matching legacy window events")
    traces = {}
    for record in records:
        key = record["request_id"]
        scope = record.get("session_id")
        stamp = record.get("timestamp")
        turn = record.get("turn_index")
        if (
            not isinstance(scope, str)
            or not scope
            or not isinstance(stamp, str)
            or type(turn) is not int
        ):
            continue
        try:
            when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        traces[key] = {
            "session": sha256(scope.encode()).hexdigest(),
            "sequence": when,
            "turn": turn,
            "gate": gates.get(key),
            "committed": True,
        }
    return traces


def _result(row, *, picked=None, reason=None, action=None):
    chosen = rule_replay.route(picked)
    actual = row["decision"], row.get("selected_model")
    result = {
        "request_id": row["request_id"],
        "decision": chosen[0],
        "model": chosen[1],
        "observed_decision": actual[0],
        "observed_model": actual[1],
        "action": action,
        "reason": reason,
        "matched": None if reason else chosen == actual,
    }
    trace = signal_evidence.tool_window(row.get("tool_window"))
    if trace:
        result["tool_window"] = trace
    return result


def _session(recipe, pairs, *, legacy):
    counts = Counter(t["sequence"] for _, t in pairs)
    prior = None
    last = 0
    broken = False
    for row, trace in sorted(pairs, key=lambda pair: pair[1]["sequence"]):
        seq = trace["sequence"]
        try:
            if counts[seq] != 1:
                raise _UnknownError("ambiguous_sequence")
            if not legacy and seq != last + 1:
                raise _UnknownError("dispatch_gap")
            if broken and (legacy or trace.get("previous") or trace.get("suppressed")):
                raise _UnknownError("missing_window_prefix")
            if legacy:
                picked, prior, action = _advance_legacy(recipe, row, trace, prior)
            else:
                picked, prior, action = _advance(recipe, row, trace, prior)
                # Check the receipt only after predicting this dispatch.
                if trace["action"] != action or (
                    action in ("hold", "open")
                    and (trace["step"], trace["limit"]) != (prior.step, prior.limit)
                ):
                    raise _UnknownError("inconsistent_dispatch")
        except _UnknownError as exc:
            prior = None
            broken = True
            yield _result(row, reason=str(exc))
        else:
            broken = False
            yield _result(row, picked=picked, action=action)
        last = seq


def audit(recipe, records, *, legacy_events=None):
    """Compare the captured parent with ordered replay. Never rank candidates."""
    packet = signal_evidence.normalize(records)
    legacy = legacy_events is not None
    traces = _legacy_traces(records, legacy_events) if legacy else {}
    if any(
        record.get("recipe") and record["recipe"] != recipe.get("name")
        for record in records
    ):
        raise ValueError("records include another recipe")
    if legacy and any(
        "tool_window" in record
        or "tool_window" in (record.get("route_diagnostics") or {})
        for record in records
    ):
        raise ValueError("cannot mix current traces and legacy gate events")
    return _audit_packet(recipe, packet, traces if legacy else None)


def parent_summary(recipe, rows):
    """Summarize scoped normalized parent evidence without certifying any edit."""
    packet = {
        "requests": rows,
        "coverage": {"included": len(rows)},
    }
    report = _audit_packet(recipe, packet)
    return {key: report[key] for key in ("coverage", "actions", "unknown_reasons")}


def _audit_packet(recipe, packet, traces=None):
    legacy = traces is not None
    if not any(d.get("tool_turn_hold") for d in recipe.get("decisions") or []):
        raise ValueError("parent recipe has no tool_turn_hold")
    names = [d.get("name") for d in recipe["decisions"]]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("parent decisions need unique names")
    for d in recipe["decisions"]:
        hold = d.get("tool_turn_hold")
        if hold and (
            not isinstance(hold, dict)
            or type(hold.get("steps")) is not int
            or not 1 <= hold["steps"] <= _MAX_HOLD_STEPS
            or type(hold.get("retry_steps", 0)) is not int
            or not 0 <= hold.get("retry_steps", 0) <= _MAX_HOLD_STEPS - hold["steps"]
        ):
            raise ValueError("invalid tool_turn_hold steps")
    sessions = defaultdict(list)
    results = []
    for row in packet["requests"]:
        trace = (
            traces.get(row["request_id"])
            if legacy
            else signal_evidence.tool_window(row.get("tool_window"))
        )
        if not row.get("selected_model"):
            results.append(_result(row, reason="unverified_parent_model"))
        elif not trace:
            results.append(_result(row, reason="missing_window_trace"))
        elif not trace["committed"]:
            results.append(_result(row, reason="uncommitted"))
        else:
            sessions[trace["session"]].append((row, trace))
    for key in sorted(sessions):
        results.extend(_session(recipe, sessions[key], legacy=legacy))
    reasons = Counter(r["reason"] for r in results if r["reason"])
    matched = sum(r["matched"] is True for r in results)
    unknown = sum(reasons.values())
    decidable = len(results) - unknown
    return {
        "schema": "recipe-lab-window-audit-v1",
        "mode": "legacy_events" if legacy else "dispatch_trace",
        "recipe": recipe.get("name"),
        "coverage": {
            **packet["coverage"],
            "decidable": decidable,
            "unknown": unknown,
            "matched": matched,
            "mismatched": decidable - matched,
        },
        "actions": dict(Counter(r["action"] for r in results if r["action"])),
        "unknown_reasons": dict(sorted(reasons.items())),
        "rows": results,
    }
