"""Dispatch replay must reconstruct ownership before looking at the answer."""

import json

import pytest
from recipe_lab import cli
from recipe_lab.evidence import signal_evidence
from recipe_lab.search import rule_replay, window_replay

A, B, C = ("a" * 64, "b" * 64, "c" * 64)
REPEAT = "conversation:repeat"
TIMEOUT = "conversation:timeout"


def _recipe():
    return {
        "name": "sample",
        "signals": {
            "conversation": [
                {"name": name, "feature": {"type": "exists"}}
                for name in ("repeat", "timeout")
            ]
        },
        "decisions": [
            {
                "name": "repair",
                "priority": 10,
                "tool_turn_hold": {"steps": 1},
                "rules": {
                    "operator": "OR",
                    "conditions": [
                        {"type": "conversation", "name": name}
                        for name in ("repeat", "timeout")
                    ],
                },
                "modelRefs": [{"model": "expert"}],
            },
            {"name": "work", "modelRefs": [{"model": "worker"}]},
        ],
    }


def _row(seq, action="evaluate", *, repeat=0, timeout=0, **trace):
    expert = action in ("open", "hold")
    return {
        "request_id": f"request-{100-seq}",
        "lifecycle_state": "completed",
        "duration_ms": 7,
        "recipe": "sample",
        "selected_model": "expert" if expert else "worker",
        "decision": "repair" if expert else "work",
        "signal_values": {} if action == "hold" else {REPEAT: repeat, TIMEOUT: timeout},
        "tool_window": {
            "version": 1,
            "session": "0" * 64,
            "sequence": seq,
            "committed": True,
            "active": True,
            "turn": 1,
            "batch": A,
            "action": action,
            "step": 0,
            "limit": int(expert),
            **trace,
        },
    }


def _opening():
    return _row(1, "open", repeat=1, triggers=[REPEAT])


def test_retry_extension_needs_independent_evidence_and_ends_early():
    recipe = _recipe()
    recipe["decisions"][0]["tool_turn_hold"]["retry_steps"] = 2
    rows = [
        _opening(),
        _row(2, "hold", batch=B, previous=A, origin=A, step=1),
        _row(
            3,
            "hold",
            batch=C,
            previous=B,
            origin=A,
            step=2,
            limit=3,
            retry_pending=True,
        ),
        _row(4, batch="d" * 64, previous=C, origin=A, exit="retry_end"),
    ]
    assert window_replay.audit(recipe, rows)["coverage"]["matched"] == 4
    del rows[2]["tool_window"]["retry_pending"]
    report = window_replay.audit(recipe, rows)
    assert report["rows"][2]["reason"] == "missing_exit"


def _timed_rows():
    first = dict(_row(1), timestamp="2026-01-01T01:00:00.100Z")
    second = dict(
        _row(2, batch=B, parent_batch=A, revisited=True),
        timestamp="2026-01-01T01:00:00.507Z",
    )
    return first, second


def test_tool_wait_is_post_dispatch_diagnostics_only():
    first, second = _timed_rows()
    first["route_diagnostics"] = {"tool_window": first.pop("tool_window")}
    second["tool_window"]["private"] = "ignored"
    rows = signal_evidence.normalize([second, first])["requests"]
    assert "tool_wait_ms" not in rows[1]
    assert rows[0]["tool_wait_ms"] == 400
    assert rows[0]["tool_window"]["revisited"]
    assert "private" not in rows[0]["tool_window"]
    assert rows[0]["signal_values"] == second["signal_values"]
    assert rows[0]["duration_ms"] == 7
    usual = window_replay.audit(_recipe(), [first, second])
    second["timestamp"] = "2026-01-01T05:00:00.000Z"
    assert window_replay.audit(_recipe(), [first, second]) == usual


@pytest.mark.parametrize(
    "changes",
    [
        {"turn": 2},
        {"sequence": 3},
        {"session": C},
        {"batch": A},
        {"parent_batch": C},
        {"parent_batch": "not-a-digest"},
        {"active": False},
        {"committed": False},
    ],
)
def test_wait_requires_adjacent_unambiguous_serial_prefix(changes):
    first, second = _timed_rows()
    second["tool_window"].update(changes)
    rows = signal_evidence.normalize([first, second])["requests"]
    assert all("tool_wait_ms" not in row for row in rows)


def test_no_estimate_for_overlaps_cache_errors_or_duplicate_sequences():
    first, second = _timed_rows()
    for before in [
        dict(first, duration_ms=500),
        dict(first, timestamp="invalid"),
        dict(first, timestamp="2026-01-01T01:00:00"),
        dict(first, response_status=500),
        dict(first, from_cache=True),
    ]:
        rows = signal_evidence.normalize([before, second])["requests"]
        assert all("tool_wait_ms" not in row for row in rows)
    duplicate = dict(first, request_id="another")
    rows = signal_evidence.normalize([first, duplicate, second])["requests"]
    assert all("tool_wait_ms" not in row for row in rows)


def test_interleaving_resend_limit_and_fresh_or_branch():
    first = _opening()
    first["route_diagnostics"] = {"tool_window": first.pop("tool_window")}
    resend = _row(2, "hold", previous=A, origin=A)
    following = _row(3, "hold", batch=B, previous=A, origin=A, step=1)
    spent = _row(
        4,
        batch=C,
        previous=B,
        origin=A,
        exit="limit",
        repeat=1,
        suppressed={REPEAT: "same_run"},
    )
    fresh = _row(
        5,
        "open",
        batch=C,
        previous=B,
        origin=A,
        repeat=1,
        timeout=1,
        suppressed={REPEAT: "same_run"},
        triggers=[TIMEOUT],
    )
    other = dict(_row(1, session=B), request_id="other")
    report = window_replay.audit(
        _recipe(), [fresh, following, other, spent, first, resend]
    )
    assert report["coverage"]["matched"] == 6
    assert report["actions"] == {"open": 2, "hold": 2, "evaluate": 2}
    assert [r["request_id"] for r in report["rows"]] == [
        row["request_id"] for row in (first, resend, following, spent, fresh, other)
    ]
    # A dispatch trace is insufficient evidence for a counterfactual edit.
    packet = signal_evidence.normalize([first])
    assert rule_replay.select_status(_recipe(), packet["requests"][0]) == (None, True)


def test_observed_decision_model_and_trigger_do_not_drive_selection():
    first = dict(
        _opening(),
        decision="work",
        selected_model="worker",
        selection_method="hold_decision",
    )
    first["tool_window"]["triggers"] = [TIMEOUT]
    held = _row(2, "hold", previous=A, origin=A, step=1, batch=B)
    report = window_replay.audit(_recipe(), [held, first])
    assert report["coverage"]["mismatched"] == 1
    assert [r["model"] for r in report["rows"]] == ["expert", "expert"]
    assert [r["matched"] for r in report["rows"]] == [False, True]


@pytest.mark.parametrize(
    "reason", ["recovered", "changed_feedback", "timeout_alternative"]
)
def test_exit_retains_consumed_evidence_only_for_owner(reason):
    parent = _recipe()
    parent["decisions"].insert(
        1,
        {
            "name": "independent",
            "priority": 3,
            "modelRefs": [{"model": "worker"}],
            "rules": {"type": "conversation", "name": "repeat"},
        },
    )
    second = _row(
        2,
        batch=B,
        previous=A,
        origin=A,
        repeat=1,
        exit=reason,
        suppressed={REPEAT: "no_new_failure"},
    )
    second["decision"] = "independent"
    report = window_replay.audit(parent, [_opening(), second])
    assert report["coverage"]["matched"] == 2


def test_consumption_drops_entire_conjunction_and_preserves_not():
    repeated = {"type": "conversation", "name": "repeat"}
    guard = {"operator": "NOT", "conditions": [repeated]}
    both = {"operator": "AND", "conditions": [repeated, guard]}
    rules = {"operator": "OR", "conditions": [both, guard]}
    assert window_replay._eligible(rules, {REPEAT: "same_run"}) == dict(
        rules, conditions=[guard]
    )


@pytest.mark.parametrize("reason", ["instruction", "prefix"])
def test_reset_and_uncommitted_requests_do_not_consume_steps(reason):
    cancelled = dict(_row(9), lifecycle_state="cancelled")
    rejected = _row(8, committed=False)
    second = _row(2, exit=reason, batch=B, turn=2 if reason == "instruction" else 1)
    report = window_replay.audit(_recipe(), [_opening(), cancelled, rejected, second])
    assert report["coverage"]["matched"] == 2
    assert report["coverage"]["excluded"] == {"lifecycle_cancelled": 1}
    assert report["unknown_reasons"] == {"uncommitted": 1}


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"sequence": 3}, "dispatch_gap"),
        ({"origin": C}, "missing_window_prefix"),
        ({"previous": C}, "missing_window_prefix"),
        ({"step": 0}, "inconsistent_dispatch"),
        ({"limit": 7}, "inconsistent_dispatch"),
        ({"exit": "limit"}, "inconsistent_limit"),
        ({"action": "protection"}, "unsupported_protection"),
        ({"action": "evaluate"}, "inconsistent_dispatch"),
        ({"version": True}, "missing_window_trace"),
        ({"session": "raw private session"}, "missing_window_trace"),
        ({"suppressed": {REPEAT: "same_run"}}, "inconsistent_hold"),
    ],
)
def test_missing_or_inconsistent_history_is_unknown(updates, reason):
    held = _row(2, "hold", previous=A, origin=A, step=1, batch=B)
    held["tool_window"].update(updates)
    report = window_replay.audit(_recipe(), [_opening(), held])
    assert report["unknown_reasons"] == {reason: 1}
    assert report["coverage"]["mismatched"] == 0
    assert (
        report["rows"][-1 if reason != "missing_window_trace" else 0]["matched"] is None
    )


def test_ambiguous_order_missing_observations_and_nonstatic_model():
    second = dict(_row(1), request_id="twin")
    assert window_replay.audit(_recipe(), [_opening(), second])["unknown_reasons"] == {
        "ambiguous_sequence": 2
    }
    assert window_replay.audit(_recipe(), [dict(_row(1), signal_values={})])[
        "unknown_reasons"
    ] == {"missing_signals": 1}
    assert window_replay.audit(_recipe(), [dict(_row(1), signal_values={TIMEOUT: 0})])[
        "unknown_reasons"
    ] == {"unknown_rule": 1}
    parent = _recipe()
    parent["decisions"][0]["modelRefs"].append({"model": "another"})
    assert window_replay.audit(parent, [_opening()])["unknown_reasons"] == {
        "unsupported_selection": 1
    }
    with pytest.raises(ValueError, match="another recipe"):
        window_replay.audit(parent, [dict(_opening(), recipe="different")])


def test_legacy_compaction_preserves_old_filtered_owner_without_replaying_answers():
    records = [
        _opening(),
        _row(2, "hold"),
        _row(3),
        _row(4, repeat=1),
    ]
    for i, row in enumerate(records):
        del row["tool_window"]
        row.update(
            timestamp=f"2025-01-01T01:01:0{i}Z",
            session_id="private",
            turn_index=1 if i == 2 else 3,
        )
    events = [
        {
            "request_id": records[1]["request_id"],
            "event": "tool_turn_window_held",
            "decision": "wrong",
            "model": "wrong",
        },
        {
            "request_id": records[3]["request_id"],
            "event": "tool_turn_window_stale_escalation",
        },
    ]
    report = window_replay.audit(_recipe(), records[::-1], legacy_events=events)
    assert report["coverage"]["matched"] == 4
    assert report["actions"] == {"open": 1, "hold": 1, "evaluate": 1, "filter": 1}
    assert "private" not in json.dumps(report)
    assert window_replay.audit(_recipe(), records)["coverage"]["unknown"] == 4
    with pytest.raises(ValueError, match="ambiguous"):
        window_replay.audit(_recipe(), records, legacy_events=events * 2)
    with pytest.raises(ValueError, match="no matching"):
        window_replay.audit(_recipe(), records, legacy_events=[])
    with pytest.raises(ValueError, match="cannot mix"):
        window_replay.audit(_recipe(), [_opening(), *records[1:]], legacy_events=events)


def test_cli_audits_parent_and_omits_tool_payload(tmp_path):
    config, records, report = [
        tmp_path / name for name in ("config.yaml", "records.jsonl", "report.json")
    ]
    config.write_text(json.dumps({"recipes": [_recipe()]}))
    first = _opening()
    first["tool_window"].update(command="private command", result="private output")
    records.write_text(json.dumps(first) + "\n")
    assert (
        cli.main(
            [
                "audit-tool-windows",
                "--config",
                str(config),
                "--records",
                str(records),
                "--output",
                str(report),
            ]
        )
        == 0
    )
    assert json.loads(report.read_text())["coverage"]["matched"] == 1
    assert "private" not in report.read_text()
