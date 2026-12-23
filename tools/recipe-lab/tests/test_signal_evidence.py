"""The signal-evidence packet keeps observed routing facts and reports gaps."""

import json

import pytest
from recipe_lab.evidence import signal_evidence


def record(**overrides):
    base = {
        "id": "replay-1",
        "request_id": "req-1",
        "decision": "code",
        "decision_priority": 450,
        "selected_model": "glm-5.3",
        "duration_ms": 1200,
        "lifecycle_state": "completed",
        "signals": {"context": ["long_input"], "decision": ["code"]},
        "signal_values": {
            "systemone:task:code": 0.82,
            "systemone:task:stem": 0.11,
            "systemone:difficulty": 3.0,
        },
        "projections": ["effort_high"],
        "projection_scores": {"effort": 0.91},
    }
    base.update(overrides)
    return base


def test_generation_evidence_keeps_zero_but_not_content_or_partial_outcomes():
    limits = {"reasoning_budget_tokens": 128, "output_limit": 512}
    flags = {"no_answer": False, "reasoning_budget_reached": False, "truncated": True}
    accounting = {
        "generation": {**limits, **flags, "text": "private"},
        "reasoning_tokens": 0,
    }
    row = record(cost_accounting=accounting, completion_tokens=512)
    assert signal_evidence.normalize([row])["requests"][0]["generation"] == {
        **limits,
        **flags,
        "reasoning_tokens": 0,
        "completion_tokens": 512,
    }
    accounting["partial_usage"] = True
    assert signal_evidence.normalize([row])["requests"][0]["generation"] == limits
    accounting["generation"] = {"output_limit": True, "no_answer": "false"}
    assert "generation" not in signal_evidence.normalize([row])["requests"][0]
    accounting.pop("generation")
    accounting.pop("partial_usage")
    assert signal_evidence.normalize([row])["requests"][0]["generation"] == {
        "completion_tokens": 512,
        "reasoning_tokens": 0,
    }


@pytest.mark.parametrize(
    "milestones, expected",
    [
        ({"first_token_ms": 1}, "unknown"),
        ({"hold_keepalives": 2}, "held_stream"),
        ({"first_event_ms": 1, "first_reasoning_ms": 2}, "reasoning_without_answer"),
        ({"first_event_ms": 1, "first_reasoning_ms": 101}, "unknown"),
        ({"first_reasoning_ms": 1, "first_answer_ms": 2}, "answer_started"),
        ({"first_tool_item_ms": 2, "hold_keepalives": 1}, "answer_started"),
    ],
)
def test_partial_progress_does_not_reconstruct_terminal_usage(milestones, expected):
    upstream = {"start_ms": 0, "duration_ms": 100, **milestones}
    row = record(
        route_diagnostics={"stage_timings": {"upstream": upstream}},
        cost_accounting={"partial_usage": True, "reasoning_tokens": 100},
        completion_tokens=100,
    )
    observed = signal_evidence.normalize([row])["requests"][0]
    assert observed["generation_progress"] == expected
    assert "generation" not in observed
    row.update(
        lifecycle_state="aborted",
        terminal_reason="client_canceled",
        response_status=200,
    )
    row.pop("cost_accounting")
    assert not signal_evidence.normalize([row])["requests"]
    observed = signal_evidence.normalize([row], client_canceled={"replay-1"})[
        "requests"
    ][0]
    assert observed["generation_progress"] == expected
    assert observed["client_canceled"] and "generation" not in observed


def test_completion_log_and_store_join_the_same_request():
    stored = record(signals={"decision": ["task:code"]})
    logged = dict(stored, event="router_replay_complete")
    logged["replay_id"] = logged.pop("id")
    packet = signal_evidence.normalize([logged])
    assert packet == signal_evidence.normalize([stored])
    assert signal_evidence.request_key(packet["requests"][0]) == "replay-1"


def test_conflicting_replay_identities_are_rejected():
    with pytest.raises(ValueError, match="conflicting replay"):
        signal_evidence.normalize([record(replay_id="another-replay")])


def test_empty_decision_matches_survive_packet_normalization():
    packet = signal_evidence.normalize([record(signals={"decision": []})])
    assert packet["requests"][0]["signals"] == {"decision": []}


def test_choice_profile_separates_winners_matches_and_unresolved_rows():
    question = {"type": "choice", "choices": [{"key": "code"}, {"key": "stem"}]}
    recipe = {"signals": {"systemone": [{"name": "task", "question": question}]}}
    rows = [
        record(),
        record(signal_values={"systemone:task:code": 0.5, "systemone:task:stem": 0.5}),
        record(
            signals={"decision": ["task:stem"]},
            signal_values={"systemone:task:stem": 0.9},
        ),
    ]
    profile = signal_evidence.choice_profile(recipe, rows)["task"]
    assert profile["requests"] == 3
    assert profile["ties"] == profile["incomplete"] == 1
    assert profile["options"] == {
        "code": {"wins": 1, "recorded_matches": 0, "min": 0.5, "max": 0.82},
        "stem": {"wins": 0, "recorded_matches": 1, "min": 0.11, "max": 0.9},
    }


def test_packet_keeps_observed_signal_values():
    packet = signal_evidence.normalize([record()])
    (row,) = packet["requests"]
    assert row["decision"] == "code"
    assert row["selected_model"] == "glm-5.3"
    assert row["duration_ms"] == 1200
    assert row["signal_values"]["systemone:task:code"] == 0.82
    assert row["signals"] == {"context": ["long_input"], "decision": ["code"]}
    assert row["projection_scores"] == {"effort": 0.91}
    assert row["replay_id"] == "replay-1"
    assert packet["coverage"] == {"records": 1, "included": 1, "excluded": {}}
    without = signal_evidence.normalize([record(request_id="req-2", id=None)])
    assert without["requests"][0]["replay_id"] is None


def test_records_without_routing_facts_are_reported_not_dropped():
    packet = signal_evidence.normalize(
        [
            record(request_id="a"),
            record(request_id="b", decision=""),
            record(request_id="c", selected_model=""),
            record(request_id="d", duration_ms=None),
            record(request_id="e", lifecycle_state="streaming"),
        ]
    )
    assert [row["request_id"] for row in packet["requests"]] == ["a"]
    assert packet["coverage"]["excluded"] == {
        "lifecycle_streaming": 1,
        "no_decision": 1,
        "no_duration": 1,
        "no_selected_model": 1,
    }


def test_demand_comes_from_the_provider_bound_stage():
    snapshots = [
        {"stage": stage, "total_demand_known": True, "total_demand_tokens": tokens}
        for stage, tokens in [("original", 100), ("provider_bound", 54)]
    ]
    snapshots[1]["reserved_output_tokens"] = 24
    (row,) = signal_evidence.normalize(
        [record(route_diagnostics={"request_demand_snapshots": snapshots})]
    )["requests"]
    assert row["provider_bound_demand_tokens"] == 54
    assert row["provider_bound_reserved_output_tokens"] == 24


@pytest.mark.parametrize(
    "snapshots",
    [
        [],
        [{"stage": "original"}],
        [{"total_demand_known": False}],
        [{"total_demand_known": 1}],
        [{"total_demand_tokens": -1}],
        [{"total_demand_tokens": True}],
        [{"reserved_output_tokens": 51}],
        [{}, {}],
    ],
)
def test_missing_or_ambiguous_demand_stays_unknown(snapshots):
    base = {
        "stage": "provider_bound",
        "total_demand_known": True,
        "total_demand_tokens": 50,
    }
    (row,) = signal_evidence.normalize(
        [
            record(
                route_diagnostics={
                    "request_demand_snapshots": [base | s for s in snapshots]
                }
            )
        ]
    )["requests"]
    assert "provider_bound_demand_tokens" not in row
    assert "provider_bound_reserved_output_tokens" not in row


def test_duplicate_or_missing_request_id_is_rejected():
    with pytest.raises(ValueError, match="duplicate request_id"):
        signal_evidence.normalize([record(), record()])
    with pytest.raises(ValueError, match="lacks a request_id"):
        signal_evidence.normalize([record(request_id="")])


def test_packet_is_byte_stable(tmp_path):
    records = [record(request_id="b"), record(request_id="a")]
    first = tmp_path / "one.json"
    second = tmp_path / "two.json"
    signal_evidence.write(signal_evidence.normalize(records), first)
    signal_evidence.write(signal_evidence.normalize(list(reversed(records))), second)
    assert first.read_bytes() == second.read_bytes()
    packet = json.loads(first.read_text(encoding="utf-8"))
    assert [row["request_id"] for row in packet["requests"]] == ["a", "b"]


def test_load_records_accepts_array_and_jsonl(tmp_path):
    array = tmp_path / "array.json"
    array.write_text(json.dumps([record()]), encoding="utf-8")
    lines = tmp_path / "records.jsonl"
    lines.write_text(
        "\n".join(json.dumps(record(request_id=str(i))) for i in range(2)) + "\n",
        encoding="utf-8",
    )
    assert len(signal_evidence.load_records(array)) == 1
    assert len(signal_evidence.load_records(lines)) == 2
