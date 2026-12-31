"""Router Replay adapter tests: fetch mocking + prompt-join semantics."""

from __future__ import annotations

import json
import urllib.error
from unittest import mock

import pytest
from recipe_lab.adapters.router_replay import (
    CaseJoin,
    fetch_replays,
    load_cases,
    record_to_case,
    records_to_cases,
    records_to_rows,
)
from recipe_lab.core.contract import ContractError


def fake_record(
    request_id: str, prompt: str, decision: str, selected: str, **extra
) -> dict:
    record = {
        "request_id": request_id,
        "decision": decision,
        "selected_model": selected,
        "prompt": prompt,
        "signals": {"decision": ["depth"]},
    }
    record.update(extra)
    return record


def evidence_record(request_id: str, prompt: str, decision: str, selected: str) -> dict:
    """A record shaped like the real router wire format (camelCase keys)."""
    return {
        "RequestID": request_id,
        "Decision": decision,
        "SelectedModel": selected,
        "Prompt": prompt,
        "SignalValues": {
            "decision:difficulty": 1.75,
            "decision:domain:code": 0.97,
            "decision:domain:math": 0.01,
        },
        "SignalConfidences": {"decision:domain": 0.97},
        "DecisionTier": 2,
    }


CASES = [
    {
        "case_id": "c1",
        "prompt": "What is the capital of France?",
        "truth": "local_standard",
        "category": "",
    },
    {
        "case_id": "c2",
        "prompt": "Analyse quicksort vs mergesort from first principles.",
        "truth": "cloud_frontier_reasoning",
        "category": "",
    },
]


def test_record_to_case_joins_by_prompt():
    row, state = record_to_case(
        fake_record(
            "r1",
            "What is the capital of France?",
            "local_standard",
            "local/private-qwen",
        ),
        {c["prompt"]: type("C", (), c) for c in CASES},
    )
    assert state == "matched"
    assert row["case_id"] == "c1"
    assert row["truth"] == "local_standard"
    assert row["matched_decision"] == "local_standard"  # F1: pred -> matched_decision
    assert row["routed"] == "local/private-qwen"
    assert row["answer_ok"] is None  # correctness joins later


def test_record_to_case_skip_reasons():
    by_prompt = {c["prompt"]: type("C", (), c) for c in CASES}
    row, state = record_to_case(fake_record("r1", "", "d", "m"), by_prompt)
    assert row is None and state == "no_prompt"
    row, state = record_to_case(
        fake_record("r2", "unlabeled prompt", "d", "m"), by_prompt
    )
    assert row is None and state == "unlabeled"


def test_records_to_cases_dedup_and_stats():
    records = [
        fake_record(
            "r1",
            "What is the capital of France?",
            "local_standard",
            "local/private-qwen",
        ),
        fake_record(
            "r2",
            "What is the capital of France?",
            "local_standard",
            "local/private-qwen",
        ),
        fake_record(
            "r3",
            "Analyse quicksort vs mergesort from first principles.",
            "local_standard",
            "local/private-qwen",
        ),
        {"request_id": "r4"},
    ]
    rows, stats = records_to_cases(records, [type("C", (), c) for c in CASES])
    assert len(rows) == 2
    assert rows[0]["case_id"] == "c1"
    assert rows[1]["case_id"] == "c2"
    assert stats == {
        "matched": 2,
        "no_prompt": 1,
        "unlabeled": 0,
        "duplicate_prompt": 1,
    }


def test_record_to_case_passes_signal_evidence():
    by_prompt = {c["prompt"]: type("C", (), c) for c in CASES}
    row, state = record_to_case(
        evidence_record(
            "r1",
            "What is the capital of France?",
            "local_standard",
            "local/private-qwen",
        ),
        by_prompt,
    )
    assert state == "matched"
    # signal evidence is carried verbatim for later diagnostics (D adapter)
    assert row["signal_values"]["decision:difficulty"] == 1.75
    assert (
        row["signal_values"]["decision:domain:code"] == 0.97
    )  # choice-type: per-choice key
    assert row["signal_confidences"] == {"decision:domain": 0.97}
    assert row["decision_tier"] == 2
    assert row["matched_decision"] == "local_standard"


def test_records_to_rows_flattens_every_record():
    # unlabeled path: no join, no skip; records without a prompt are kept
    records = [
        evidence_record("r1", "prompt one", "local_standard", "m1"),
        {"RequestID": "r2", "Decision": "cloud_frontier"},  # no prompt at all
    ]
    rows = records_to_rows(records)
    assert len(rows) == 2
    assert rows[0]["matched_decision"] == "local_standard"
    assert rows[0]["signal_values"]["decision:domain:math"] == 0.01
    assert rows[1]["request_id"] == "r2"
    assert rows[1]["prompt"] == ""
    assert rows[1]["signal_values"] == {}
    assert rows[1]["decision_tier"] is None


def test_fetch_replays_follows_pagination():
    # 3 pages: the fetcher must follow next_offset until has_more is false
    pages = [
        {
            "data": [
                fake_record("r1", "p1", "d", "m"),
                fake_record("r2", "p2", "d", "m"),
            ],
            "count": 2,
            "total": 3,
            "has_more": True,
            "next_offset": 2,
        },
        {
            "data": [fake_record("r3", "p3", "d", "m")],
            "count": 1,
            "total": 3,
            "has_more": True,
            "next_offset": 3,
        },
        {"data": [], "count": 0, "total": 3, "has_more": False},
    ]
    response = mock.MagicMock()
    response.__enter__ = lambda s: s
    response.__exit__ = lambda s, *a: None
    response.read.side_effect = [json.dumps(p).encode() for p in pages]
    with mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
        records = fetch_replays("http://127.0.0.1:8080")
    assert [r["request_id"] for r in records] == ["r1", "r2", "r3"]
    requested = [call.args[0].full_url for call in urlopen.call_args_list]
    assert "limit=50&offset=0" in requested[0] and "showDetails=true" in requested[0]
    assert "offset=2" in requested[1]
    assert "offset=3" in requested[2]


def test_fetch_replays_halves_page_on_http_413():
    # A page of detailed records can overflow the management API's
    # response-body cap (HTTP 413); the fetcher must retry the same offset
    # with a halved page instead of failing the whole fetch.
    page = {"data": [fake_record("r1", "p1", "d", "m")], "total": 1, "has_more": False}
    response = mock.MagicMock()
    response.__enter__ = lambda s: s
    response.__exit__ = lambda s, *a: None
    response.read.return_value = json.dumps(page).encode()

    def urlopen_side_effect(request, *args, **kwargs):
        if "limit=50" in request.full_url:
            raise urllib.error.HTTPError(request.full_url, 413, "too large", {}, None)
        return response

    with mock.patch(
        "urllib.request.urlopen", side_effect=urlopen_side_effect
    ) as urlopen:
        records = fetch_replays("http://127.0.0.1:8080")
    assert [r["request_id"] for r in records] == ["r1"]
    requested = [call.args[0].full_url for call in urlopen.call_args_list]
    assert "limit=50&offset=0" in requested[0]
    assert "limit=25&offset=0" in requested[1]


def test_record_to_case_carries_timeline_and_lifecycle():
    by_prompt = {c["prompt"]: type("C", (), c) for c in CASES}
    record = fake_record(
        "r1",
        "What is the capital of France?",
        "local_standard",
        "local/private-qwen",
        timestamp="2026-10-28T10:00:00Z",
        lifecycle_state="completed",
    )
    row, state = record_to_case(record, by_prompt)
    assert state == "matched"
    assert row["record_ts"] == "2026-10-28T10:00:00Z"
    assert row["lifecycle_state"] == "completed"
    assert "terminal_reason" not in row  # absent fields keep the row shape
    # an older record wire without these fields still produces a plain row
    row_plain, _ = record_to_case(
        fake_record(
            "r2",
            "What is the capital of France?",
            "local_standard",
            "local/private-qwen",
        ),
        by_prompt,
    )
    assert "record_ts" not in row_plain and "lifecycle_state" not in row_plain


def test_records_to_cases_keeps_failed_records():
    # one prompt, one 503 rejection then a successful retry: the failed
    # record is the interruption evidence and must not be deduped away.
    records = [
        fake_record(
            "r1",
            "What is the capital of France?",
            "local_standard",
            "",
            timestamp="2026-10-28T10:00:00Z",
            lifecycle_state="failed",
            terminal_reason="selection_rejected",
            response_status=503,
        ),
        fake_record(
            "r2",
            "What is the capital of France?",
            "local_standard",
            "local/private-qwen",
            timestamp="2026-10-28T10:00:01Z",
        ),
    ]
    rows, stats = records_to_cases(records, [type("C", (), c) for c in CASES])
    assert len(rows) == 2
    assert rows[0]["lifecycle_state"] == "failed"
    assert rows[0]["routed"] == ""  # a rejection carries no routed model
    assert rows[1]["routed"] == "local/private-qwen"
    assert stats["duplicate_prompt"] == 0


def test_load_cases_rejects_missing_truth(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"case_id": "c1", "prompt": "p"}), encoding="utf-8")
    with pytest.raises(ContractError, match="truth"):
        load_cases(path)


def test_collect_replays_unlabeled_cli(tmp_path, monkeypatch):
    # --unlabeled skips the join and writes one raw row per record
    from recipe_lab import cli

    out = tmp_path / "rows.jsonl"
    monkeypatch.setattr(
        cli, "fetch_replays", lambda *a, **k: [evidence_record("r1", "p1", "d", "m")]
    )
    rc = cli.main(
        [
            "collect-replays",
            "--url",
            "http://127.0.0.1:8080",
            "--unlabeled",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["request_id"] == "r1"
    assert rows[0]["matched_decision"] == "d"


def test_collect_replays_flag_rules(capsys):
    from recipe_lab import cli

    # CLI contract errors print to stderr and exit 2 (exit-code contract)
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "collect-replays",
                "--url",
                "http://x",
                "--unlabeled",
                "--cases",
                "c.jsonl",
                "--output",
                "o.jsonl",
            ]
        )
    assert exc.value.code == 2
    assert "--unlabeled and --cases are mutually exclusive" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        cli.main(["collect-replays", "--url", "http://x", "--output", "o.jsonl"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "one of --cases" in err and "is required" in err


def test_fetch_replays_parses_list():
    payload = {"data": [fake_record("r1", "p", "d", "m")], "total": 1}
    response = mock.MagicMock()
    response.read.return_value = json.dumps(payload).encode()
    response.__enter__ = lambda s: s
    response.__exit__ = lambda s, *a: None
    with mock.patch("urllib.request.urlopen", return_value=response):
        records = fetch_replays("http://127.0.0.1:8080")
    assert len(records) == 1 and records[0]["request_id"] == "r1"


def test_records_to_rows_reads_go_wire_shape_and_nested_metadata():
    go_tool_body = json.dumps(
        {
            "Messages": [
                {
                    "Role": "tool",
                    "Content": [
                        {
                            "Kind": "tool_result",
                            "ToolResult": {
                                "CallID": "call_1",
                                "Content": [{"Kind": "text", "Text": "ok"}],
                            },
                        }
                    ],
                }
            ]
        }
    )
    records = [
        fake_record(
            "r-go-1",
            "run tests",
            "domain_code",
            "local/model-b",
            conversation_id="conv-1",
            RequestBody=go_tool_body,
            route_diagnostics={
                "session_action": "switch",
                "selection_reasoning": "session_aware: decision_drift",
            },
            agent={"harness": "claude_code", "id": "subagent-1"},
        ),
        fake_record(
            "r-go-2",
            "follow up",
            "domain_code",
            "local/model-b",
            agent={"harness": "claude_code"},
            session_policy={
                "phase": "user_turn",
                "identity": {"agent": {"status": "present", "hash": "agent-hash-9f"}},
            },
        ),
        fake_record(
            "r-legacy",
            "legacy precedence",
            "domain_code",
            "local/model-a",
            agent_id="top-agent",
            session_action="stay",
            selection_reasoning="top-level reason",
            route_diagnostics={
                "session_action": "switch",
                "selection_reasoning": "nested reason",
            },
            agent={"harness": "claude_code", "id": "nested-agent"},
        ),
    ]

    rows = records_to_rows(records)
    assert rows[0]["phase"] == "tool_loop"
    assert rows[0]["agent_id"] == "subagent-1"
    assert rows[0]["session"]["session_action"] == "switch"
    assert rows[0]["session"]["selection_reasoning"] == "session_aware: decision_drift"
    assert rows[1]["phase"] == "user_turn"
    assert rows[1]["agent_id"] == "agent-hash-9f"
    assert rows[2]["agent_id"] == "top-agent"
    assert rows[2]["session"]["session_action"] == "stay"
    assert rows[2]["session"]["selection_reasoning"] == "top-level reason"

    labeled, state = record_to_case(
        records[0], {"run tests": CaseJoin("c-go", "run tests", "domain_code")}
    )
    assert state == "matched"
    assert labeled["phase"] == "tool_loop"
    assert labeled["agent_id"] == "subagent-1"
    assert labeled["session"]["session_action"] == "switch"
    assert labeled["session"]["selection_reasoning"] == "session_aware: decision_drift"


def test_records_to_rows_privacy_trimmed_preserves_ag4_fields_and_http_status():
    from recipe_lab.evidence.session_attribution import (
        SESSION_CLASS_SELECTION_FAILED,
        analyze_sessions,
    )

    trimmed = fake_record(
        "r-priv-503",
        "apply fix",
        "domain_code",
        "",
        conversation_id="conv-priv",
        session_id="conv-priv",
        turn_index=0,
        timestamp="2026-12-01T00:00:05Z",
        request_body="",
        lifecycle_state="failed",
        terminal_reason="selection_rejected",
        response_status=503,
        route_diagnostics={
            "session_phase": "tool_loop",
            "session_action": "switch",
            "selection_reasoning": "session_aware: candidate_rejected",
        },
        agent={"harness": "claude_code", "id": "subagent-1"},
    )
    rows = records_to_rows([trimmed])
    row = rows[0]
    assert row["phase"] == "tool_loop"
    assert row["agent_id"] == "subagent-1"
    assert row["response_status"] == 503
    assert row["lifecycle_state"] == "failed"
    assert row["terminal_reason"] == "selection_rejected"
    assert row["session"]["session_action"] == "switch"
    assert row["session"]["selection_reasoning"] == "session_aware: candidate_rejected"

    analysis = analyze_sessions(rows)
    assert analysis["event_counts"][SESSION_CLASS_SELECTION_FAILED] == 1
    assert analysis["events"][0]["detail"]["response_status"] == 503
    assert analysis["events"][0]["detail"]["terminal_reason"] == "selection_rejected"


def test_records_to_rows_preserves_provider_state_for_complete_and_trimmed_records():
    from recipe_lab.report.diagnose import phase_distributions

    go_user_body = json.dumps(
        {
            "Messages": [
                {
                    "Role": "user",
                    "Content": [{"Kind": "text", "Text": "continue stateful thread"}],
                }
            ]
        }
    )
    openai_user_body = json.dumps(
        {"messages": [{"role": "user", "content": "follow up with response id"}]}
    )
    records = [
        fake_record(
            "r-ps-complete-diag",
            "continue stateful thread",
            "domain_code",
            "local/model-a",
            RequestBody=go_user_body,
            route_diagnostics={"session_phase": "provider_state"},
        ),
        fake_record(
            "r-ps-complete-policy",
            "follow up with response id",
            "domain_code",
            "local/model-a",
            request_body=openai_user_body,
            session_policy={"phase": "provider_state"},
        ),
        fake_record(
            "r-ps-trimmed-diag",
            "trimmed stateful thread",
            "domain_code",
            "local/model-a",
            request_body="",
            route_diagnostics={"session_phase": "provider_state"},
        ),
        fake_record(
            "r-ps-trimmed-policy",
            "trimmed stateful policy",
            "domain_code",
            "local/model-a",
            request_body="",
            session_policy={"phase": "provider_state"},
        ),
    ]
    rows = records_to_rows(records)
    assert [row.get("phase") for row in rows] == ["provider_state"] * 4
    dist = phase_distributions(rows)
    assert [(p["phase"], p["requests"]) for p in dist["phases"]] == [
        ("provider_state", 4)
    ]
