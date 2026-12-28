"""Private payloads enter probes only. Shadow answers cannot enter policy evidence."""

import json

import pytest
from recipe_lab.evidence import stream_progress


def test_aborted_stream_is_not_a_zero_cost_or_a_completed_generation():
    row = {
        "id": "r",
        "request_id": "a",
        "selected_model": "large",
        "decision": "lane",
        "streaming": True,
        "lifecycle_state": "aborted",
        "terminal_reason": "client_canceled",
        "request_body": "secret",
        "cost_accounting": {
            "generation": {"output_limit": 50, "truncated": True, "no_answer": True}
        },
        "route_diagnostics": {
            "stage_timings": {
                "upstream": {
                    "start_ms": 20,
                    "duration_ms": 130,
                    "first_event_ms": 25,
                    "first_reasoning_ms": 30,
                    "hold_keepalives": 2,
                }
            }
        },
    }
    other = {
        **row,
        "id": "s",
        "completion_tokens": 30,
        "lifecycle_state": "completed",
        "terminal_reason": "done",
        "route_diagnostics": {
            "stage_timings": {
                "upstream": {
                    "start_ms": 20,
                    "duration_ms": 250,
                    "first_event_ms": 21,
                    "first_reasoning_ms": 22,
                    "first_answer_ms": 180,
                    "first_live_release_ms": 181,
                }
            }
        },
    }
    result = stream_progress.report(
        [
            row,
            other,
            {**row, "id": "t", "route_diagnostics": {}},
            {**other, "from_cache": True},
            {**other, "selected_model": "other"},
        ],
        "large",
        100,
        90,
    )
    assert result["usage"] == {"unknown": 2, "complete": 1}
    assert result["unreconciled_tokens"] == 60
    assert result["waits"] == {"unknown": 1, "late_answer": 1, "no_answer_by_limit": 1}
    assert result["requests"][0]["upstream"]["first_reasoning_ms"] == 10
    assert result["requests"][0]["generation"] == {"output_limit": 50}
    assert "secret" not in json.dumps(result)
    assert (
        stream_progress.report([row], "large", 200)["reported_completion_tokens"]
        is None
    )
    with pytest.raises(ValueError, match="duplicate"):
        stream_progress.report([row, row], "large", 100)
