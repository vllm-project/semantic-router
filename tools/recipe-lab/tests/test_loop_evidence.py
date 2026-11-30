"""The shared evidence primitives: bounded numbers, token budget and receipts."""

from __future__ import annotations

import json

import pytest

from recipe_lab.core.loop_evidence import call_evidence, fit_status, is_number, traffic


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, True),
        (3, True),
        (0.25, True),
        (True, False),  # bool is not a numeric reading
        ("0.5", False),
        (None, False),
        (float("nan"), False),
        (float("inf"), False),
    ],
)
def test_is_number_bounds_and_types(value, expected):
    assert is_number(value) is expected


def test_fit_status_output_limit_wins_over_context():
    assert (
        fit_status(12000, 100, 32768, 4096) == "requested_output_exceeds_output_limit"
    )


def test_fit_status_requested_output_exceeds_context():
    assert fit_status(3000, 100, 2048, 4096) == "requested_output_exceeds_context"


def test_fit_status_unknown_inputs_stay_unknown():
    for args in (
        (None, 100, 8192, 4096),
        (256, None, 8192, 4096),
        (256, 100, None, 4096),
        (256, 100, 8192, None),
    ):
        assert fit_status(*args) == "unknown"


def test_fit_status_source_estimate_crossing_and_fitting():
    assert fit_status(256, 8000, 8192, 4096) == "source_token_estimate_exceeds_context"
    assert fit_status(256, 500, 8192, 4096) == "source_token_estimate_within_limits"


def test_call_evidence_reads_explicit_generation_reservation():
    request = {
        "params": {"max_tokens": 4096, "reasoning_effort": "high", "stream": True},
        "wire_fields": [
            "messages",
            "model",
            "max_tokens",
            "reasoning_effort",
            "stream",
        ],
    }
    evidence = call_evidence(request, {"http": 200, "done": True, "finish": "stop"})
    assert evidence["explicit_override"] is True
    assert evidence["effective_max_tokens"] == 4096
    assert evidence["reasoning_effort"] == "high"


def test_call_evidence_conflicting_limits_stay_unresolved():
    request = {"params": {"max_tokens": 4096, "max_completion_tokens": 2048}}
    evidence = call_evidence(request, {"http": 200, "done": True})
    assert evidence["explicit_override"] is True
    assert evidence["effective_max_tokens"] is None


def test_call_evidence_missing_body_is_unreadable_not_guessed():
    request = {"model": "public", "last_role": "tool"}
    assert call_evidence(request, {"http": 200, "done": True}) == {
        "explicit_override": None,
        "effective_max_tokens": None,
        "reasoning_effort": None,
        "completed": True,
        "truncated": False,
        "content_filtered": False,
        "ttfb_ms": None,
    }
    request["params"] = {"stream": True}
    assert call_evidence(request, {})["explicit_override"] is False


def test_call_evidence_stream_outcome_and_first_byte():
    truncated = call_evidence({}, {"http": 200, "done": True, "finish": "length"})
    assert (truncated["completed"], truncated["truncated"]) == (True, True)
    filtered = call_evidence(
        {}, {"http": 200, "done": True, "finish": "content_filter"}
    )
    assert filtered["content_filtered"] is True
    cut = call_evidence({}, {"http": 200, "done": False, "finish": "length"})
    assert (cut["completed"], cut["truncated"]) == (False, False)
    for bad in (-1, "12", float("nan")):
        assert call_evidence({}, {"ttfb_ms": bad})["ttfb_ms"] is None
    assert call_evidence({}, {"ttfb_ms": 250})["ttfb_ms"] == 250


def test_traffic_reports_optional_evidence_and_keeps_legacy_counts():
    rows = [
        {
            "event": "dispatch",
            "call": 1,
            "model": "public",
            "last_role": "tool",
            "params": {"max_tokens": 1024, "reasoning_effort": "low"},
        },
        {
            "event": "response",
            "call": 1,
            "http": 200,
            "done": True,
            "finish": "length",
            "ttfb_ms": 300,
            "selected_model": "A",
            "returned_model": "A",
            "elapsed_s": 1.5,
        },
        {
            "event": "dispatch",
            "call": 2,
            "model": "public",
            "last_role": "user",
        },
        {
            "event": "response",
            "call": 2,
            "http": 200,
            "done": True,
            "selected_model": "B",
            "returned_model": "B-upstream",
            "elapsed_s": 2.5,
        },
    ]
    analysis = traffic(
        "\n".join(json.dumps(row) for row in rows),
        {"model_requests": 2},
        "public",
        {"A": "A", "B": "B-upstream"},
        "B",
    )
    assert analysis["selected_models"] == {"A": 1, "B": 1}
    assert analysis["returned_models"] == {"A": 1, "B-upstream": 1}
    assert analysis["tool_results"] == 1
    assert analysis["strong_tool_results"] == 0
    assert analysis["near_300s_incomplete"] == 0
    assert analysis["incomplete_responses"] == 0
    assert analysis["generation"] == {
        "calls": 2,
        "explicit_override_calls": 1,
        "unreadable_calls": 1,
        "effective_max_tokens": {"values": {"1024": 1}, "not_explicit_calls": 1},
        "reasoning_effort": {"values": {"low": 1}, "not_explicit_calls": 1},
    }
    assert analysis["reliability"] == {
        "completed_calls": 2,
        "truncated_calls": 1,
        "content_filtered_calls": 0,
        "ttfb_ms": {"count": 1, "min": 300, "median": 300, "max": 300},
        "ttfb_unavailable_calls": 1,
    }


def test_traffic_legacy_receipts_stay_readable():
    rows = [
        {"event": "dispatch", "call": 1, "model": "public", "last_role": "user"},
        {
            "event": "response",
            "call": 1,
            "http": 200,
            "done": True,
            "selected_model": "A",
            "returned_model": "A",
            "elapsed_s": 1,
        },
    ]
    analysis = traffic(
        "\n".join(json.dumps(row) for row in rows),
        {"model_requests": 1},
        "public",
        {"A": "A"},
        "A",
    )
    assert analysis["generation"]["unreadable_calls"] == 1
    assert analysis["generation"]["explicit_override_calls"] == 0
    assert analysis["generation"]["effective_max_tokens"] == {
        "values": {},
        "not_explicit_calls": 1,
    }
    assert analysis["reliability"] == {
        "completed_calls": 1,
        "truncated_calls": 0,
        "content_filtered_calls": 0,
        "ttfb_ms": None,
        "ttfb_unavailable_calls": 1,
    }
