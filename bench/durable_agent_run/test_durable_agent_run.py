"""End-to-end offline tests correlating Temporal + Deep Agents across Replay, OTel, and sr-bench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bench.durable_agent_run.durable_agent import build_correlated_example_bundle

_HTTP_OK = 200
_EXPECTED_TWO_RECORDS = 2


@pytest.fixture(scope="module")
def correlated_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    work_dir = tmp_path_factory.mktemp("durable-agent-run")
    return build_correlated_example_bundle(work_dir)


def _calls_for_session(replay_run: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not replay_run:
        return []
    return list(replay_run.get("calls") or [])


def test_direct_call_joins_replay_otel_and_sr_bench(
    correlated_bundle: dict[str, Any],
) -> None:
    replay_calls = _calls_for_session(correlated_bundle["replay_runs"]["direct_call"])
    assert len(replay_calls) == 1
    call = replay_calls[0]
    assert call["model"] == "primary"
    assert call["response_status"] == _HTTP_OK
    assert call["trace_id"]
    assert call["span_id"]

    spans = correlated_bundle["otel_traces"]["direct_call"]
    router_request_spans = [
        s
        for s in spans
        if s["service_name"] == "semantic-router-durable-test"
        and s["name"] == "semantic_router.request"
    ]
    assert any(s["span_id"] == call["span_id"] for s in router_request_spans)
    router_upstream_spans = [
        s
        for s in spans
        if s["service_name"] == "semantic-router-durable-test"
        and s["name"] == "semantic_router.upstream.request"
    ]
    assert any(s["parent_span_id"] == call["span_id"] for s in router_upstream_spans)
    assert any(
        s["service_name"] == "temporal-deepagents-worker"
        and s["name"].startswith("RunActivity:deepagents.invoke_model")
        for s in spans
    )

    cand_corr = correlated_bundle["sr_bench"]["comparison"]["comparisons"][0][
        "candidate_correlation"
    ]
    direct_receipts = [c for c in cand_corr["calls"] if c["case_id"] == "case-direct"]
    assert len(direct_receipts) == 1
    assert direct_receipts[0]["replay_id"] == call["record_id"]
    assert direct_receipts[0]["trace_id"] == call["trace_id"]
    assert direct_receipts[0]["durable_attempt"] == 1


def test_gateway_fallback_joins_discarded_and_winning_attempt_spans(
    correlated_bundle: dict[str, Any],
) -> None:
    replay_calls = _calls_for_session(
        correlated_bundle["replay_runs"]["gateway_fallback"]
    )
    assert len(replay_calls) == 1
    call = replay_calls[0]
    assert call["model"] == "secondary"
    assert call["response_status"] == _HTTP_OK
    attempts = call.get("attempts") or []
    assert len(attempts) == _EXPECTED_TWO_RECORDS
    assert [a["model"] for a in attempts] == ["primary", "secondary"]
    assert [a["status_code"] for a in attempts] == [503, 200]
    assert attempts[0].get("discarded") is True
    assert not attempts[1].get("discarded")
    assert attempts[0]["span_id"] != attempts[1]["span_id"]

    spans = correlated_bundle["otel_traces"]["gateway_fallback"]
    router_request_spans = [
        s
        for s in spans
        if s["service_name"] == "semantic-router-durable-test"
        and s["name"] == "semantic_router.request"
    ]
    assert any(s["span_id"] == call["span_id"] for s in router_request_spans)
    router_upstream_by_id = {
        s["span_id"]: s
        for s in spans
        if s["service_name"] == "semantic-router-durable-test"
        and s["name"] == "semantic_router.upstream.request"
    }
    assert attempts[0]["span_id"] in router_upstream_by_id
    assert attempts[1]["span_id"] in router_upstream_by_id
    assert (
        router_upstream_by_id[attempts[0]["span_id"]]["parent_span_id"]
        == call["span_id"]
    )
    assert (
        router_upstream_by_id[attempts[1]["span_id"]]["parent_span_id"]
        == call["span_id"]
    )
    assert (
        router_upstream_by_id[attempts[0]["span_id"]]["status_code"]
        == "STATUS_CODE_ERROR"
    )
    assert (
        router_upstream_by_id[attempts[1]["span_id"]]["status_code"]
        != "STATUS_CODE_ERROR"
    )

    cand_corr = correlated_bundle["sr_bench"]["comparison"]["comparisons"][0][
        "candidate_correlation"
    ]
    fb_receipts = [
        c for c in cand_corr["calls"] if c["case_id"] == "case-gateway-fallback"
    ]
    assert len(fb_receipts) == 1
    assert fb_receipts[0]["durable_attempt"] == 1
    assert fb_receipts[0]["replay_id"] == call["record_id"]
    assert [a["span_id"] for a in fb_receipts[0]["attempts"]] == [
        attempts[0]["span_id"],
        attempts[1]["span_id"],
    ]


def test_durable_activity_retry_is_distinguished_from_gateway_fallback_and_zero_call_replay(
    correlated_bundle: dict[str, Any],
) -> None:
    assert correlated_bundle["replayed_history_model_calls"] == 0

    replay_calls = _calls_for_session(correlated_bundle["replay_runs"]["durable_retry"])
    assert len(replay_calls) == _EXPECTED_TWO_RECORDS
    assert [c["response_status"] for c in replay_calls] == [503, 200]
    assert replay_calls[0]["record_id"] != replay_calls[1]["record_id"]
    assert replay_calls[0]["trace_id"] == replay_calls[1]["trace_id"]

    spans = correlated_bundle["otel_traces"]["durable_retry"]
    activity_spans = [
        s
        for s in spans
        if s["service_name"] == "temporal-deepagents-worker"
        and s["name"] == "RunActivity:deepagents.invoke_model"
    ]
    assert len(activity_spans) == _EXPECTED_TWO_RECORDS

    cand_corr = correlated_bundle["sr_bench"]["comparison"]["comparisons"][0][
        "candidate_correlation"
    ]
    retry_receipts = [
        c for c in cand_corr["calls"] if c["case_id"] == "case-durable-retry"
    ]
    assert [c["durable_attempt"] for c in retry_receipts] == [1, 2]
    assert [c["status"] for c in retry_receipts] == ["failed", "completed"]
    assert [c["replay_id"] for c in retry_receipts] == [
        replay_calls[0]["record_id"],
        replay_calls[1]["record_id"],
    ]
    assert "usage" in retry_receipts[0]["unobserved_fields"]
    assert (
        "case-replayed-history"
        in cand_corr["unobserved"]["cases_without_subject_calls"]
    )


def test_tool_call_and_cancellation_and_content_free_invariants(
    correlated_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    assert correlated_bundle["tool_activity_invocations"] >= 1
    tool_spans = [
        s
        for s in correlated_bundle["otel_traces"]["tool_call"]
        if s["name"] == "execute_tool lookup_runbook_ticket"
    ]
    assert len(tool_spans) == 1

    cand_corr = correlated_bundle["sr_bench"]["comparison"]["comparisons"][0][
        "candidate_correlation"
    ]
    cancelled_receipts = [
        c for c in cand_corr["calls"] if c["case_id"] == "case-cancelled"
    ]
    assert len(cancelled_receipts) >= 1
    assert cancelled_receipts[0]["status"] == "cancelled"
    assert "replay_id" in cancelled_receipts[0]["unobserved_fields"]
    assert "usage" in cancelled_receipts[0]["unobserved_fields"]

    # Content-free check: prompts, completions, tool arguments, and API keys never appear anywhere in exported JSON.
    exported = json.dumps(correlated_bundle, sort_keys=True)
    (tmp_path / "exported_bundle.json").write_text(exported)
    for forbidden in (
        "SECRET_PROMPT_ALPHA",
        "direct-ok",
        "fallback-secondary-ok",
        "DO_NOT_RECORD_TOOL_SECRET_999",
        "INC-4242",
        "runbook-healthy",
        "sk-local-test-do-not-record",
    ):
        assert (
            forbidden not in exported
        ), f"Sensitive value leaked into export: {forbidden}"
