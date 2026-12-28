"""Execution usage must be attributable, complete and independent of grading."""

import json

import pytest
from recipe_lab.eval.improver_eval import check_distinct_request_usage
from recipe_lab.evidence.execution_usage import receipt, summarize
from recipe_lab.search import objectives
from tests.test_baseline_objectives import episode


def lines(*rows):
    return b"\n".join(json.dumps(r).encode() for r in rows)


def dsh(model="small", usage=None):
    return lines(
        {"event": "dispatch", "call": 1, "request_id": "request"},
        {"event": "response", "call": 1, "selected_model": model, "usage": usage or {}},
    )


def native(model="small"):
    return lines(
        {
            "request_id": "request",
            "input_tokens": 100,
            "output_tokens": 8,
            "cached_tokens": 20,
            "response_headers": {"x-vsr-selected-model": model, "x-vsr-replay-id": "r"},
        }
    )


def attempt(usage, solved=False):
    return {"usage": usage, "strict": solved, "seconds": 2.5}


def test_pinned_native_and_replay_are_one_request_each_including_retries():
    replay = lines(
        {
            "id": "r",
            "selected_model": "small",
            "actual_cost": 1.5,
            "currency": "EUR",
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "cost_accounting": {
                "cost_source": "billed",
                "router_calls": [
                    {
                        "kind": "decision_model",
                        "model": "judge",
                        "calls": 1,
                        "cost": 0.2,
                        "prompt_tokens": 4,
                        "currency": "EUR",
                    }
                ],
            },
        }
    )
    account = receipt(
        dsh=dsh(), native=native(), replay=replay, roles={"small": "fast"}
    )
    assert set(account["source_sha256"]) == {"dsh", "native", "replay"}
    call = account["calls"][0]
    assert call["role"] == "fast" and call["charge"]["source"] == "billed"
    assert call["cache_write_tokens"] is None
    summary = summarize([attempt(account), attempt(account, True)])
    assert (
        summary["requests"],
        summary["amount_per_resolved"],
        summary["seconds_all_attempts"],
    ) == (2, 3, 5)
    assert summary["by_model"]["small"]["input_tokens"]["total"] == 200
    assert summary["router_overhead"]["by_model"][0]["calls"] == 2
    assert summarize([attempt(account)])["amount_per_resolved"] is None


@pytest.mark.parametrize(
    "usage,expected",
    [
        (
            {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 30},
            },
            210,
        ),
        (
            {
                "input_tokens": 70,
                "output_tokens": 10,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 10,
            },
            220,
        ),
    ],
)
def test_estimate_declares_price_version_and_prices_disjoint_cache_buckets(
    usage, expected
):
    rates = {"prompt_per_1m": 2, "completion_per_1m": 4, "cached_input_per_1m": 1}
    call = receipt(dsh=dsh(usage=usage), config="policy", pricing={"small": rates})[
        "calls"
    ][0]
    assert call["charge"] == {
        "amount": expected / 1_000_000,
        "currency": "USD",
        "source": "priced",
        "pricing_source": "configured",
        "price_version": "policy",
    }


def test_mismatched_receipts_unknown_cache_and_partial_coverage():
    log = receipt(dsh=dsh(), native=native("wrong"))
    assert log["status"] == "native_dispatch_mismatch"
    assert log["calls"][0]["input_tokens"] is None
    measured = receipt(dsh=dsh(), native=native())
    legacy = receipt()
    s = summarize([attempt(log), attempt(measured), attempt(legacy)])
    assert (
        s["attempts_with_requests"] == 2
        and s["requests"] is None
        and s["observed_requests"] == 2
    )
    assert s["by_model"]["small"]["input_tokens"] == {
        "known": 1,
        "observed_sum": 100,
        "total": None,
    }
    assert s["amount"] is None
    incomplete = receipt(dsh=lines({"event": "dispatch", "call": 1}))
    assert len(incomplete["calls"]) == 1 and incomplete["calls"][0]["model"] is None


def test_partial_charge_and_ambiguous_replay_do_not_price_a_request():
    row = {
        "id": "r",
        "selected_model": "small",
        "actual_cost": 9,
        "currency": "USD",
        "cost_accounting": {"cost_source": "billed", "partial_usage": True},
    }
    assert receipt(native=native(), replay=lines(row))["calls"][0]["charge"] is None
    row["cost_accounting"].pop("partial_usage")
    assert (
        receipt(native=native(), replay=lines(row, row))["calls"][0]["charge"] is None
    )


def test_optional_receipts_keep_evidence_after_stream_or_runner_failure():
    raw = lines(
        {"event": "dispatch", "call": 1, "request_id": "request"},
        {
            "event": "response",
            "call": 1,
            "selected_model": "small",
            "done": False,
            "usage": {"output_tokens": 7},
        },
    )
    other = lines(
        {"request_id": "request", "response_headers": {"x-vsr-selected-model": "small"}}
    )
    call = receipt(dsh=raw, native=other)["calls"][0]
    assert call["partial_usage"] and call["output_tokens"] == 7
    partial = receipt(dsh=raw + b'\n{"event":')
    s = summarize([attempt(partial)])
    assert s["requests"] is None and s["observed_requests"] == 1
    assert s["by_model"]["small"]["output_tokens"]["total"] is None
    assert receipt(dsh=raw, native=b"broken")["calls"][0]["output_tokens"] == 7


def test_same_model_and_count_cannot_join_another_request():
    wrong = lines(
        {"request_id": "other", "response_headers": {"x-vsr-selected-model": "small"}}
    )
    assert receipt(dsh=dsh(), native=wrong)["status"] == "native_dispatch_mismatch"


def test_explicitly_unpriced_call_does_not_acquire_an_estimate():
    replay = lines(
        {
            "id": "r",
            "selected_model": "small",
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "cost_accounting": {"unpriced_reason": "currency_mismatch"},
        }
    )
    call = receipt(native=native(), replay=replay, pricing={"small": {}}, config="cfg")[
        "calls"
    ][0]
    assert call["unpriced_reason"] == "currency_mismatch" and call["charge"] is None
    raw = dsh(
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "prompt_tokens_details": {"cached_tokens": 20, "cache_creation_tokens": 4},
        }
    )
    free = receipt(dsh=raw, pricing={"small": {}}, config="cfg")["calls"][0]
    assert free["charge"]["amount"] == 0 and free["cache_write_tokens"] == 4


def test_reused_native_requests_cannot_charge_two_holdout_assignments():
    shared = attempt(receipt(native=native()))
    with pytest.raises(ValueError, match="reused"):
        check_distinct_request_usage({"baseline": [shared], "method": [shared]})


def _strong_usage_status(parent, candidate):
    goal = objectives.objective(
        "preserve_quality_reduce_strong_usage", objectives.BUILTINS
    )
    return objectives.assess(
        goal, [episode(usage=parent)], [episode(usage=candidate)], "large"
    )["status"]


def test_dispatch_only_checks_supplied_replay_against_the_selected_model():
    parent = receipt(native=native("large"))
    replay = lines({"id": "r", "selected_model": "large"})

    def dispatch(model, pinned=replay):
        start, response = map(json.loads, dsh(model).splitlines())
        return receipt(dsh=lines(start, {**response, "replay_id": "r"}), replay=pinned)

    matching = dispatch("large")
    assert matching["requests_complete"]
    assert _strong_usage_status(parent, matching) == "not_met"
    for conflict in (
        dispatch("small"),
        dispatch("small", b"broken"),
        dispatch("small", b""),
    ):
        assert not conflict["requests_complete"]
        assert _strong_usage_status(parent, conflict) == "insufficient_evidence"


def test_native_only_replay_ids_must_be_unique_on_the_parent():
    first = json.loads(native("large"))
    second = {**first, "request_id": "other"}
    candidate = receipt(native=native("large"))
    duplicate = receipt(native=lines(first, second))
    assert not duplicate["requests_complete"]
    assert _strong_usage_status(duplicate, candidate) == "insufficient_evidence"

    second["response_headers"] = {**first["response_headers"], "x-vsr-replay-id": "r2"}
    distinct = receipt(native=lines(first, second))
    assert distinct["requests_complete"]
    assert _strong_usage_status(distinct, candidate) == "met"


def test_ambiguous_usage_cannot_pass_a_strong_request_objective():
    def assess(log):
        return _strong_usage_status(receipt(native=native("large")), log)

    assert assess(receipt(dsh=dsh("large"), native=native("large"))) == "not_met"
    assert (
        assess(receipt(dsh=dsh("small"), native=native("large")))
        == "insufficient_evidence"
    )
    duplicate = (
        lines({"event": "dispatch", "call": 1, "request_id": "other"}) + b"\n" + dsh()
    )
    assert assess(receipt(dsh=duplicate)) == "insufficient_evidence"

    row = {"id": "r", "selected_model": "small"}
    log = native()
    duplicate_native = lines(json.loads(log), {**json.loads(log), "request_id": "next"})
    assert assess(receipt(native=log, replay=lines(row))) == "met"
    for native_log, replay_log in (
        (log, lines({**row, "selected_model": "large"})),
        (log, lines(row, row)),
        (duplicate_native, lines(row)),
    ):
        conflict = receipt(native=native_log, replay=replay_log)
        assert not conflict["requests_complete"]
        assert assess(conflict) == "insufficient_evidence"
