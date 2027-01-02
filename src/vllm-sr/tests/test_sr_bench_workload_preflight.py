"""Preflight uses the model identity and limits used by paid calls."""

import pytest
from cli.sr_bench.workload_plans import freeze, preflight
from cli.sr_bench.transport import cost_for

PRICE = {"input": 1, "cached_input": 1, "cache_write": 1, "output": 1}
DATASET = {
    "id": "data-example",
    "sha256": "a" * 64,
    "cases": [
        {
            "event_id": "case-1",
            "request": {"messages": [{"role": "user", "content": "Hello"}]},
        }
    ],
}


def registry(baseline_prices, judge_params=None):
    return [
        {
            "id": "baseline",
            "kind": "single",
            "base_url": "http://127.0.0.1:8001/v1",
            "model": "production-alias",
            "expected_response_model": "model-v2",
            "prices": baseline_prices,
        },
        {
            "id": "router",
            "kind": "mom",
            "base_url": "http://127.0.0.1:8002/v1",
            "model": "router",
            "config_hash": "frozen",
            "prices": {"model-v2": PRICE},
        },
        {
            "id": "judge",
            "kind": "single",
            "base_url": "http://127.0.0.1:8003/v1",
            "model": "judge",
            "prices": {"judge": PRICE},
            "request_params": judge_params or {},
        },
    ]


def body(**extra):
    return {
        "name": "Review",
        "dataset_id": DATASET["id"],
        "baseline": "baseline",
        "router": "router",
        **extra,
    }


def test_priced_plan_uses_expected_response_identity():
    options = body(limits={"max_cost_usd": 1})
    plan = freeze(options, DATASET, registry({"model-v2": PRICE}))
    assert plan["targets"]["baseline"]["expected_response_model"] == "model-v2"
    assert (
        cost_for(
            {
                "input_tokens": 100,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 10,
            },
            "model-v2",
            plan["targets"]["baseline"]["prices"],
        )
        is not None
    )
    with pytest.raises(ValueError, match="model prices for every target"):
        freeze(options, DATASET, registry({"production-alias": PRICE}))


def test_judge_overrides_are_checked_before_ready_or_paid_calls():
    plan = freeze(
        body(
            scorer="pairwise_judge",
            judge="judge",
            limits={"max_output_tokens": 256, "max_cost_usd": 1},
        ),
        DATASET,
        registry({"model-v2": PRICE}, {"max_tokens": 1024}),
    )
    with pytest.raises(ValueError, match="max_tokens exceeds the output token cap"):
        preflight(plan)
