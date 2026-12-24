"""No-inference checks for comparison eligibility and observed provenance."""

import copy
import time
from pathlib import Path

import pytest
from cli.sr_bench.candidate_plans import candidate_manifest
from cli.sr_bench.contracts import SESSION_AWARE, STATELESS, plan
from cli.sr_bench.engine import Engine
from cli.sr_bench.offline import replay
from cli.sr_bench.provenance import capture_runner
from cli.sr_bench.report import (
    ComparisonValidator,
    compare,
    make_report,
    metric,
    paired_conservative_interval,
)
from cli.sr_bench.run_options import run_options
from cli.sr_bench.store import Store
from cli.sr_bench.transport import CallFailure


def _manifest():
    return {
        "version": "sr-bench-1.0",
        "targets": [
            {
                "id": "flash",
                "kind": "single",
                "model": "flash",
                "base_url": "http://127.0.0.1:1/v1",
                "prices": {
                    "flash": {
                        "input": 1,
                        "cached_input": 1,
                        "cache_write": 1,
                        "output": 1,
                    }
                },
            }
        ],
        "cases": [
            {
                "id": "one",
                "benchmark": "mmlu-pro",
                "messages": [{"role": "user", "content": "A"}],
                "answer": "A",
            }
        ],
        "benchmark_options": {"simpleqa-verified": {"judge": "flash"}},
    }


def _record(store, manifest, provenance=None):
    frozen = plan(manifest)
    run, _ = store.create(frozen, provenance=provenance)
    for target in frozen["targets"]:
        store.result(
            run["id"],
            "one",
            target["id"],
            "completed",
            {
                "benchmark": "mmlu-pro",
                "correct": True,
                "score": 1,
                "answer": "A",
                "latency_s": 1,
            },
        )
        call = store.start_call(
            run["id"],
            "one",
            target["id"],
            "subject",
            {"request": {"messages": frozen["cases"][0]["messages"]}},
        )
        store.finish_call(
            call, "completed", {"final": "A", "cost_usd": 0.001, "latency_s": 1}
        )
    store.status(run["id"], "completed")
    return run["id"]


def test_comparison_resolves_equivalent_auxiliary_placement(tmp_path):
    store = Store(tmp_path)
    baseline = _manifest()
    candidate = copy.deepcopy(baseline)
    candidate["auxiliary_targets"] = {"flash": candidate["targets"][0]}
    candidate["targets"] = [
        {
            **candidate["targets"][0],
            "id": "balance",
            "kind": "mom",
            "model": "balance",
            "config_hash": "frozen",
            "max_inference_calls": 1,
        }
    ]
    result = compare(store, _record(store, baseline), _record(store, candidate))
    assert result["comparisons"][0]["paired_cases"] == 1
    assert result["comparisons"][0]["subject_cost_saving_percent"] == 0


def _weighted_matrix(store, order, costs, correct, candidate=False):
    manifest = _manifest()
    prototype = manifest["targets"][0]
    manifest["benchmark_options"] = {}
    manifest["targets"] = [
        {
            **prototype,
            "id": target,
            "model": target,
            "prices": {target: prototype["prices"]["flash"]},
            **(
                {"kind": "mom", "config_hash": "frozen", "max_inference_calls": 1}
                if candidate
                else {}
            ),
        }
        for target in order
    ]
    manifest["cases"] = [
        {**manifest["cases"][0], "id": str(i), "benchmark": benchmark}
        for i, benchmark in enumerate(
            ["mmlu-pro", "mmlu-pro", "gpqa-diamond", "gpqa-diamond", "gpqa-diamond"]
        )
    ]
    # One MMLU success and one GPQA success have exactly equal weighted value,
    # despite different binary float arithmetic paths for 0.1*(1/2) and 0.15*(1/3).
    run, _ = store.create(plan(manifest))
    for target in order:
        for case in manifest["cases"]:
            passed = case["id"] in correct[target]
            store.result(
                run["id"],
                case["id"],
                target,
                "completed",
                {
                    "correct": passed,
                    "score": int(passed),
                    "benchmark": case["benchmark"],
                },
            )
            call = store.start_call(run["id"], case["id"], target, "subject", {})
            store.finish_call(
                call,
                "completed",
                {
                    "cost_usd": (
                        None
                        if costs[target] is None
                        else costs[target] / len(manifest["cases"])
                    )
                },
            )
    store.status(run["id"], "completed")
    return run["id"]


def _auxiliary_call(store, run_id, target, cost, *, role="judge", status="completed"):
    call = store.start_call(run_id, "0", target, role, {})
    store.finish_call(call, status, {"cost_usd": cost})


@pytest.mark.parametrize("auxiliary_cost,total_saving", [(0.5, 25), (1, 0), (2, -50)])
def test_total_spend_includes_auxiliary_costs_even_when_subject_savings_are_positive(
    tmp_path, auxiliary_cost, total_saving
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["single"], {"single": 2}, {"single": {"0"}})
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    _auxiliary_call(store, candidate, "balance", auxiliary_cost / 2)
    _auxiliary_call(store, candidate, "balance", auxiliary_cost / 2, role="simulator")
    original = list(store.db.iterdump())
    row = compare(store, baseline, candidate)["comparisons"][0]
    assert row["subject_cost_saving_percent"] == 50
    assert row["total_cost_saving_percent"] == pytest.approx(total_saving)
    assert row["baseline_subject_cost_usd"] == row["baseline_total_cost_usd"] == 2
    assert row["candidate_subject_cost_usd"] == 1
    assert row["baseline_evaluation_cost_usd"] == 0
    assert row["candidate_evaluation_cost_usd"] == auxiliary_cost
    assert row["candidate_total_cost_usd"] == 1 + auxiliary_cost
    assert row["total_cost_comparison_reason"] is None
    assert "Subject-only" in row["cache_neutral_cost_basis"]
    assert (
        not {"cost_saving_percent", "baseline_cost_usd", "candidate_cost_usd"}
        & row.keys()
    )
    assert list(store.db.iterdump()) == original


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_unpriced_auxiliary_call_keeps_subject_cost_but_suppresses_total_savings(
    tmp_path, status
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["single"], {"single": 2}, {"single": {"0"}})
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    _auxiliary_call(store, candidate, "balance", 0.25)
    _auxiliary_call(store, candidate, "balance", None, role="simulator", status=status)
    report = make_report(store, candidate)
    target = report["summary"]["targets"][0]
    assert target["cost_complete"] is True
    assert target["cost_usd"] == 1
    assert target["evaluation_cost_usd"] is None
    assert target["total_spend_usd"] is None
    assert report["summary"]["total_spend_usd"] is None
    row = compare(store, baseline, candidate)["comparisons"][0]
    assert row["subject_cost_saving_percent"] == 50
    assert row["candidate_evaluation_cost_usd"] is None
    assert row["candidate_total_cost_usd"] is None
    assert row["total_cost_saving_percent"] is None
    assert "every actual auxiliary call" in row["total_cost_comparison_reason"]


@pytest.mark.parametrize("reverse", [False, True])
def test_quality_ties_rank_complete_total_spend_instead_of_subject_cost(
    tmp_path, reverse
):
    store = Store(tmp_path)
    targets = ["cheap_subject", "cheap_total"]
    baseline = _weighted_matrix(
        store,
        list(reversed(targets)) if reverse else targets,
        {"cheap_subject": 1, "cheap_total": 8},
        {"cheap_subject": {"0"}, "cheap_total": {"3"}},
    )
    _auxiliary_call(store, baseline, "cheap_subject", 9)
    _auxiliary_call(store, baseline, "cheap_total", 1)
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    _auxiliary_call(store, candidate, "balance", 1)
    result = compare(store, baseline, candidate)
    assert result["baseline_selected_target_id"] == "cheap_total"
    assert "total spend (subject plus auxiliary)" in result["baseline_tie_policy"]
    row = result["comparisons"][0]
    assert row["quality_delta"] == 0
    assert row["baseline_subject_cost_usd"] == 8
    assert row["baseline_evaluation_cost_usd"] == 1
    assert row["baseline_total_cost_usd"] == 9
    assert row["subject_cost_saving_percent"] == 87.5
    assert row["total_cost_saving_percent"] == pytest.approx(100 * (1 - 2 / 9))


def test_unknown_total_of_quality_tied_single_suppresses_all_savings(tmp_path):
    store = Store(tmp_path)
    baseline = _weighted_matrix(
        store,
        ["cheap_subject", "known_total"],
        {"cheap_subject": 1, "known_total": 2},
        {"cheap_subject": {"0"}, "known_total": {"0"}},
    )
    _auxiliary_call(store, baseline, "cheap_subject", None)
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 0.5}, {"balance": {"0"}}, candidate=True
    )
    result = compare(store, baseline, candidate)
    assert result["baseline_selected_target_id"] == "known_total"
    assert result["baseline_cost_comparison_eligible"] is False
    assert "incomplete total spend" in result["baseline_cost_comparison_reason"]
    row = result["comparisons"][0]
    assert row["subject_cost_saving_percent"] is None
    assert row["total_cost_saving_percent"] is None
    assert row["cache_neutral_cost_saving_percent"] is None
    assert (
        row["total_cost_comparison_reason"] == result["baseline_cost_comparison_reason"]
    )


def test_failed_calls_with_known_costs_remain_in_total_spend(tmp_path):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["single"], {"single": 2}, {"single": {"0"}})
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    call = next(c for c in store.calls(candidate) if c["case_id"] == "0")
    store.finish_call(call["id"], "failed", {"cost_usd": 0.2})
    _auxiliary_call(store, candidate, "balance", 2, status="failed")
    store.result(candidate, "0", "balance", "failed", {"benchmark": "mmlu-pro"})
    store.status(candidate, "failed")
    original = list(store.db.iterdump())
    row = compare(store, baseline, candidate)["comparisons"][0]
    assert row["quality_delta"] < 0
    assert row["candidate_total_cost_usd"] == 3
    assert row["total_cost_saving_percent"] == -50
    assert list(store.db.iterdump()) == original


@pytest.mark.parametrize("auxiliary_cost,expected", [(0, None), (2, 50)])
def test_zero_subject_baseline_does_not_hide_known_positive_total_spend(
    tmp_path, auxiliary_cost, expected
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["single"], {"single": 0}, {"single": {"0"}})
    _auxiliary_call(store, baseline, "single", auxiliary_cost)
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    row = compare(store, baseline, candidate)["comparisons"][0]
    assert row["subject_cost_saving_percent"] is None
    assert row["total_cost_saving_percent"] == expected
    if auxiliary_cost == 0:
        assert "zero-cost baseline" in row["total_cost_comparison_reason"]


@pytest.mark.parametrize("reverse", [False, True])
def test_best_single_quality_tie_uses_cheapest_independent_of_manifest_order(
    tmp_path, reverse
):
    store = Store(tmp_path)
    order = ["expensive", "cheap"]
    if reverse:
        order.reverse()
    baseline = _weighted_matrix(
        store,
        order,
        {"expensive": 8, "cheap": 2},
        {"expensive": {"3"}, "cheap": {"0"}},
    )
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"3"}}, candidate=True
    )
    result = compare(store, baseline, candidate)
    assert result["baseline_tied_best_target_ids"] == ["cheap", "expensive"]
    assert result["baseline_selected_target_id"] == "cheap"
    assert result["baseline_cost_comparison_eligible"] is True
    assert result["baseline_cost_comparison_reason"] is None
    paired = result["comparisons"][0]
    assert paired["baseline_target_id"] == "cheap"
    assert paired["quality_delta"] == 0
    assert paired["subject_cost_saving_percent"] == 50


@pytest.mark.parametrize(
    "baseline_correct,candidate_correct,candidate_cost,quality_delta,saving",
    [
        ({"0", "1", "2", "3", "4"}, set(), 3, -1, -50),
        (set(), {"0", "1", "2", "3", "4"}, 1, 1, 50),
        ({"0"}, {"0"}, 2, 0, 0),
    ],
)
def test_comparison_retains_negative_positive_and_zero_changes(
    tmp_path,
    baseline_correct,
    candidate_correct,
    candidate_cost,
    quality_delta,
    saving,
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(
        store, ["flash"], {"flash": 2}, {"flash": baseline_correct}
    )
    candidate = _weighted_matrix(
        store,
        ["balance"],
        {"balance": candidate_cost},
        {"balance": candidate_correct},
        candidate=True,
    )
    row = compare(store, baseline, candidate)["comparisons"][0]
    assert row["quality_delta"] == pytest.approx(quality_delta)
    assert row["subject_cost_saving_percent"] == pytest.approx(saving)


@pytest.mark.parametrize(
    "costs,selected,eligible",
    [
        ({"a": 2, "z": 2}, "a", True),
        ({"a": None, "z": 2}, "z", False),
        ({"a": None, "z": None}, "a", False),
    ],
)
def test_tied_baseline_has_stable_id_and_explicit_unknown_cost_policy(
    tmp_path, costs, selected, eligible
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["z", "a"], costs, {"a": {"0"}, "z": {"0"}})
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    result = compare(store, baseline, candidate)
    assert result["baseline_selected_target_id"] == selected
    assert result["baseline_cost_comparison_eligible"] is eligible
    assert result["baseline_tied_best_target_ids"] == ["a", "z"]
    if not eligible:
        assert "incomplete total spend" in result["baseline_cost_comparison_reason"]
        assert result["comparisons"][0]["subject_cost_saving_percent"] is None


def test_stronger_quality_is_not_replaced_by_cheaper_lower_quality(tmp_path):
    store = Store(tmp_path)
    baseline = _weighted_matrix(
        store,
        ["cheap", "best"],
        {"cheap": 1, "best": 8},
        {"cheap": {"0"}, "best": {"0", "1"}},
    )
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 2}, {"balance": {"0", "1"}}, candidate=True
    )
    result = compare(store, baseline, candidate)
    assert result["baseline_selected_target_id"] == "best"
    assert result["baseline_tied_best_target_ids"] == ["best"]


@pytest.mark.parametrize("successes", [set(), {"0", "1", "2", "3", "4"}])
def test_identical_or_all_wrong_pairs_do_not_prove_equivalence(tmp_path, successes):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["single"], {"single": 1}, {"single": successes})
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": successes}, candidate=True
    )
    result = compare(store, baseline, candidate)["comparisons"][0]
    assert result["quality_delta"] == 0
    assert result["quality_delta_bootstrap_ci95"] == [0, 0]
    assert result["quality_delta_ci95"][0] < 0 < result["quality_delta_ci95"][1]
    assert result["quality_delta_ci95_method"] == "weighted-paired-hoeffding"


def test_conservative_paired_bound_accounts_for_strata_and_sample_size():
    small = paired_conservative_interval(0, {"a": [0] * 25}, {"a": 1})
    larger = paired_conservative_interval(0, {"a": [0] * 100}, {"a": 1})
    assert small[1] == pytest.approx(2 * larger[1])
    stratified = paired_conservative_interval(
        0, {"a": [0] * 10, "b": [0] * 90}, {"a": 0.5, "b": 0.5}
    )
    assert stratified[1] > larger[1]
    assert paired_conservative_interval(1, {"a": [1]}, {"a": 1}) == [-1, 1]


def test_pending_model_alias_is_not_an_observed_backend():
    calls = [
        {"role": "subject", "status": "sent", "model": "vllm-sr/mom-v1-blend"},
        {"role": "subject", "status": "completed", "model": "actual-backend"},
        {
            "role": "subject",
            "status": "failed",
            "model": "vllm-sr/mom-v1-blend",
            "selected_model": "acknowledged-backend",
        },
    ]
    result = metric("balance", [], calls, 3)
    assert result["selected_models"] == {"actual-backend": 1, "acknowledged-backend": 1}
    assert result["pending_selection_count"] == 1


def _request(case_id: str, selected_model: str | None, **fields: object) -> dict:
    return {
        "role": "subject",
        "case_id": case_id,
        "status": "completed",
        "selected_model": selected_model,
        "decision": f"route-{selected_model}" if selected_model else None,
        "inference_call_count": 1,
        **fields,
    }


UNACKNOWLEDGED = {"status": "failed", "model": "vllm-sr/mom-v1-blend"}


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        pytest.param(
            [_request("task", model) for model in ("a", "a", "b", "a")],
            {
                "multi_request_tasks": 1,
                "switched_tasks": 1,
                "model_switches": 2,
                "max_switches_per_task": 2,
                "decision_changed_tasks": 1,
            },
            id="a-a-b-a",
        ),
        pytest.param(
            [_request("task", "a")],
            {
                "multi_request_tasks": 0,
                "unswitched_tasks": 0,
                "mean_switches_per_task": None,
                "max_switches_per_task": None,
            },
            id="single-request-task",
        ),
        pytest.param(
            [
                _request("task", "a"),
                _request("task", "judge", role="judge"),
                _request("task", "user", role="simulator"),
                _request("task", "a"),
            ],
            {
                "multi_request_tasks": 1,
                "model_switches": 0,
                "decision_changed_tasks": 0,
            },
            id="judge-and-simulator-ignored",
        ),
        pytest.param(
            [
                _request("task", "a"),
                _request("task", None, **UNACKNOWLEDGED),
                _request("task", "a"),
            ],
            {
                "multi_request_tasks": 1,
                "model_switches": 0,
                "unknown_model_requests": 1,
            },
            id="unknown-model-is-not-a-switch",
        ),
        pytest.param(
            [
                _request("task", "a"),
                _request("task", None, **UNACKNOWLEDGED),
                _request("task", "b"),
            ],
            {"model_switches": 1, "unknown_model_requests": 1},
            id="switch-across-unknown-model",
        ),
        pytest.param(
            [_request("task", "a"), _request("task", "b", inference_call_count=3)],
            {"multi_request_tasks": 0, "model_switches": 0, "multi_inference_tasks": 1},
            id="multi-inference-request",
        ),
        pytest.param(
            [
                _request("task", "a"),
                _request(
                    "task",
                    "b",
                    inference_call_count=None,
                    model_usage=[{"model": "b"}, {"model": "c"}],
                ),
            ],
            {"multi_request_tasks": 0, "model_switches": 0, "multi_inference_tasks": 1},
            id="partial-trace-lists-several-inferences",
        ),
        pytest.param(
            [
                _request("task-1", "a"),
                _request("task-2", "b"),
                _request("task-1", "a"),
                _request("task-2", "b"),
            ],
            {"multi_request_tasks": 2, "model_switches": 0},
            id="interleaved-tasks",
        ),
        pytest.param(
            [_request("task", "a", decision="x"), _request("task", "a", decision="y")],
            {"switched_tasks": 0, "decision_changed_tasks": 1},
            id="decision-change-without-switch",
        ),
    ],
)
def test_continuity_counts_switches_between_known_subject_selections(
    calls: list[dict], expected: dict
) -> None:
    block = metric("mom", [], calls, 1)["continuity"]
    assert {key: block[key] for key in expected} == expected


def test_continuity_counts_switches_by_resulting_request_phase() -> None:
    calls = [
        _request("task", "small", phase="user_turn"),
        _request("task", "large", phase="tool_loop"),
        _request("task", "small", phase="tool_loop"),
    ]
    block = metric("mom", [], calls, 1)["continuity"]
    assert block["model_switches"] == 2
    assert block["model_switches_by_phase"] == {"tool_loop": 2}


def test_legacy_calls_keep_unknown_phase_and_cache_observation() -> None:
    calls = [_request("task", "small"), _request("task", "large")]
    result = metric("mom", [], calls, 1)
    assert result["continuity"]["model_switches_by_phase"] == {"unknown": 1}
    assert result["cache_read_call_count"] == 0
    assert result["cache_read_ratio"] is None


def test_cache_read_ratio_uses_only_reported_provider_fields() -> None:
    calls = [
        _request(
            "task-1",
            "model",
            usage={
                "input_tokens": 4,
                "cached_input_tokens": 2,
                "cache_write_tokens": 0,
                "output_tokens": 1,
            },
            cache_read_reported=True,
            cache_write_reported=True,
        ),
        _request(
            "task-2",
            "model",
            usage={
                "input_tokens": 10,
                "cached_input_tokens": 100,
                "cache_write_tokens": 0,
                "output_tokens": 1,
            },
            cache_read_reported=False,
            cache_write_reported=False,
        ),
    ]
    result = metric("mom", [], calls, 2)
    assert result["cache_read_call_count"] == 1
    assert result["cache_read_tokens"] == 2
    assert result["cache_read_prompt_tokens"] == 6
    assert result["cache_read_ratio"] == 2 / 6


def test_cache_read_count_includes_reported_calls_without_complete_usage() -> None:
    result = metric(
        "mom",
        [],
        [_request("task", "model", usage=None, cache_read_reported=True)],
        1,
    )
    assert result["cache_read_call_count"] == 1
    assert result["cache_read_ratio"] is None
    assert result["cache_read_tokens"] is None
    assert result["cache_read_prompt_tokens"] is None


def test_cache_read_report_keeps_unknown_observation_unknown() -> None:
    result = metric(
        "mom",
        [],
        [
            _request(
                "task",
                "model",
                usage={
                    "input_tokens": 8,
                    "cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 2,
                },
                cache_read_usage=None,
                cache_read_reported=True,
            )
        ],
        1,
    )
    assert result["cache_read_call_count"] == 1
    assert result["cache_read_ratio"] is None
    assert result["cache_read_tokens"] is None
    assert result["cache_read_prompt_tokens"] is None


def test_cache_read_ratio_keeps_reported_mom_child_calls() -> None:
    calls = [
        _request(
            "task",
            "model",
            usage={
                "input_tokens": 10,
                "cached_input_tokens": 4,
                "cache_write_tokens": 0,
                "output_tokens": 2,
            },
            cache_read_reported=False,
            model_usage=[
                {
                    "usage": {
                        "input_tokens": 5,
                        "cached_input_tokens": 3,
                        "cache_write_tokens": 0,
                        "output_tokens": 1,
                    },
                    "cache_read_reported": True,
                },
                {
                    "usage": {
                        "input_tokens": 5,
                        "cached_input_tokens": 1,
                        "cache_write_tokens": 0,
                        "output_tokens": 1,
                    },
                    "cache_read_reported": False,
                },
            ],
        )
    ]
    result = metric("mom", [], calls, 1)
    assert result["cache_read_call_count"] == 1
    assert result["cache_read_tokens"] == 3
    assert result["cache_read_prompt_tokens"] == 8
    assert result["cache_read_ratio"] == 3 / 8


def _routed_run(routes: dict[str, list[str]]) -> dict:
    calls = [
        _request(task, model) for task, models in routes.items() for model in models
    ]
    results = [
        {"case_id": "task-1", "status": "completed", "correct": True},
        {"case_id": "task-2", "status": "completed", "correct": False},
    ]
    return metric("mom", results, calls, 2, planned_case_ids=["task-1", "task-2"])


def test_continuity_separates_steady_and_switching_runs_with_equal_accuracy() -> None:
    steady = _routed_run({"task-1": ["big", "big"], "task-2": ["small", "small"]})
    switching = _routed_run({"task-1": ["big", "small"], "task-2": ["small", "big"]})
    mixed = _routed_run({"task-1": ["big", "small"], "task-2": ["small", "small"]})
    assert steady["accuracy"] == switching["accuracy"] == mixed["accuracy"] == 0.5
    assert steady["selected_models"] == switching["selected_models"]
    assert steady["decisions"] == switching["decisions"]
    unchanged = {
        "session_mode": "stateless",
        "unknown_model_requests": 0,
        "multi_inference_tasks": 0,
    }
    assert steady["continuity"] == {
        "multi_request_tasks": 2,
        "switched_tasks": 0,
        "switched_accuracy": None,
        "unswitched_tasks": 2,
        "unswitched_accuracy": 0.5,
        "model_switches": 0,
        "mean_switches_per_task": 0.0,
        "max_switches_per_task": 0,
        "decision_changed_tasks": 0,
        "model_switches_by_phase": {},
        **unchanged,
    }
    assert switching["continuity"] == {
        "multi_request_tasks": 2,
        "switched_tasks": 2,
        "switched_accuracy": 0.5,
        "unswitched_tasks": 0,
        "unswitched_accuracy": None,
        "model_switches": 2,
        "mean_switches_per_task": 1.0,
        "max_switches_per_task": 1,
        "decision_changed_tasks": 2,
        "model_switches_by_phase": {"unknown": 2},
        **unchanged,
    }
    assert mixed["continuity"]["switched_accuracy"] == 1.0
    assert mixed["continuity"]["unswitched_accuracy"] == 0.0


def test_report_continuity_follows_stored_call_order(tmp_path: Path) -> None:
    store = Store(tmp_path)
    document = _manifest()
    document["benchmark_options"] = {}
    document["targets"][0].update(
        id="balance",
        kind="mom",
        model="balance",
        config_hash="frozen",
        max_inference_calls=1,
    )
    run, _ = store.create(plan(document))
    store.result(
        run["id"], "one", "balance", "completed", {"correct": True, "score": 1}
    )
    calls = (
        ("subject", "a", "user_turn", True, 2),
        ("judge", "flash", None, None, 0),
        ("subject", "b", "tool_loop", True, 2),
        ("subject", "c", "user_turn", False, 0),
    )
    for role, model, phase, cache_reported, cached_tokens in calls:
        call = store.start_call(run["id"], "one", "balance", role, {"model": "balance"})
        data = {
            "selected_model": model,
            "decision": model,
            "inference_call_count": 1,
        }
        if role == "subject":
            data.update(
                phase=phase,
                cache_read_reported=cache_reported,
                usage={
                    "input_tokens": 7,
                    "cached_input_tokens": cached_tokens,
                    "cache_write_tokens": 1,
                    "output_tokens": 3,
                },
            )
        store.finish_call(
            call,
            "completed",
            data,
        )
    report = make_report(store, run["id"])
    target = report["summary"]["targets"][0]
    continuity = target["continuity"]
    assert report["benchmarks"][0]["continuity"] == continuity
    assert (continuity["switched_tasks"], continuity["model_switches"]) == (1, 2)
    assert (continuity["switched_accuracy"], continuity["decision_changed_tasks"]) == (
        1.0,
        1,
    )
    assert continuity["model_switches_by_phase"] == {
        "tool_loop": 1,
        "user_turn": 1,
    }
    assert target["cache_read_call_count"] == 2
    assert target["cache_read_tokens"] == 4
    assert target["cache_read_prompt_tokens"] == 20
    assert target["cache_read_ratio"] == 0.2


@pytest.mark.parametrize("change", ["prices", "limits", "native-profile", "judge"])
def test_comparison_rejects_incompatible_protocol(tmp_path, change):
    store = Store(tmp_path)
    baseline, candidate = _manifest(), _manifest()
    candidate["benchmark_options"] = baseline["benchmark_options"] = {}
    if change == "prices":
        candidate["targets"][0]["prices"]["flash"]["input"] = 0.01
    elif change == "limits":
        candidate["limits"] = {"max_output_chars": 16}
    elif change == "native-profile":
        candidate["targets"][0]["request_params"] = {"reasoning_effort": "high"}
    else:
        baseline["benchmark_options"] = candidate["benchmark_options"] = {
            "simpleqa-verified": {"judge": "flash"}
        }
        candidate["targets"][0]["model"] = "other"
        candidate["targets"][0]["prices"]["other"] = candidate["targets"][0]["prices"][
            "flash"
        ]
    with pytest.raises(ValueError, match="Cannot compare"):
        compare(store, _record(store, baseline), _record(store, candidate))


def test_server_provenance_is_observed_and_old_rows_stay_unknown(tmp_path):
    store = Store(tmp_path)
    manifest = _manifest()
    observed = capture_runner(plan(manifest))
    assert len(observed["source_sha256"]) == 64
    assert len(observed["environment_sha256"]) == 64
    assert "transport.py" in observed["source_files"]
    old = _record(store, manifest)
    new = _record(store, manifest, observed)
    assert make_report(store, old)["provenance"]["runner"] is None
    assert make_report(store, new)["provenance"]["runner"] == observed
    with pytest.raises(ValueError, match="captured by the service"):
        plan({**manifest, "runner_provenance": {"source_sha256": "forged"}})


def test_learning_preview_distribution_and_replay_rejection(tmp_path):
    store = Store(tmp_path)
    baseline = _record(store, _manifest())
    manifest = _manifest()
    manifest["mode"] = "preview"
    manifest["targets"] = [
        {
            **manifest["targets"][0],
            "id": "balance",
            "kind": "mom",
            "preview_url": "http://127.0.0.1:1/api/v1/routing/preview",
            "session_mode": SESSION_AWARE,
        }
    ]
    frozen = plan(manifest)
    assert frozen["preview_context"]["sampling_seed"] == frozen["seed"]
    preview, _ = store.create(frozen)
    routing = {
        "selection_status": "execution_required",
        "selection_reason": "runtime learning state",
        "selection_method": "static",
        "selected_model": "flash",
        "decision_result": {"plugins": []},
        "selection_provenance": {"mode": "read_only_snapshot", "state_dependent": True},
    }
    store.result(
        preview["id"], "one", "balance", "completed", {"details": {"routing": routing}}
    )
    store.status(preview["id"], "completed")
    report = make_report(store, preview["id"])
    assert report["summary"]["targets"][0]["continuity"]["session_mode"] == STATELESS
    assert report["summary"]["targets"][0]["selection_statuses"] == {
        "execution_required": 1
    }
    assert report["benchmarks"][0]["selection_reasons"] == {"runtime learning state": 1}
    with pytest.raises(ValueError, match="State-dependent"):
        replay(store, baseline, preview["id"])


def test_failed_run_explains_first_failure_and_legacy_report_is_read_only(
    tmp_path, monkeypatch
):
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise CallFailure("total request deadline exceeded; private transport detail")

    monkeypatch.setattr("cli.sr_bench.engine.chat", fail)
    store = Store(tmp_path)
    run = Engine(store).start(_manifest())
    deadline = time.monotonic() + 5
    while store.get(run["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    completed = store.get(run["id"])
    assert completed["status"] == "failed"
    assert "Case one, target flash" in completed["error"]
    assert "deadline exceeded" in completed["error"]
    assert "private" not in completed["error"]
    assert calls == [True]
    report = make_report(store, run["id"])
    assert report["failure"]["inferred_from_saved_results"] is False
    assert store.events(run["id"])[-1]["data"]["error"] == completed["error"]

    # A historical failed row stays untouched: inference is confined to reporting.
    old, _ = store.create(plan(_manifest()))
    store.result(old["id"], "one", "flash", "failed", {"error": "ReadTimeout"})
    store.status(old["id"], "failed")
    old_report = make_report(store, old["id"])
    assert old_report["failure"]["reason"] == "Target idle/read timeout"
    assert old_report["failure"]["inferred_from_saved_results"] is True
    assert store.get(old["id"])["error"] is None


def test_output_diagnostics_keep_length_and_nonempty_format_failures_distinct(
    tmp_path, monkeypatch
):
    def respond(_target, messages, *_args, **_kwargs):
        name = messages[0]["content"]
        return {
            "final": "I cannot select one option." if name == "format" else "A",
            "finish_reason": "length" if name == "length" else "stop",
            "output_complete": name != "length",
            "cost_usd": 0.001,
            "latency_s": 1,
        }

    monkeypatch.setattr("cli.sr_bench.engine.chat", respond)
    document = _manifest()
    document["cases"] = [
        {
            **document["cases"][0],
            "id": name,
            "messages": [{"role": "user", "content": name}],
        }
        for name in ("length", "format", "valid")
    ]
    store = Store(tmp_path)
    run = Engine(store).start(document)
    deadline = time.monotonic() + 5
    while store.get(run["id"])["status"] in {"queued", "running"}:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert store.get(run["id"])["status"] == "completed"
    before = store.results(run["id"])
    report = make_report(store, run["id"])
    target = report["summary"]["targets"][0]
    assert (target["complete"], target["completed"], target["correct"]) == (True, 3, 1)
    assert target["output_diagnostics"] == {
        "planned_cases": 3,
        "result_cases": 3,
        "output_limit_cases": 1,
        "strict_format": {
            "checked_cases": 2,
            "failed_cases": 1,
            "unassessed_cases": 1,
        },
        "subject_calls": {
            "total": 3,
            "finish_reasons": {"length": 1, "stop": 2},
            "unknown_finish_reason": 0,
        },
    }
    assert report["benchmarks"][0]["output_diagnostics"] == target["output_diagnostics"]
    rows = {row["case_id"]: row for row in before}
    calls = {call["case_id"]: call for call in store.calls(run["id"])}
    assert rows["length"]["correct"] is False
    assert rows["length"]["answer"] is None
    assert rows["format"]["answer"] is None
    assert calls["length"]["final"] == "A"
    assert calls["format"]["final"] == "I cannot select one option."
    assert store.results(run["id"]) == before


def test_output_diagnostics_leave_missing_checks_and_call_reasons_unassessed():
    results = [
        {
            "case_id": name,
            "status": "completed",
            "correct": True,
            "answer": None,
            "details": details,
        }
        for name, details in (("tool", {}), ("missing", {"strict_format": 0}))
    ]
    calls = [
        {"case_id": "tool", "role": "subject", "finish_reason": "tool_calls"},
        {"case_id": "missing", "role": "subject", "finish_reason": None},
        {"case_id": "pending", "role": "subject", "finish_reason": ""},
        {"case_id": "judge", "role": "judge", "finish_reason": "length"},
    ]
    result = metric("flash", results, calls, 4)
    assert result["cost_usd"] is None
    assert result["complete"] is False
    assert result["output_diagnostics"] == {
        "planned_cases": 4,
        "result_cases": 2,
        "output_limit_cases": 0,
        "strict_format": {
            "checked_cases": 0,
            "failed_cases": 0,
            "unassessed_cases": 4,
        },
        "subject_calls": {
            "total": 3,
            "finish_reasons": {"tool_calls": 1},
            "unknown_finish_reason": 2,
        },
    }


def test_output_diagnostics_cover_all_pages_targets_and_benchmarks(
    tmp_path, monkeypatch
):
    document = _manifest()
    document["targets"].append({**document["targets"][0], "id": "other"})
    document["cases"] = [
        {
            **document["cases"][0],
            "id": str(index),
            "benchmark": "gpqa-diamond" if index == 501 else "mmlu-pro",
        }
        for index in range(502)
    ]
    store = Store(tmp_path)
    run, _ = store.create(plan(document))
    for index, case in enumerate(document["cases"]):
        details = (
            {"quality_failure": "output_limit", "output_complete": False}
            if index == 500
            else {"strict_format": index != 501}
        )
        store.result(
            run["id"],
            case["id"],
            "flash",
            "completed",
            {"correct": index < 500, "score": int(index < 500), "details": details},
        )
        call = store.start_call(run["id"], case["id"], "flash", "subject", {})
        store.finish_call(
            call,
            "completed",
            {"finish_reason": "length" if index == 500 else "stop"},
        )
    assert store.page(run["id"], "results", limit=500)["next_cursor"] is not None
    assert store.page(run["id"], "calls", limit=500)["next_cursor"] is not None
    original_calls = store.calls

    def summary_calls(run_id, summary=False):
        assert summary is True, "Report must not load full response bodies"
        return original_calls(run_id, summary=summary)

    monkeypatch.setattr(store, "calls", summary_calls)
    report = make_report(store, run["id"])
    targets = {
        row["id"]: row["output_diagnostics"] for row in report["summary"]["targets"]
    }
    assert targets["flash"]["planned_cases"] == 502
    assert targets["flash"]["output_limit_cases"] == 1
    assert targets["flash"]["strict_format"] == {
        "checked_cases": 501,
        "failed_cases": 1,
        "unassessed_cases": 1,
    }
    assert targets["flash"]["subject_calls"]["finish_reasons"] == {
        "length": 1,
        "stop": 501,
    }
    assert targets["other"]["result_cases"] == 0
    assert targets["other"]["strict_format"]["unassessed_cases"] == 502
    assert targets["other"]["subject_calls"]["total"] == 0
    benchmarks = {
        (row["target_id"], row["benchmark"]): row["output_diagnostics"]
        for row in report["benchmarks"]
    }
    assert benchmarks["flash", "mmlu-pro"]["planned_cases"] == 501
    assert benchmarks["flash", "mmlu-pro"]["output_limit_cases"] == 1
    assert benchmarks["flash", "mmlu-pro"]["strict_format"]["failed_cases"] == 0
    assert benchmarks["flash", "gpqa-diamond"]["planned_cases"] == 1
    assert benchmarks["flash", "gpqa-diamond"]["strict_format"]["failed_cases"] == 1


def test_full_timeout_matrix_remains_comparable_without_retry_or_evidence_edits(
    tmp_path, monkeypatch
):
    requested = []

    def respond(target, messages, *_args, **_kwargs):
        index = int(messages[0]["content"])
        requested.append((target["id"], index))
        if target["id"] == "glm" and index == 13:
            raise CallFailure("total request deadline exceeded")
        return {
            "final": "A" if index < (9 if target["id"] == "glm" else 11) else "B",
            "model": target["model"],
            "usage": {
                "input_tokens": 10,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 1,
            },
            "cost_usd": {
                "flash": 0.003,
                "qwen": 0.001,
                "glm": 0.002,
                "balance": 0.0005,
            }[target["id"]],
            "latency_s": 1,
            "inference_call_count": 1,
        }

    monkeypatch.setattr("cli.sr_bench.engine.chat", respond)
    document = _manifest()
    prototype = document["targets"][0]
    document["benchmark_options"] = {}
    document["targets"] = [
        {
            **prototype,
            "id": name,
            "model": name,
            "prices": {name: prototype["prices"]["flash"]},
        }
        for name in ("flash", "qwen", "glm")
    ]
    document["cases"] = [
        {
            **document["cases"][0],
            "id": str(i),
            "messages": [{"role": "user", "content": str(i)}],
        }
        for i in range(14)
    ]
    document["limits"] = {"concurrency": 1}
    store = Store(tmp_path)
    engine = Engine(store)
    baseline = engine.start(document)
    engine.threads[baseline["id"]].join(timeout=5)
    baseline = store.get(baseline["id"])
    assert baseline["status"] == "failed"
    assert baseline["progress"]["completed"] == 41
    assert baseline["progress"]["failed"] == 1
    assert len(requested) == len(set(requested)) == 42
    target = {
        **prototype,
        "id": "balance",
        "kind": "mom",
        "config_hash": "frozen",
        "max_inference_calls": 1,
    }
    candidate = engine.start(candidate_manifest(baseline, [target]))
    engine.threads[candidate["id"]].join(timeout=5)
    original = list(store.db.iterdump())
    result = compare(store, baseline["id"], candidate["id"])
    assert list(store.db.iterdump()) == original
    assert result["baseline_status"] == "failed"
    assert result["baseline_quality_complete"] is False
    assert result["candidate_quality_complete"] is True
    metrics = {row["id"]: row for row in result["baseline_targets"]}
    assert set(metrics) == {"glm", "flash", "qwen"}
    assert metrics["glm"]["correct"] == 9
    assert metrics["glm"]["accuracy"] == 9 / 14
    assert (
        metrics["glm"]["total"],
        metrics["glm"]["scored"],
        metrics["glm"]["failed"],
        metrics["glm"]["pending"],
    ) == (14, 13, 1, 0)
    assert metrics["glm"]["cost_usd"] is None
    assert metrics["glm"]["known_cost_usd"] == pytest.approx(0.026)
    assert result["baseline_tied_best_target_ids"] == ["flash", "qwen"]
    assert result["baseline_selected_target_id"] == "qwen"
    assert result["comparisons"][0]["paired_cases"] == 14
    assert result["comparisons"][0]["quality_delta"] == 0
    assert result["comparisons"][0]["subject_cost_saving_percent"] == pytest.approx(50)
    assert run_options(store, "comparison")["baselines"][0]["run_id"] == baseline["id"]
    assert (
        run_options(store, "comparison", baseline["id"])["options"][0]["run_id"]
        == candidate["id"]
    )
    assert run_options(store, "replay", baseline["id"])["baseline"] is None
    assert len(requested) == 56  # Only the explicit candidate start adds calls.


@pytest.mark.parametrize(
    "failed_target,correct", [("unknown", {"0", "1"}), ("unknown", {"0"})]
)
def test_failed_best_or_quality_tie_keeps_unknown_cost_and_suppresses_savings(
    tmp_path, failed_target, correct
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(
        store,
        ["known", "unknown"],
        {"known": 2, "unknown": None},
        {"known": {"0"}, "unknown": correct},
    )
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    store.result(
        baseline,
        "4",
        failed_target,
        "failed",
        {"error": "total request deadline exceeded", "benchmark": "gpqa-diamond"},
    )
    store.status(baseline, "failed")
    original = list(store.db.iterdump())
    result = compare(store, baseline, candidate)
    assert not result["baseline_cost_comparison_eligible"]
    assert result["comparisons"][0]["subject_cost_saving_percent"] is None
    assert result["comparisons"][0]["cache_neutral_cost_saving_percent"] is None
    assert {r["id"] for r in result["baseline_targets"]} == {"known", "unknown"}
    assert list(store.db.iterdump()) == original


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "invalid", ["missing", "running", "ungraded", "cancelled", "duplicate", "extra"]
)
def test_comparison_rejects_ambiguous_or_absent_outcomes(
    tmp_path, monkeypatch, side, invalid
):
    store = Store(tmp_path)
    baseline = _record(store, _manifest())
    candidate = _record(store, _manifest())
    original_results = store.results
    chosen = baseline if side == "baseline" else candidate

    def altered(run_id):
        rows = original_results(run_id)
        if run_id != chosen:
            return rows
        row = rows[0]
        return {
            "missing": [],
            "running": [{**row, "status": "running"}],
            "ungraded": [{**row, "correct": None}],
            "cancelled": [{**row, "status": "cancelled"}],
            "duplicate": [row, row],
            "extra": [row, {**row, "case_id": "unplanned"}],
        }[invalid]

    monkeypatch.setattr(store, "results", altered)
    with pytest.raises(ValueError, match="quality results"):
        compare(store, baseline, candidate)


def test_failed_candidate_uses_zero_outcome_and_planned_population(tmp_path):
    store = Store(tmp_path)
    baseline = _record(store, _manifest())
    candidate = _record(store, _manifest())
    store.result(
        candidate, "one", "flash", "failed", {"correct": True, "benchmark": "mmlu-pro"}
    )
    store.status(candidate, "failed")
    original = list(store.db.iterdump())
    comparison = compare(store, baseline, candidate)
    assert comparison["candidate_quality_complete"] is False
    assert comparison["comparisons"][0]["quality_delta"] == -1
    assert comparison["comparisons"][0]["losses"] == 1
    assert list(store.db.iterdump()) == original
    changed = copy.deepcopy(store.get(candidate))
    # A nonempty subset must not gain zero-filled results from a larger plan.
    changed["manifest"]["execution_cells"] = [
        {"case_id": "elsewhere", "target_id": "flash"}
    ]
    with pytest.raises(ValueError, match="planned cases"):
        ComparisonValidator(store, store.get(baseline)).validate(changed)


@pytest.mark.parametrize("receipt", ["missing", "unknown_usage"])
@pytest.mark.parametrize("outcome", ["completed", "failed"])
def test_cell_without_complete_billing_never_sums_remaining_cost_as_total(
    tmp_path, receipt, outcome
):
    store = Store(tmp_path)
    baseline = _weighted_matrix(store, ["flash"], {"flash": 2}, {"flash": {"0"}})
    candidate = _weighted_matrix(
        store, ["balance"], {"balance": 1}, {"balance": {"0"}}, candidate=True
    )
    call = next(c for c in store.calls(baseline) if c["case_id"] == "4")
    if receipt == "missing":
        store.db.execute("DELETE FROM calls WHERE id=?", (call["id"],))
        store.db.commit()
    else:
        store.finish_call(call["id"], "failed", {"cost_usd": None, "usage": None})
    store.result(
        baseline,
        "4",
        "flash",
        outcome,
        {
            "error": "Request deadline exceeded",
            "benchmark": "gpqa-diamond",
            "correct": False,
        },
    )
    store.status(baseline, "failed")
    original = list(store.db.iterdump())
    result = compare(store, baseline, candidate)
    metric = result["baseline_targets"][0]
    assert metric["known_cost_usd"] == pytest.approx(1.6)
    assert metric["cost_usd"] is None
    assert metric["total_spend_usd"] is None
    assert metric["cost_complete"] is False
    assert result["comparisons"][0]["subject_cost_saving_percent"] is None
    assert make_report(store, baseline)["summary"]["total_spend_usd"] is None
    assert list(store.db.iterdump()) == original


def test_report_requires_receipts_for_actual_planned_cases_not_just_equal_counts(
    tmp_path,
):
    store = Store(tmp_path)
    run_id = _record(store, _manifest())
    # An incomplete result set must not let an unrelated receipt stand in for
    # a missing planned case merely because the number of receipts matches.
    store.db.execute("DELETE FROM results WHERE run_id=?", (run_id,))
    store.db.execute("UPDATE calls SET case_id='unplanned' WHERE run_id=?", (run_id,))
    store.db.commit()
    report = make_report(store, run_id)
    target = report["summary"]["targets"][0]
    assert target["total"] == target["pending"] == 1
    assert target["cost_complete"] is False
    assert target["cost_usd"] is None
    assert target["total_spend_usd"] is None
    assert report["summary"]["total_spend_usd"] is None


def test_mixed_baseline_still_requires_outcomes_for_every_planned_target(
    tmp_path, monkeypatch
):
    store = Store(tmp_path)
    document = _manifest()
    document["targets"].append(
        {
            **document["targets"][0],
            "id": "mom",
            "kind": "mom",
            "config_hash": "frozen",
            "max_inference_calls": 1,
        }
    )
    baseline = _record(store, document)
    store.status(baseline, "failed")
    original_results = store.results
    monkeypatch.setattr(
        store,
        "results",
        lambda run_id: [r for r in original_results(run_id) if r["target_id"] != "mom"],
    )
    with pytest.raises(ValueError, match="quality results"):
        ComparisonValidator(store, store.get(baseline))


def _latency_p50(*samples):
    rows = [dict(status="completed", **sample) for sample in samples]
    return metric("demo", rows, [], len(rows))["latency_p50_s"]


def test_metric_keeps_subject_only_latency_samples():
    assert _latency_p50({"subject_latency_s": 2.0}) == 2.0


def test_metric_skips_null_subject_latency_without_crashing():
    assert (
        _latency_p50(
            {"subject_latency_s": None, "latency_s": 9.0},
            {"subject_latency_s": 2.0, "latency_s": 5.0},
        )
        == 2.0
    )


def test_metric_keeps_zero_subject_latency():
    assert _latency_p50({"subject_latency_s": 0.0, "latency_s": 4.0}) == 0.0


def test_metric_falls_back_to_wall_time_for_legacy_rows():
    assert _latency_p50({"latency_s": 3.0}) == 3.0


def test_metric_wall_time_percentile_uses_wall_time_only():
    rows = [
        {"status": "completed", "subject_latency_s": 1.0, "latency_s": 7.0},
        {"status": "completed", "subject_latency_s": None},
    ]
    result = metric("demo", rows, [], len(rows))
    assert result["latency_p50_s"] == 1.0
    assert result["case_wall_time_p50_s"] == 7.0
