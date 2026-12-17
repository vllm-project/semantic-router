import importlib.util
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

FULL_PERCENT = 100.0


def load_experiment_module():
    path = Path(__file__).with_name("agentic_routing_experiment.py")
    spec = importlib.util.spec_from_file_location("agentic_routing_experiment", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_remaining_turn_prior_blocks_early_low_history_switch():
    exp = load_experiment_module()

    current = exp.MODELS[0]
    stronger = exp.MODELS[1]
    full = exp.choose_agentic_model(
        base_choice=stronger,
        current=current,
        phase="user_turn",
        turn=1,
        switch_count=0,
        history_tokens=512,
        idle_expired=False,
        remaining_turn_prior=8.0,
        policy="acr-full",
    )
    no_prior = exp.choose_agentic_model(
        base_choice=stronger,
        current=current,
        phase="user_turn",
        turn=1,
        switch_count=0,
        history_tokens=512,
        idle_expired=False,
        remaining_turn_prior=8.0,
        policy="acr-no-remaining-prior",
    )

    assert full.model.name == current.name
    assert full.reason == "continuity_cost_blocks_switch"
    assert full.prior_mass > no_prior.prior_mass
    assert full.continuation_mass > no_prior.continuation_mass
    assert no_prior.model.name == stronger.name


def test_simulated_rows_include_continuation_evidence():
    exp = load_experiment_module()

    rows = exp.simulate_workload(
        session_count=2,
        turn_count=4,
        seed=20260530,
        scenario=exp.SCENARIOS["tool-heavy"],
        agentic_policy="acr-full",
    )
    summary = exp.summarize(rows)

    assert rows
    assert "remaining_turn_prior" in rows[0]
    assert "remaining_turns_estimate" in rows[0]
    assert "continuation_mass" in rows[0]
    assert summary["mean_continuation_mass"] is not None
    assert summary["mean_remaining_turns_estimate"] is not None


def test_ablation_outputs_include_remaining_prior_policy_and_svg(tmp_path):
    exp = load_experiment_module()

    summary = exp.write_ablation_outputs(
        scenarios=("balanced",),
        seeds=[20260530],
        sessions=2,
        turns=4,
        out_dir=tmp_path,
    )

    policies = {row["policy"] for row in summary["by_policy"]}
    assert "acr-initial" in policies
    assert "acr-no-remaining-prior" in policies
    assert (tmp_path / "ablation_summary.csv").exists()
    svg = (tmp_path / "summary.svg").read_text()
    assert "Agentic Routing Ablation" in svg
    assert "acr-initial" in svg
    assert "acr-no-remaining-prior" in svg


def test_initial_policy_models_merged_1974_capability_boundary():
    exp = load_experiment_module()

    current = exp.MODELS[0]
    stronger = exp.MODELS[1]

    full_provider_state = exp.agentic_boundary_decision(
        base_choice=stronger,
        current=current,
        phase="provider_state",
        turn=3,
        idle_expired=False,
        policy="acr-full",
    )
    initial_provider_state = exp.agentic_boundary_decision(
        base_choice=stronger,
        current=current,
        phase="provider_state",
        turn=3,
        idle_expired=False,
        policy="acr-initial",
    )
    full_topic_drift = exp.agentic_boundary_decision(
        base_choice=stronger,
        current=current,
        phase="topic_drift",
        turn=3,
        idle_expired=False,
        policy="acr-full",
    )
    initial_topic_drift = exp.agentic_boundary_decision(
        base_choice=stronger,
        current=current,
        phase="topic_drift",
        turn=3,
        idle_expired=False,
        policy="acr-initial",
    )

    assert full_provider_state == (current, "context_portability_hard_lock")
    assert initial_provider_state is None
    assert full_topic_drift == (stronger, "decision_drift_select")
    assert initial_topic_drift is None


def test_learning_architecture_eval_reports_required_metrics(tmp_path):
    exp = load_experiment_module()

    summary = exp.write_learning_architecture_outputs(tmp_path)

    assert summary["route_correctness_pct"] == FULL_PERCENT
    assert summary["replay_explainability_coverage_pct"] == FULL_PERCENT
    assert summary["bypass_correctness_pct"] == FULL_PERCENT
    assert summary["p50_overhead_ms"] is not None
    assert summary["p95_overhead_ms"] is not None
    assert summary["method_counts"]["session_aware"] >= 1
    assert summary["method_counts"]["bandit"] >= 1
    assert summary["method_counts"]["elo"] >= 1
    assert summary["method_counts"]["personalization"] >= 1
    assert (tmp_path / "learning_architecture_cases.csv").exists()
    assert (tmp_path / "learning_architecture_summary.json").exists()
    report = (tmp_path / "learning_architecture_report.md").read_text()
    assert "Router Learning Architecture Eval" in report
    assert "conversation-cache-stay" in report
    assert "privacy-bypass-local" in report


def test_pr_and_release_profiles_pass_on_deterministic_fixtures(tmp_path):
    exp = load_experiment_module()
    summary = exp.write_learning_architecture_outputs(tmp_path)
    for profile_name in ("pr", "release"):
        profile = exp.load_profile(profile_name)
        verdict = exp.evaluate_against_profile(summary, profile)
        assert verdict[
            "passed"
        ], f"{profile_name} profile should pass: {verdict['failed_metrics']}"
        assert verdict["n_failed"] == 0
        assert verdict["profile"] == profile_name


def test_profile_gate_catches_regression():
    exp = load_experiment_module()
    profile = exp.load_profile("pr")
    degraded = {
        "route_correctness_pct": 82.0,
        "replay_explainability_coverage_pct": 100.0,
        "bypass_correctness_pct": 100.0,
        "unnecessary_switch_rate_pct": 31.0,
        "cost_savings_pct": -3.0,
        "cache_token_delta": 5000,
        "p95_overhead_ms": 120.0,
    }
    verdict = exp.evaluate_against_profile(degraded, profile)
    assert verdict["passed"] is False
    assert set(verdict["failed_metrics"]) == {
        "route_correctness_pct",
        "unnecessary_switch_rate_pct",
        "cost_savings_pct",
        "p95_overhead_ms",
    }


def test_profile_gate_fails_on_missing_metric():
    exp = load_experiment_module()
    profile = exp.load_profile("pr")
    # Absent metrics must fail, never silently satisfy the gate: with only one
    # metric supplied, every other thresholded metric should be reported failed.
    n_thresholds = len(profile["thresholds"])
    verdict = exp.evaluate_against_profile({"route_correctness_pct": 100.0}, profile)
    assert verdict["passed"] is False
    assert verdict["n_failed"] == n_thresholds - 1
    # A present-but-None metric (e.g. bypass_correctness_pct with no bypass cases)
    # must also fail closed even when every other metric is within bounds.
    none_check = exp.evaluate_against_profile(
        {
            "route_correctness_pct": 100.0,
            "replay_explainability_coverage_pct": 100.0,
            "bypass_correctness_pct": None,
            "unnecessary_switch_rate_pct": 0.0,
            "cost_savings_pct": 10.0,
            "cache_token_delta": 0,
            "p95_overhead_ms": 1.0,
        },
        profile,
    )
    assert none_check["passed"] is False
    assert "bypass_correctness_pct" in none_check["failed_metrics"]


def test_load_profile_unknown_name_raises():
    exp = load_experiment_module()
    try:
        exp.load_profile("does-not-exist")
    except FileNotFoundError as e:
        assert "available" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError for unknown profile")


def test_unknown_profile_via_explicit_path(tmp_path):
    exp = load_experiment_module()
    p = tmp_path / "custom.json"
    p.write_text(
        '{"profile":"custom","thresholds":{"route_correctness_pct":{"min":50.0}}}'
    )
    profile = exp.load_profile(str(p))
    verdict = exp.evaluate_against_profile({"route_correctness_pct": 75.0}, profile)
    assert verdict["passed"] is True


def test_single_idle_mode_returns_one_valid_nonzero_turn():
    exp = load_experiment_module()
    scenario = replace(exp.SCENARIOS["balanced"], idle_mode="single")

    for seed in range(20):
        idle_turns = exp.idle_turns_for(10, scenario, random.Random(seed))

        assert len(idle_turns) == 1
        assert all(1 <= turn < 10 for turn in idle_turns)


def test_rare_idle_mode_returns_one_valid_nonzero_turn():
    exp = load_experiment_module()
    scenario = replace(exp.SCENARIOS["frontier-heavy"], idle_mode="rare")

    for seed in range(20):
        idle_turns = exp.idle_turns_for(10, scenario, random.Random(seed))

        assert len(idle_turns) == 1
        assert all(1 <= turn < 10 for turn in idle_turns)


def test_frequent_idle_mode_returns_valid_turns_for_short_sessions():
    exp = load_experiment_module()
    scenario = replace(exp.SCENARIOS["idle-heavy"], idle_mode="frequent")

    idle_turns = exp.idle_turns_for(4, scenario, random.Random(42))

    assert idle_turns
    assert all(1 <= turn < 4 for turn in idle_turns)


def test_all_default_scenarios_generate_valid_idle_turns():
    exp = load_experiment_module()

    for scenario in exp.SCENARIOS.values():
        idle_turns = exp.idle_turns_for(10, scenario, random.Random(42))

        assert idle_turns, f"{scenario.name} generated no idle turns"
        assert all(
            1 <= turn < 10 for turn in idle_turns
        ), f"{scenario.name} generated invalid idle turns: {idle_turns}"


def test_idle_turns_returns_empty_for_single_turn_session():
    exp = load_experiment_module()
    scenario = exp.SCENARIOS["balanced"]

    idle_turns = exp.idle_turns_for(1, scenario, random.Random(42))

    assert idle_turns == set()


def test_idle_turns_rejects_zero_turn_session():
    exp = load_experiment_module()
    scenario = exp.SCENARIOS["balanced"]

    with pytest.raises(ValueError, match="turn_count must be at least 1"):
        exp.idle_turns_for(0, scenario, random.Random(42))


def test_idle_turns_rejects_unsupported_mode():
    exp = load_experiment_module()
    scenario = replace(exp.SCENARIOS["balanced"], idle_mode="unknown")

    with pytest.raises(ValueError, match="Unsupported idle_mode"):
        exp.idle_turns_for(10, scenario, random.Random(42))


def test_simulation_marks_generated_idle_boundaries():
    exp = load_experiment_module()
    scenario = replace(exp.SCENARIOS["balanced"], idle_mode="single")

    rows = exp.simulate_workload(
        session_count=1,
        turn_count=10,
        seed=42,
        scenario=scenario,
    )

    idle_rows = [row for row in rows if row["idle_expired"]]

    assert len(idle_rows) == 1
    assert 1 <= idle_rows[0]["turn"] < 10
