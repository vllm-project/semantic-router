"""Branch scheduling works from evidence shared by independently scored trees."""

import pytest
from recipe_lab.search import portfolio


def summary(budget=2):
    return {
        "stage_sha256": "new",
        "completed_trials": 2,
        "parent_search": {
            "main_stage_sha256": "new",
            "available_trials": budget,
            "branches": {
                name: {"config_sha256": name, "trials": n, "last_trial": n}
                for n, name in enumerate(("old", "new"), 1)
            },
        },
    }


def proposal(stage, tasks, calls, *, ratio=None):
    return {
        "search_stage_sha256": stage,
        "receipt": {
            "mode": "EXPLORE",
            "effective_mode": "EXPLORE",
            "selected": {"config_sha256": stage + "-child"},
            "candidates": [
                {
                    "score": 100 if stage == "old" else 0,
                    "intervention_cost": {"added_strong_calls": calls},
                    "exploration_tie": {
                        "marginal_coverage": {"new_first_tasks": tasks}
                    },
                    "reversion": {"ratio": ratio},
                }
            ],
        },
    }


@pytest.mark.parametrize(("budget", "expected"), [(2, "old"), (1, "new")])
def test_tradeoff_uses_budget_and_not_local_scores(budget, expected):
    result = portfolio.allocate(
        summary(budget), [proposal("old", 1, 0), proposal("new", 3, 1)]
    )
    assert result["search_stage_sha256"] == expected
    assert all(
        r["on_frontier"] for r in result["receipt"]["parent_search"]["proposals"]
    )


def test_dominated_proposal_waits_even_if_its_local_score_was_larger():
    a, b = proposal("old", 1, 3), proposal("new", 2, 1)
    assert portfolio.allocate(summary(), [a, b]) is b
    assert b["receipt"]["parent_search"]["proposals"][0]["on_frontier"] is False


def test_missing_fields_do_not_imply_zero_cost_or_novelty():
    a = proposal("old", 1, 5, ratio=1)
    b = proposal("new", 1, None)
    assert portfolio.allocate(summary(), [a, b]) is a


def measure(stage, config, confirmation=None):
    return {
        "search_stage_sha256": stage,
        "receipt": {
            "mode": "MEASURE",
            "effective_mode": "MEASURE",
            "measurement": {
                "target": {
                    "class_id": "edit",
                    "candidate_sha256": config,
                    "cases": ["a", "b"],
                },
                "confirmation_of": confirmation,
            },
        },
    }


def test_only_explicit_confirmation_can_revisit_materialized_parent():
    retry = measure("old", "new")
    candidate = proposal("new", 1, 2)
    assert portfolio.allocate(summary(), [retry, candidate]) is candidate
    assert (
        candidate["receipt"]["parent_search"]["proposals"][0]["reason"]
        == "already_expanded"
    )
    confirm = measure("old", "new", "trial-one")
    assert portfolio.allocate(summary(1), [measure("new", "other"), confirm]) is confirm


def test_local_stop_does_not_block_other_branches():
    gate = {"mode": "STOP", "reason": "confirmed no gain"}
    stop = {
        "search_stage_sha256": "old",
        "requested_confirmation": "trial-one",
        "mode": {"matched_rules": [gate]},
        "receipt": {
            **gate,
            "effective_mode": "STOP",
        },
    }
    assert (
        portfolio.allocate(summary(), [stop, proposal("new", 2, 0)])[
            "search_stage_sha256"
        ]
        == "new"
    )
    result = portfolio.allocate(summary(), [stop, measure("new", "old")])
    assert result["status"] == "no_eligible_candidate"
    assert [p["state"] for p in result["proposals"]] == ["stopped", "paused"]
    assert result["proposals"][0]["blocked_confirmation"] == "trial-one"
    assert result["proposals"][0]["blocking_rules"] == [gate]


def test_optional_repeat_requires_decision_value_and_waits_behind_fresh_edits():
    report = summary()
    impact = {"observations": 2, "changes": []}
    report["parent_search"]["repeat_impacts"] = {"b": impact}
    retry = measure("old", "edit")
    retry["mode"] = {"deferrable_repeat": "b"}
    blocked = portfolio.allocate(report, [retry])
    assert blocked["status"] == "no_eligible_candidate"
    assert blocked["proposals"][0]["reason"] == "no_supported_decision_change"
    impact["changes"] = ["parent"]
    candidate = proposal("new", 1, 0)
    assert portfolio.allocate(report, [retry, candidate]) is candidate
    assert portfolio.allocate(report, [retry]) is retry
    assert retry["receipt"]["parent_search"]["reason"] == "repeat_sensitive_result"
    repair = measure("old", "other")
    assert portfolio.allocate(report, [candidate, repair]) is repair


def test_measured_tradeoffs_use_absolute_metrics_and_ignore_incomplete_trials():
    from recipe_lab.search import parent_comparison
    from tests.test_stability import result, study

    setup = study()
    setup["initial_parent_sha256"] = "origin"
    setup["initial_assessment"] = result("origin", "seed", 5, 5)
    setup["promotion"] = parent_comparison.resolve(
        {"guards": [], "frontier": ["resolved", "seconds"]}, setup["baselines"]
    )
    closed = {
        "fast": result("fast", "f", 2, 2, passed=False),
        "slow": result("slow", "s", 7, 7),
        "replica": result("slow", "r", 5, 5),
        "missing": {"candidate_sha256": "incomplete"},
        "partial": dict(
            result("partial", "p", 1, 1), recovery_cost={"segmented": True}
        ),
    }
    evidence = portfolio.measured_frontier(setup, closed)
    assert evidence["members"] == ["origin", "fast"]
    assert evidence["values"]["slow"] == {"resolved": 2, "seconds": 12}
    assert set(evidence["values"]) == {"origin", "fast", "slow"}
    for invalid in (["seconds"], ["resolved", "submitted"], ["resolved", "resolved"]):
        with pytest.raises(ValueError, match="frontier"):
            parent_comparison.resolve(
                {"guards": [], "frontier": invalid}, setup["baselines"]
            )
