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


def test_unobserved_leader_cannot_hide_a_supported_expansion():
    from tests.test_stability import result, study

    setup = study()
    setup.update(
        initial_parent_sha256="seed",
        initial_assessment=result("seed", "base", 10, 10),
        portfolio_revision=portfolio.REVISION,
        promotion={
            "guards": [],
            "inherit_guards_from": [],
            "require_intervention": True,
            "frontier": ["resolved", "seconds"],
        },
    )
    events = [{"stage_sha256": "root", "parent": {"config_sha256": "seed"}}]
    receipts = {
        name: dict(
            result(name, name, seconds, seconds),
            status="advance" if seen else "revise",
            intervention={"status": "observed" if seen else "unobserved"},
            promotion_acceptance="met" if seen else "not_met",
            spent_episodes=2,
            stage_sha256="root",
            card_path="path",
            card_sha256="sha",
        )
        for name, seconds, seen in [("inert", 1, False), ("active", 5, True)]
    }
    report = portfolio.describe(
        setup,
        events,
        receipts,
        {
            "open_slots": [],
            "remaining_trials": 3,
            "remaining_episodes": 6,
            "minimum_trial_episodes": 2,
            "best": {"config_sha256": "seed", "rank": None},
        },
    )
    assert report["measured_frontier"]["members"] == ["inert"]
    assert report["measured_frontier"]["expansion_members"] == ["active"]
    assert report["prepare"]["study"] == "active"
    assert "inert" not in report["repeat_impacts"]


def test_actual_intervention_requires_a_dispatched_change():
    from recipe_lab.evidence.intervention import activated
    from recipe_lab.search import objectives

    def recipe(threshold, model="large"):
        return {
            "signals": {
                "systemone": [{"name": "score", "question": {"type": "score"}}]
            },
            "decisions": [
                {
                    "name": "escalate",
                    "modelRefs": [{"model": model}],
                    "rules": {
                        "type": "systemone",
                        "name": "score",
                        "predicate": {"gte": threshold},
                    },
                }
            ],
        }

    def record(score, **extra):
        return (
            "body",
            {
                "decision": "escalate",
                "signal_values": {"systemone:score": score},
                "selected_model": "large",
                **extra,
            },
        )

    a, b = recipe(0.6), recipe(0.4)
    observed = [record(0.5)]
    assert activated(a, b, [], observed) == 1
    assert (
        activated(
            a,
            b,
            [],
            [
                record(0.8),
                record(0.5, selection_method="hold_decision"),
                record(0.5, decision="higher"),
            ],
        )
        == 0
    )
    assert activated(recipe(0.4, "small"), b, [], observed) == 1
    fallback = [record(0.5, decision="fallback", selected_model="small")]
    assert activated(b, a, observed, fallback) == 1
    assert activated(b, a, observed * 2, fallback) == 0
    for status in ("unknown", "unobserved"):
        verdict = objectives.development_result(
            {"origin": {"status": "met"}},
            staged=True,
            local={"immediate_parent": {"intervention": {"status": status}}},
        )
        assert verdict[::2] == ("revise", 0)


def test_effective_policy_and_held_transitions_need_matching_dispatches():
    from recipe_lab.evidence.intervention import activated

    lane = {
        "name": "work",
        "modelRefs": [{"model": "big", "reasoning_effort": "low"}, {"model": "small"}],
    }
    row = {"decision": "work", "selected_model": "big", "reasoning_effort": "low"}

    def hits(a, b, left, right):
        return activated(
            {"decisions": [a]}, {"decisions": [b]}, [("same", left)], [("same", right)]
        )

    high = dict(lane, modelRefs=[{"model": "big", "reasoning_effort": "high"}])
    assert hits(lane, high, row, dict(row, reasoning_effort="high")) == 1
    assert hits(lane, high, row, row) == 0
    plan = dict(lane, handoff={"to": "small"})
    held = dict(row, selection_method="hold_decision", ladder_move="hold")
    moved = dict(held, selected_model="small", ladder_move="handoff")
    assert hits(lane, plan, held, moved) == 1
    assert hits(lane, plan, row, dict(row, selected_model="small")) == 0
    assert hits(plan, lane, moved, held) == 1
    assert hits(plan, dict(plan, priority=1), held, moved) == 0
    other = dict(held, selected_model="small")
    assert hits(lane, plan, held, other) == 0
    back = dict(held, ladder_move="return")
    retry = dict(lane, handoff={"to": "small", "return_after_failures": 1})
    assert hits(plan, retry, other, back) == 1
    assert (
        hits(
            lane,
            high,
            dict(other, ladder_move="fresh"),
            dict(held, ladder_move="fresh"),
        )
        == 1
    )
    limited = dict(
        lane,
        plugins=[{"type": "request_params", "configuration": {"max_tokens_limit": 99}}],
    )
    assert (
        hits(
            lane,
            limited,
            dict(row, generation={"output_limit": 200}),
            dict(row, generation={"output_limit": 99}),
        )
        == 1
    )
    assert hits(lane, limited, row, row) == 0


def test_sensitive_step_reserves_confirmation_without_consuming_last_expansion():
    from recipe_lab.search import parent_comparison, stability
    from tests.test_baseline_objectives import episode
    from tests.test_stability import study

    setup = study()
    setup.update(initial_parent_sha256="seed", portfolio_revision=portfolio.REVISION)
    setup["promotion"] = parent_comparison.resolve(
        {"guards": [{"metric": "resolved"}], "require_stable": True}, setup["baselines"]
    )
    refs = [episode(10, t == "y", task=t) for t in ("x", "y")]
    setup["initial_assessment"] = {
        "sample": stability.sample(
            refs, {"ref": refs}, setup["baselines"], initial=True
        )
    }
    events = [{"stage_sha256": "root", "parent": {"config_sha256": "seed"}}]

    def trial(name):
        cells = [
            dict(r, strict=True, seconds=12, episode_sha256=name + r["task"])
            for r in refs
        ]
        return {
            "candidate_sha256": "edit",
            "status": "advance",
            "promotion_acceptance": "met",
            "spent_episodes": 2,
            "stage_sha256": "root",
            "card_path": "p",
            "card_sha256": "sha",
            "sample": stability.sample(
                cells,
                {"ref": refs},
                setup["baselines"],
                refs,
                promotion=setup["promotion"],
                parent_sha="seed",
            ),
        }

    closed = {"first": trial("a")}

    def describe(n):
        return portfolio.describe(
            setup,
            events,
            closed,
            {
                "open_slots": [],
                "remaining_trials": n,
                "remaining_episodes": 8,
                "minimum_trial_episodes": 2,
                "best": {"config_sha256": "seed", "rank": None},
            },
        )

    result = describe(2)
    assert result["comparisons"]["first"]["stable"] is False
    assert result["prepare"] is None
    assert result["confirmation"] == "first"
    assert describe(1)["confirmation"] is None
    assert describe(3)["confirmation"] is None
    closed["second"] = dict(trial("b"), confirmation_of="first")
    assert describe(1)["prepare"]["study"] == "second"
    assert describe(1)["confirmation"] is None
    closed["second"]["promotion_acceptance"] = "not_met"
    assert describe(1)["prepare"] is None


def test_direction_respects_remaining_budget_and_measured_quality():
    info = summary(3)["parent_search"]
    policy = {
        "stability": {"confirmation_trials": 1},
        "initial_parent_sha256": "old",
        "initial_assessment": {"sample": {"x": {"resolved": 0}}},
    }
    goal = {"shortfall": 2, "passed": 0}

    def direction(key):
        return portfolio.direction(policy, info, {"stage_sha256": key}, goal)

    assert direction("old") == "quality_anchor"
    info["available_trials"] = 2
    assert direction("old") == "balanced"
    assert direction("new") == "balanced"
    goal["passed"] = 1
    assert direction("new") == "reduce_cost"
    info["branches"]["new"]["trials"] += 1
    assert direction("new") == "balanced"
    goal["shortfall"] = 0
    assert direction("new") == "reduce_cost"
