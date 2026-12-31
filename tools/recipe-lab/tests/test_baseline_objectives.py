"""Contracts for declaring, verifying and scoring fixed policy controls."""

import json
from types import SimpleNamespace

import pytest
from recipe_lab.evidence import execution_usage
from recipe_lab.search import baselines, objectives


def episode(seconds=100, passed=True, repeat=1, task="task", usage=None):
    return {
        "task": task,
        "repeat": repeat,
        "strict": passed,
        "seconds": seconds,
        "controls_sha256": "controls",
        "usage": usage,
    }


def test_strong_requests_can_track_a_declared_group_without_collapsing_models():
    from recipe_lab.search import ranking

    def group(models):
        rule = {"metric": "strong_requests", "models": models}
        return objectives.objective(
            "usage", {"usage": {"guards": [], "improve_all": [rule]}}
        )

    def sample(models):
        raw = "\n".join(
            json.dumps(
                {"request_id": str(i), "response_headers": {"x-vsr-selected-model": m}}
            )
            for i, m in enumerate(models)
        )
        return [episode(usage=execution_usage.receipt(native=raw.encode()))]

    goal = group(["premium", "mid"])
    fb = objectives.assess(
        goal, sample(["premium", "mid"]), sample(["small", "mid"]), "premium"
    )
    assert fb["improve_all"][0]["gain"] == 1
    with pytest.raises(ValueError, match="distinct"):
        group(["mid", "mid"])
    with pytest.raises(ValueError, match="same models"):
        ranking.resolve(
            {}, {"a": {"objective": goal}, "b": {"objective": group(["mid"])}}
        )


def test_penalized_time_charges_frozen_deadlines_and_real_invalid_attempts():
    goal = objectives.objective(
        "delivery",
        {"delivery": {"guards": [], "improve_all": [{"metric": "penalized_seconds"}]}},
    )
    a = objectives.time_budget(
        {"case": {"author_agent_timeout_s": 80}, "timeout_seconds": 200}
    )
    b = objectives.time_budget({"timeout_seconds": 120})
    base = [{**episode(30), **a}, {**episode(119, False, task="other"), **b}]
    child = [base[0], {**base[1], "seconds": 1}]
    result = objectives.assess(goal, base, child, "strong")
    assert result["status"] == "not_met"
    assert result["improve_all"][0]["candidate"] == 150
    child[0] = {**child[0], "strict": False}
    child[1] = {**child[1], "strict": True}
    child.append(episode(7, None))
    result = objectives.assess(goal, base, child, "strong")
    assert result["improve_all"][0]["candidate"] == 88
    assert result["status"] == "met"
    for bad in (None, True, 0, 100, float("inf")):
        child[0]["timeout_seconds"] = bad
        assert (
            objectives.assess(goal, base, child, "strong")["status"]
            == "insufficient_evidence"
        )


def test_penalty_without_controls_requires_a_predeclared_fallback():
    rule = {"metric": "penalized_seconds"}
    definitions = {"time": {"guards": [], "improve_all": [rule]}}
    base, child = [episode(2, False)], [episode(20)]
    goal = objectives.objective("time", definitions)
    assert (
        objectives.assess(goal, base, child, "strong")["status"]
        == "insufficient_evidence"
    )
    rule["failure_seconds"] = 50
    goal = objectives.objective("time", definitions)
    assert objectives.assess(goal, base, child, "strong")["status"] == "met"
    for row in base + child:
        row.update(objectives.time_budget({"case": {"timeout_seconds": 30}}))
    score = objectives.assess(goal, base, child, "strong")
    assert score["improve_all"][0]["reference"] == 30


def test_guards_and_relative_improvement_use_the_frozen_units():
    goals = {
        "delivery": {
            "guards": [{"metric": "lost_passes"}],
            "improve_any": [
                {"metric": "resolved"},
                {
                    "metric": "joint_success_seconds",
                    "scale": "relative",
                    "min_improvement": 0.05,
                },
            ],
        }
    }
    goal = objectives.objective("delivery", goals)
    base = [episode()]
    assert objectives.assess(goal, base, [episode(95)], "strong")["status"] == "met"
    repeated = objectives.assess(goal, base, [episode(90)], "strong", same_policy=True)
    assert repeated["status"] == "not_met" and repeated["reason"] == "same_policy"
    assert (
        repeated["improve_any"][1]["gain"] == 10
        and repeated["improve_any"][1]["passed"]
    )
    assert objectives.assess(goal, base, [episode(96)], "strong")["status"] == "not_met"
    assert (
        objectives.assess(goal, base, [episode(9, passed=False)], "strong")["status"]
        == "not_met"
    )
    assert (
        objectives.assess(goal, base, [episode(task="different")], "strong")["status"]
        == "insufficient_evidence"
    )
    assert (
        objectives.assess(goal, base, [episode(), episode(repeat=2)], "strong")[
            "status"
        ]
        == "insufficient_evidence"
    )
    assert (
        objectives.acceptance({"a": {"status": "met"}, "b": {"status": "not_met"}})
        == "not_met"
    )
    assert (
        objectives.acceptance(
            {"a": {"status": "met"}, "b": {"status": "insufficient_evidence"}}
        )
        == "insufficient_evidence"
    )


def test_both_controls_require_lower_elapsed_time_and_direct_requires_fewer_calls():
    time = {"metric": "seconds"}
    calls = {"metric": "strong_requests", "min_improvement": 1}
    goals = {
        "parent": {"guards": [{"metric": "lost_passes"}], "improve_all": [time]},
        "direct": {"guards": [{"metric": "lost_passes"}], "improve_all": [time, calls]},
    }

    def run(seconds, models):
        raw = "\n".join(
            json.dumps(
                {
                    "request_id": str(i),
                    "response_headers": {"x-vsr-selected-model": model},
                }
            )
            for i, model in enumerate(models)
        )
        return episode(seconds, usage=execution_usage.receipt(native=raw.encode()))

    def compare(candidate):
        return {
            key: objectives.assess(
                objectives.objective(key, goals), [ref], candidate, "strong"
            )
            for key, ref in (
                ("parent", run(100, ["strong"])),
                ("direct", run(90, ["strong", "strong"])),
            )
        }

    for seconds in (93, 90):
        feedback = compare([run(seconds, ["strong"])])
        assert feedback["parent"]["status"] == "met"
        assert [r["passed"] for r in feedback["direct"]["improve_all"]] == [False, True]
        assert objectives.acceptance(feedback) == "not_met"
    assert objectives.acceptance(compare([run(89, ["strong"])])) == "met"
    assert objectives.acceptance(compare([run(89, ["strong", "strong"])])) == "not_met"
    assert objectives.acceptance(compare([episode(89)])) == "insufficient_evidence"
    assert (
        objectives.acceptance(
            compare([run(87, ["strong"]), {**run(4, ["fast"]), "strict": None}])
        )
        == "not_met"
    )
    assert (
        objectives.acceptance(compare([{**run(89, ["strong"]), "strict": False}]))
        == "not_met"
    )
    mixed = objectives.objective(
        "mixed",
        {
            "mixed": {
                **goals["direct"],
                "improve_any": [{"metric": "resolved"}, {"metric": "requests"}],
            }
        },
    )
    assert (
        objectives.assess(
            mixed,
            [run(90, ["strong", "strong"])],
            [run(89, ["strong", "fast"])],
            "strong",
        )["status"]
        == "not_met"
    )


def test_optional_cost_objective_includes_invalid_attempts_and_checks_currency():
    def receipt(cost, currency):
        native = b'{"request_id":"1","response_headers":{"x-vsr-replay-id":"r","x-vsr-selected-model":"strong"}}'
        replay = json.dumps(
            {
                "id": "r",
                "selected_model": "strong",
                "actual_cost": cost,
                "currency": currency,
                "cost_accounting": {"cost_source": "billed"},
            }
        ).encode()
        return execution_usage.receipt(native=native, replay=replay)

    goal = objectives.objective(
        "money",
        {
            "money": {
                "guards": [
                    {"metric": "seconds", "scale": "relative", "tolerance": 0.05}
                ],
                "improve_any": [{"metric": "amount", "currency": "EUR"}],
            }
        },
    )
    reference = [episode(usage=receipt(3, "EUR"))]
    candidate = [episode(usage=receipt(1, "EUR"))]
    assert objectives.assess(goal, reference, candidate, "strong")["status"] == "met"
    assert (
        objectives.assess(
            goal,
            reference,
            [*candidate, episode(3, passed=None, usage=receipt(3, "EUR"))],
            "strong",
        )["status"]
        == "not_met"
    )
    assert (
        objectives.assess(
            goal, reference, [episode(usage=receipt(1, "USD"))], "strong"
        )["status"]
        == "insufficient_evidence"
    )
    assert (
        objectives.assess(goal, reference, [episode()], "strong")["status"]
        == "insufficient_evidence"
    )


def test_direct_policy_validates_route_and_per_request_reasoning():
    source = {"kind": "direct_model", "model": "m", "use_reasoning": False}
    recipe = {
        "name": "single",
        "decisions": [{"algorithm": {"type": "static"}, "modelRefs": [{"model": "m"}]}],
    }
    doc = {
        "version": "v0.5",
        "entrypoints": [{"recipe": "single", "model_names": ["public"]}],
        "recipes": [recipe],
    }
    implicit = baselines.direct_settings(doc, "public", source)
    lane = recipe["decisions"][0]
    for rules in ({}, {"operator": "AND", "conditions": []}, {"operator": "aNd"}):
        lane["rules"] = rules
        assert baselines.direct_settings(doc, "public", source) == implicit
    for rules in (
        {"operator": "OR", "conditions": []},
        {"operator": "NOT", "conditions": []},
        {"type": "systemone", "name": "difficulty"},
        {
            "type": "systemone",
            "name": "difficulty",
            "operator": "AND",
            "conditions": [],
        },
        {
            "operator": "AND",
            "conditions": [{"type": "systemone", "name": "difficulty"}],
        },
        {"name": "difficulty"},
    ):
        lane["rules"] = rules
        with pytest.raises(ValueError, match="unconditional"):
            baselines.direct_settings(doc, "public", source)
    del lane["rules"]
    ref = recipe["decisions"][0]["modelRefs"][0]
    ref["use_reasoning"] = False
    assert baselines.direct_settings(doc, "public", source) == implicit
    with pytest.raises(ValueError, match="differs from deployment"):
        baselines.direct_settings(doc, "public", {**source, "use_reasoning": True})
    recipe["decisions"][0]["modelRefs"].append({"model": "another"})
    with pytest.raises(ValueError, match="multiple"):
        baselines.direct_settings(doc, "public", source)
    decoded = execution_usage.receipt(
        native=b'{"request_id":"q","response_headers":{"x-vsr-selected-model":"m","x-vsr-replay-id":"r"}}'
    )
    assert (
        baselines.direct_receipt(decoded, None, implicit)
        == "missing served reasoning evidence"
    )
    assert baselines.direct_receipt(
        decoded, b'{"id":"other","selected_model":"m","reasoning_mode":"off"}', implicit
    )
    assert baselines.direct_receipt(
        decoded, b'{"id":"r","selected_model":"m","reasoning_mode":"on"}', implicit
    )
    assert baselines.direct_receipt(
        decoded, b'{"id":"r","selected_model":"other","reasoning_mode":"off"}', implicit
    )
    assert (
        baselines.direct_receipt(
            decoded, b'{"id":"r","selected_model":"m","reasoning_mode":"off"}', implicit
        )
        is None
    )


@pytest.mark.parametrize(
    ("metric", "rule"),
    [
        ("new_metric", {}),
        ("amount", {}),
        ("resolved", {"tolerance": True}),
        ("seconds", {"scale": "arbitrary"}),
        ("seconds", {"failure_seconds": 2}),
        ("penalized_seconds", {"failure_seconds": True}),
        ("penalized_seconds", {"failure_seconds": 0}),
        ("penalized_seconds", {"failure_seconds": float("nan")}),
    ],
)
def test_unknown_or_ambiguous_objectives_rejected(metric, rule):
    with pytest.raises(ValueError):
        objectives.objective(
            "custom",
            {
                "custom": {
                    "guards": [{"metric": metric, **rule}],
                    "improve_any": [{"metric": "resolved"}],
                }
            },
        )


@pytest.mark.parametrize(
    "declaration",
    [
        [],
        [{"id": "a", "source": {"kind": "missing"}, "objective": "x"}],
        [{"id": "tree_guided", "source": {"kind": "initial_parent"}, "objective": "x"}],
    ],
)
def test_invalid_baseline_lists_rejected(declaration):
    with pytest.raises(ValueError):
        baselines.resolve(
            SimpleNamespace(),
            {"baselines": declaration},
            {},
            ["tree_guided"],
            set(),
            set(),
        )


def test_resource_only_goal_drives_reward_and_order_when_time_is_tied():
    def rows(models):
        raw = "\n".join(
            json.dumps(
                {
                    "request_id": str(i),
                    "response_headers": {"x-vsr-selected-model": model},
                }
            )
            for i, model in enumerate(models)
        )
        return [episode(usage=execution_usage.receipt(native=raw.encode()))]

    goal = objectives.objective(
        "preserve_quality_reduce_strong_usage", objectives.BUILTINS
    )
    base = rows(["strong"] * 4)
    candidate = rows(["strong", "fast"] * 2)
    feedback = {"reference": objectives.assess(goal, base, candidate, "strong")}
    status, _, reward = objectives.development_result(feedback, staged=True, local=None)
    assert status == "advance" and reward == 0.5
    assert objectives.rank(candidate, feedback) == [-2, 1, -100]


def test_cohort_charges_failed_attempts_and_rejects_ambiguous_evidence():
    goals = {
        "total": {
            "guards": [{"metric": "resolved"}],
            "improve_all": [{"metric": "seconds"}],
        }
    }
    goal = objectives.objective("total", goals)
    base = [episode(50), episode(150, False, task="second")]
    for passed, failed, expected in ((60, 20, "advance"), (40, 180, "revise")):
        child = [episode(passed), episode(failed, False, task="second")]
        feedback = {"parent": objectives.assess(goal, base, child, "strong")}
        assert (
            objectives.development_result(feedback, staged=False, local=None)[0]
            == expected
        )
    assert (
        objectives.assess(goal, base, child + child, "strong")["status"]
        == "insufficient_evidence"
    )
    with pytest.raises(ValueError, match="no relative reference"):
        objectives.objective(
            "bad",
            {
                "bad": dict(
                    goals["total"],
                    guards=[{"metric": "lost_passes", "scale": "relative"}],
                )
            },
        )


def test_shortfall_counts_net_tasks_across_multiple_controls():
    guard = {
        "metric": "resolved",
        "reference": 8,
        "gain": -4,
        "passed": False,
        "tolerance": 0.25,
        "scale": "relative",
    }
    feedback = {
        "control": {"paired_cells": 10, "guards": [guard]},
        "other": {"paired_cells": 10, "guards": [dict(guard, gain=-3)]},
    }
    assert baselines._shortfall(feedback, 10) == {"resolved": 2}
    assert baselines._shortfall(feedback, 9) is None
    guard["passed"] = None
    assert baselines._shortfall(feedback, 10) is None
