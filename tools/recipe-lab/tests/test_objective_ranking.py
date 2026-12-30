"""One selection contract for the seed, all trials and the frozen winner."""

import itertools

import pytest
from recipe_lab.core.loop_evidence import submission_fields
from recipe_lab.eval.improver_eval import submission_receipt
from recipe_lab.search import (
    baselines,
    objectives,
    parent_comparison,
    ranking,
    search_tree,
    stability,
)
from tests.test_baseline_objectives import episode


def policy(*priorities, tolerance=0):
    return {"priorities": list(priorities), "time_tolerance_seconds": tolerance}


def goals():
    return {
        "initial": {
            "objective": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "penalized_seconds", "failure_seconds": 30}],
            }
        },
        "other": {
            "objective": {"guards": [], "improve_all": [{"metric": "strong_requests"}]}
        },
    }


def test_declared_order_controls_rank_even_if_metric_is_only_a_guard():
    metrics = goals()
    assert ranking.resolve({}, metrics) == policy(
        "resolved", "penalized_seconds", "strong_requests"
    )
    assert ranking.resolve({}, {"other": metrics["other"]}) is None
    order = policy("strong_requests", "resolved", "penalized_seconds")
    assert ranking.resolve({"ranking": order}, metrics) == order
    values = {"resolved": 1, "penalized_seconds": 41, "strong_requests": 3}
    for goal in metrics.values():
        for rule in objectives.rules(goal["objective"]):
            rule["candidate"] = values[rule["metric"]]
    feedback = {k: v["objective"] for k, v in metrics.items()}
    attempts = [episode(11), episode(2, False, task="failed")]
    assert objectives.rank(attempts, feedback, order) == [-3, 1, -41]
    assert objectives.rank(attempts, feedback, ranking.resolve({}, metrics)) == [
        1,
        -41,
        -3,
    ]


@pytest.mark.parametrize(
    "spec",
    [
        None,
        {},
        policy(),
        policy("seconds"),
        policy("amount"),
        policy("lost_passes"),
        policy("joint_success_seconds"),
        policy("unknown"),
        policy("resolved", "resolved"),
        policy("penalized_seconds", tolerance=1),
        policy("penalized_seconds", "resolved", tolerance=-1),
        policy("penalized_seconds", "resolved", tolerance=True),
    ],
)
def test_reject_ambiguous_priorities(spec):
    with pytest.raises(ValueError):
        ranking.resolve({"ranking": spec}, goals())


def test_different_failure_charges_cannot_define_one_leaderboard():
    declared = goals()
    declared["other"]["objective"]["guards"].append(
        {"metric": "penalized_seconds", "failure_seconds": 300}
    )
    with pytest.raises(ValueError, match="one failure budget"):
        ranking.resolve({}, declared)


def test_time_tolerance_compares_with_fastest_in_quality_tier_without_chained_ties():
    contenders = [
        {"rank": [1, -5, -1]},
        {"rank": [2, -10, -4]},
        {"rank": [2, -12, -3]},
        {"rank": [2, -14, -2]},
    ]
    for items in itertools.permutations(contenders):
        for tolerance, expected in [(0, 1), (2, 2), (4, 3)]:
            order = policy(
                "resolved", "penalized_seconds", "strong_requests", tolerance=tolerance
            )
            assert ranking.choose(items, order) == contenders[expected]


def test_no_credit_for_earlier_failure_and_no_raw_time_leak_into_mde():
    goal = objectives.objective(
        "delivery",
        {
            "delivery": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [
                    {"metric": "seconds"},
                    {"metric": "penalized_seconds", "failure_seconds": 100},
                ],
            }
        },
    )
    order = policy("resolved", "penalized_seconds")
    first = [episode(20), episode(95, False, task="failed")]
    other = [episode(25), episode(90, False, task="failed")]

    def result(seconds, stopped, mde=None):
        child = [episode(seconds), episode(stopped, False, task="failed")]
        feedback = {
            "base": objectives.assess(goal, first, child, "strong"),
            "control": objectives.assess(goal, other, child, "strong"),
        }
        return objectives.development_result(
            feedback, staged=True, local=None, policy=order, mde_seconds=mde
        )

    assert result(20, 1)[0::2] == ("revise", 0.0)
    assert result(19, 1, 2)[0::2] == ("revise", None)
    status, _, credit = result(15, 1)
    assert status == "advance"
    assert credit == result(15, 95)[2] == pytest.approx(5 / 120)
    assert search_tree._reward({"objective_reward": credit}, {}) == credit


def test_credit_follows_the_frozen_primary_gain_and_local_progress_stays_unranked():
    def improvement(name, reference, gain):
        return {"metric": name, "passed": True, "gain": gain, "reference": reference}

    actual = {
        "base": {
            "status": "met",
            "guards": [improvement("resolved", 4, 0)],
            "improve_all": [
                improvement("penalized_seconds", 100, 10),
                improvement("strong_requests", 10, 5),
            ],
        }
    }
    for order, expected in [
        (policy("resolved", "penalized_seconds", "strong_requests"), 0.1),
        (policy("strong_requests", "resolved", "penalized_seconds"), 0.5),
    ]:
        assert (
            objectives.development_result(
                actual, staged=False, local=None, policy=order
            )[2]
            == expected
        )
        assert objectives.development_result(
            {"base": {"status": "not_met"}}, staged=True, local=actual, policy=order
        )[0::2] == ("advance", 0.0)


def test_submissions_distinguish_wrong_from_missing_across_repeats():
    spec = {
        "guards": [{"metric": "resolved"}, {"metric": "submitted"}],
        "improve_any": [{"metric": "seconds"}, {"metric": "submitted"}],
    }
    goal = objectives.objective("a", {"a": spec})
    controls = {
        "a": {
            "objective": goal,
            "strong_model": "strong",
            "source": {"kind": "initial_parent"},
            "policy_sha256": "p",
        }
    }
    order = ranking.resolve(
        {"ranking": policy("resolved", "submitted", "seconds")}, controls
    )
    enroll = {"ranking": order, "baselines": controls}
    missed = dict(episode(1, False), submitted=False)
    wrong = dict(episode(10, False), submitted=True)
    invalid = dict(missed, strict=None, submitted=True)
    comparison = objectives.assess(goal, [missed], [wrong, invalid], "strong")
    assert comparison["status"] == "met"
    assert comparison["guards"][1]["gain"] == 1
    feedback = {"a": comparison}
    assert objectives.rank([wrong, invalid], feedback, order) == [0, 1, -11]
    assert (
        objectives.development_result(feedback, staged=True, local=None, policy=order)[
            2
        ]
        == 1
    )
    assert (
        parent_comparison.local_feedback(enroll, [missed], [wrong], feedback)[
            "immediate_parent"
        ]["relation"]
        == "better"
    )
    assert objectives.assess(goal, [wrong], [missed], "strong")["status"] == "not_met"
    cells = [
        stability.sample([r], {"a": [missed]}, controls, initial=True)["task"]
        for r in (missed, wrong)
    ]
    assert stability.evaluate(enroll, "c", [cells]) == [0, 0.5, -5.5]
    by_time = policy("seconds", "submitted")
    assert objectives.rank([wrong, invalid], feedback, by_time) == [-11, 1]


def test_paired_submission_guard_and_missing_evidence():
    missed = dict(episode(5, False), submitted=False)
    wrong = dict(episode(6, False), submitted=True)

    def assess(metric, rows):
        spec = {"guards": [{"metric": metric}], "improve_all": [{"metric": "seconds"}]}
        goal = objectives.objective("g", {"g": spec})
        return objectives.assess(goal, [wrong, dict(missed, repeat=2)], rows, "strong")

    swap = [missed, dict(wrong, repeat=2, seconds=1)]
    assert assess("submitted", swap)["status"] == "met"
    assert assess("submitted", swap)["submission_changes"] == {
        "lost": 1,
        "recovered": 1,
    }
    assert assess("lost_submissions", swap)["status"] == "not_met"
    for evidence in (None, 1, "true"):
        unknown = dict(missed, submitted=evidence)
        assert "submission_changes" not in assess("submitted", [unknown, swap[-1]])
        assert (
            assess("submitted", [unknown, swap[-1]])["status"]
            == "insufficient_evidence"
        )
    assert (
        assess("submitted", [dict(missed, strict=True), swap[-1]])["status"]
        == "insufficient_evidence"
    )
    with pytest.raises(ValueError, match="paired guard"):
        objectives.objective(
            "g", {"g": {"guards": [], "improve_any": [{"metric": "lost_submissions"}]}}
        )


def test_submission_requires_audited_outcome():
    residual = {
        "correct": False,
        "grade_status": "not_run_residual_patch",
        "posthoc_grade": {"correct": True},
    }
    for status in ("not_run_no_submission", "not_run_residual_patch"):
        assert submission_fields(dict(residual, grade_status=status)) == {
            "submitted": False
        }
    assert submission_fields({"correct": False}) == {}
    row = {
        "cases": {
            "task": {
                "correct": False,
                "passed": 0,
                "total": 1,
                "failed": ["test"],
                "controls": {},
                "seconds": 5,
            }
        }
    }
    assert baselines.measurement_attempts(row)[0]["submitted"] is True
    assert submission_receipt({}, {}, False) == {}
    assert submission_receipt({"submitted": False}, {}, False) == {"submitted": False}
    with pytest.raises(ValueError, match="conflicting submission"):
        submission_receipt({"submitted": True}, {"submitted": False}, False)
    with pytest.raises(ValueError, match="conflicting submission"):
        submission_receipt({"submitted": False}, {}, True)
