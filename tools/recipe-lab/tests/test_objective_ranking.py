"""One selection contract for the seed, all trials and the frozen winner."""

import itertools

import pytest

from recipe_lab.search import objectives, ranking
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
