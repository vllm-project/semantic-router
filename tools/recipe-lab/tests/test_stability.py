"""Task-balanced scoring and selective confirmation."""

import pytest
from recipe_lab.search import objectives, parent_comparison, stability


def study():
    goal = objectives.objective(
        "time",
        {
            "time": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds"}],
            }
        },
    )
    return {
        "development_controls": {"x": "1", "y": "2"},
        "baselines": {
            "ref": {
                "objective": goal,
                "policy_sha256": "origin",
                "strong_model": "large",
            }
        },
        "stability": {"history": [], "confirmation_trials": 1},
        "ranking": {"priorities": ["resolved", "seconds"], "time_tolerance_seconds": 0},
    }


def result(config, name, x, y, passed=True):
    rows = [
        {"task": t, "strict": True, "repeat": 1, "controls_sha256": t, "seconds": 20}
        for t in ("x", "y")
    ]
    attempts = [
        {
            **r,
            "strict": passed or r["task"] == "y",
            "seconds": sec,
            "episode_sha256": name + r["task"],
        }
        for r, sec in zip(rows, (x, y), strict=True)
    ]
    return {
        "candidate_sha256": config,
        "rank": [2, -x - y] if passed else None,
        "sample": stability.sample(attempts, {"ref": rows}, study()["baselines"]),
    }


def select(enrollment, closed):
    return stability.selection(
        enrollment,
        closed,
        [
            {"config_sha256": r["candidate_sha256"], "study": name, "rank": r["rank"]}
            for name, r in closed.items()
            if r["rank"] is not None
        ],
    )


def test_omissions_and_confirmation_obey_budget_and_ignore_stable_wins():
    setup = study()
    closed = {"first": result("a", "one", 1, 12), "second": result("b", "two", 10, 4)}
    winner, report = select(setup, closed)
    assert report["wins"] == {"a": 1, "b": 1}
    summary = {"best": winner, "stability": report, "remaining_trials": 2}
    assert stability.confirmation(setup, summary, closed) is None
    summary["remaining_trials"] = 1
    assert stability.confirmation(setup, summary, closed) == "first"
    setup["stability"]["history"] = [result("a", "again", 2, 11)]
    winner, report = select(setup, closed)
    assert winner["rank"] == [2, -13]
    summary.update(best=winner, stability=report)
    assert stability.confirmation(setup, summary, closed) == "second"
    setup["stability"]["confirmation_trials"] = 0
    assert stability.confirmation(setup, summary, closed) is None
    setup = study()
    closed["first"] = result("a", "one", 1, 1)
    winner, report = select(setup, closed)
    summary.update(best=winner, stability=report)
    assert stability.confirmation(setup, summary, closed) is None


def test_failed_replication_counts_and_history_alone_cannot_win():
    setup = study()
    closed = {"first": result("a", "one", 2, 2), "second": result("b", "two", 8, 9)}
    setup["stability"]["history"] = [
        result("a", "lost", 1, 1, False),
        result("c", "old", 1, 1),
    ]
    winner, report = select(setup, closed)
    assert winner["config_sha256"] == "b"
    assert report["policies"]["a"] == {
        "observations": 2,
        "flipped_tasks": ["x"],
        "rank": None,
    }
    assert "c" not in report["policies"]
    setup["stability"]["history"].append(closed["first"])
    with pytest.raises(ValueError, match="reused stability episode"):
        select(setup, closed)


@pytest.mark.parametrize("cap", [-1, True, 2])
def test_confirmations_must_leave_exploration_capacity(cap):
    with pytest.raises(ValueError, match="exploration slot"):
        stability.resolve(None, {"stability": {"confirmation_trials": cap}}, {}, 2, {})


def test_reserved_challenger_needs_a_supported_change_and_a_current_trial():
    setup = study()
    setup["stability"]["history"] = [result("a", "fast", 10, 10)]
    closed = {"current": result("a", "slow", 35, 35)}
    groups = stability.observations(setup, closed)["a"]
    initial = {"config_sha256": "origin", "rank": None}
    comparison = {
        "candidate_sha256": "a",
        "protected_losses": [],
        "qualified": False,
        "relation": "worse",
        "parent_rank": [2, -38],
    }

    def impact(expand=False):
        return parent_comparison.repeat_impact(
            setup, comparison, groups, initial, can_expand=expand
        )

    assert impact() == {"observations": 2, "changes": ["qualification", "winner"]}
    assert "parent" in impact(True)["changes"]
    assert len(groups["x"]) == 2
    summary = {"best": initial, "remaining_trials": 1}
    assert stability.confirmation(setup, summary, closed) is None
    assert (
        stability.confirmation(setup, summary, closed, impacts={"current": impact()})
        == "current"
    )
    initial["rank"] = [2, -30]
    assert impact()["changes"] == ["qualification"]
    assert (
        stability.confirmation(setup, summary, closed, impacts={"current": impact()})
        is None
    )
    comparison["protected_losses"] = ["x"]
    assert impact(True)["changes"] == []
    comparison["protected_losses"] = []
    # A perfect new result cannot erase a prior loss against a perfect baseline.
    closed["current"] = result("a", "bad", 1, 1, False)
    groups = stability.observations(setup, closed)["a"]
    assert impact()["changes"] == []
