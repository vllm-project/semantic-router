"""A qualifying candidate can still be worse than its immediate parent."""

import json
from types import SimpleNamespace

import pytest
from recipe_lab import loop
from recipe_lab.evidence import execution_usage
from recipe_lab.search import baselines, objectives, parent_comparison, stability
from tests.test_baseline_objectives import episode
from tests.test_stability import result, study


def comparison(setup, closed, parent="a"):
    return parent_comparison.compare(
        setup, closed, {"parent": {"config_sha256": parent}}, "second"
    )


def test_unqualified_seed_has_measured_rank_only_for_portfolio(monkeypatch):
    setup = study()
    setup["initial_parent_sha256"] = "origin"
    setup["baselines"]["ref"].update(
        source={"kind": "initial_parent"}, measurement="base"
    )
    row = {
        "split": "dev",
        "config_sha256": "origin",
        "evidence": {},
        "cases": {
            t: {"controls": {}, "seconds": 20, "correct": True} for t in ("x", "y")
        },
    }
    monkeypatch.setattr(loop, "verify", lambda row: None)
    ledger = SimpleNamespace(measure=lambda ident: row)
    controls = {
        r["task"]: r["controls_sha256"] for r in baselines.measurement_attempts(row)
    }
    args = (ledger, setup, dict.fromkeys(controls, "base"), controls)
    assert "sample" not in baselines.initial_assessment(*args)
    setup.update(parent_selection="portfolio", development_controls=controls)
    initial = baselines.initial_assessment(*args)
    assert initial["rank"] is None
    setup["initial_assessment"] = initial
    evidence = comparison(setup, {"second": result("b", "run", 8, 9)}, "origin")
    assert evidence["parent_rank"] == [2, -40]
    assert evidence["candidate_rank"] == [2, -17]
    assert evidence["stable"] and evidence["relation"] == "better"


def test_direct_comparison_uses_current_parent_and_rejected_repeat():
    setup = {**study(), "initial_parent_sha256": "origin"}
    closed = {"first": result("a", "one", 1, 12), "second": result("b", "two", 10, 4)}
    actual = comparison(setup, closed)
    assert actual["relation"] == "worse" and not actual["stable"]
    assert actual["omissions"] == {"x": "better", "y": "worse"}
    setup["stability"]["history"].append(result("a", "old", 1, 1, False))
    actual = comparison(setup, closed)
    assert actual["parent_rank"] == [1.5, -7.5]
    assert actual["relation"] == "better"
    closed.pop("first")
    assert comparison(setup, closed)["relation"] == "unknown"


def test_protected_regression_can_veto_an_aggregate_gain():
    setup = {**study(), "initial_parent_sha256": "origin"}
    parent = result("a", "one", 10, 10, False)
    child = result("b", "two", 2, 2, False)
    child["sample"]["x"], child["sample"]["y"] = (
        child["sample"]["y"],
        child["sample"]["x"],
    )
    child["sample"]["y"]["protected_loss"] = True
    closed = {"first": parent, "second": child}
    assert comparison(setup, closed)["relation"] == "better"
    setup["protected_tasks"] = ["y"]
    actual = comparison(setup, closed)
    assert actual["relation"] == "worse" and actual["protected_losses"] == ["y"]


@pytest.mark.parametrize(
    "calls,expected", [(1, "better"), (2, "worse"), (None, "unknown")]
)
def test_time_tolerance_needs_complete_usage(calls, expected):
    setup = {**study(), "initial_parent_sha256": "origin"}
    setup["ranking"] = {
        "priorities": ["penalized_seconds", "strong_requests"],
        "time_tolerance_seconds": 2,
    }
    setup["baselines"]["ref"]["objective"] = objectives.objective(
        "cost",
        {
            "cost": {
                "guards": [{"metric": "strong_requests"}],
                "improve_all": [{"metric": "penalized_seconds", "failure_seconds": 30}],
            }
        },
    )

    def run(key, n, seconds):
        raw = "\n".join(
            json.dumps(
                {
                    "request_id": str(i),
                    "response_headers": {"x-vsr-selected-model": "large"},
                }
            )
            for i in range(n or 0)
        )
        usage = execution_usage.receipt(native=raw.encode()) if n else None
        attempts = [
            {
                **episode(seconds, passed=t == "x", task=t, usage=usage),
                "episode_sha256": key + t,
            }
            for t in ("x", "y")
        ]
        return {
            "candidate_sha256": key,
            "sample": stability.sample(
                attempts,
                {"ref": [episode(20, task=t, usage=usage) for t in ("x", "y")]},
                setup["baselines"],
            ),
        }

    report = comparison(setup, {"first": run("a", 2, 8), "second": run("b", calls, 9)})
    assert report["parent_rank"] == [-38, -4]
    assert report["relation"] == expected
