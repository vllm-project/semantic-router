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


def test_fixed_usage_improvement_does_not_become_a_parent_constraint():
    setup = study()
    setup["ranking"] = {
        "priorities": ["resolved", "seconds", "strong_requests"],
        "time_tolerance_seconds": 0,
    }
    setup["baselines"]["ref"]["source"] = {"kind": "initial_parent"}
    setup["baselines"]["control"] = {
        "source": {"kind": "provider_endpoint"},
        "strong_model": "large",
        "objective": objectives.objective(
            "cost",
            {
                "cost": {
                    "guards": [{"metric": "resolved"}],
                    "improve_all": [{"metric": "strong_requests"}],
                }
            },
        ),
    }

    def run(seconds, count):
        data = "\n".join(
            json.dumps(
                {
                    "request_id": str(i),
                    "response_headers": {"x-vsr-selected-model": "large"},
                }
            )
            for i in range(count)
        )
        return [episode(seconds, usage=execution_usage.receipt(native=data.encode()))]

    fixed = {"control": {"status": "not_met", "guards": [{"passed": True}]}}
    local = parent_comparison.local_feedback(setup, run(10, 1), run(7, 2), fixed)
    assert local["immediate_parent"]["relation"] == "better"
    verdict = objectives.development_result(fixed, staged=True, local=local)
    assert verdict[0] == "advance" and verdict[2] == 0
    fixed["control"]["guards"][0]["passed"] = False
    blocked = parent_comparison.local_feedback(setup, run(10, 1), run(7, 2), fixed)
    assert objectives.development_result(fixed, staged=True, local=blocked)[0] == "drop"
    fixed["control"]["guards"][0]["passed"] = True
    assert (
        objectives.acceptance(
            parent_comparison.local_feedback(setup, run(10, 1), run(10, 2), fixed)
        )
        == "not_met"
    )
    assert (
        objectives.acceptance(
            parent_comparison.local_feedback(setup, run(10, 1), [episode(7)], fixed)
        )
        == "insufficient_evidence"
    )


def test_promotion_guards_and_costs_apply_only_when_declared():
    setup = study()
    setup["baselines"]["ref"]["source"] = {"kind": "initial_parent"}
    fixed = {"ref": {"status": "not_met", "guards": [{"passed": False}]}}

    def decision(metric, inherit=(), tolerance=0, seconds=12):
        setup["promotion"] = parent_comparison.resolve(
            {
                "guards": [{"metric": metric, "tolerance": tolerance}],
                "inherit_guards_from": list(inherit),
            },
            setup["baselines"],
        )
        local = parent_comparison.local_feedback(
            setup, [episode(10, False)], [episode(seconds)], fixed
        )
        return objectives.development_result(fixed, staged=True, local=local)[::2]

    assert decision("resolved") == ("advance", 0)
    assert decision("resolved", ["ref"]) == ("drop", -1)
    assert decision("seconds") == ("drop", -1)
    assert decision("seconds", tolerance=2) == ("advance", 0)
    assert decision("strong_requests") == ("defer", None)
    for bad in (["missing"], ["ref", "ref"]):
        with pytest.raises(ValueError, match="distinct declared baselines"):
            decision("resolved", bad)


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


def test_absolute_submission_floor_and_conditional_costs_use_paired_totals():
    setup = study()
    ref = setup["baselines"]["ref"]
    ref["source"] = {"kind": "initial_parent"}
    ref["objective"]["guards"].append({"metric": "submitted", "tolerance": 0})
    setup["ranking"]["priorities"].insert(1, "submitted")
    spec = {
        "guards": [{"metric": "resolved"}],
        "inherit_guards_from": ["ref"],
        "cost_guards": [{"metric": "seconds", "scale": "relative", "tolerance": 0.1}],
    }
    policy = setup["promotion"] = parent_comparison.resolve(spec, setup["baselines"])

    def cases(first, second, seconds):
        return [
            dict(episode(seconds, v == 2, task=t), submitted=v > 0, episode_sha256=t)
            for t, v in zip(("x", "y"), (first, second), strict=True)
        ]

    origin = cases(1, 0, 10)
    extra = cases(1, 1, 20)

    def evaluate(parent, child):
        fixed = {"ref": objectives.assess(ref["objective"], origin, child, "large")}
        local = parent_comparison.local_feedback(setup, parent, child, fixed)[
            "immediate_parent"
        ]
        sample = stability.sample(
            child,
            {"ref": origin},
            setup["baselines"],
            parent,
            promotion=policy,
            parent_sha="seed",
        )
        status = parent_comparison._promotion_status(
            setup, "seed", [[v] for v in sample.values()]
        )
        assert status == local["guard_status"]
        return local["status"], local["cost_guards_applied"]

    assert evaluate(origin, extra) == ("not_met", True)
    assert evaluate(origin, cases(1, 1, 11)) == ("met", True)
    assert evaluate(extra, cases(2, 0, 23)) == ("met", False)
    assert evaluate(extra, cases(0, 0, 1)) == ("not_met", True)
    # The only solved task suppresses the conditional cost guard. Without
    # it, submissions alone win the ranking but at an inadmissible cost.
    setup.update(
        initial_parent_sha256="seed",
        initial_assessment={
            "sample": stability.sample(
                origin, {"ref": origin}, setup["baselines"], initial=True
            )
        },
    )
    policy["require_stable"] = True
    sample = stability.sample(
        cases(2, 1, 20),
        {"ref": origin},
        setup["baselines"],
        origin,
        promotion=policy,
        parent_sha="seed",
    )
    report = comparison(
        setup, {"second": {"sample": sample, "candidate_sha256": "edit"}}, "seed"
    )
    assert set(report["omissions"].values()) == {"better"}
    assert report["guard_omissions"] == ["x"]
    assert not report["stable"]
    for bad in ([], [{"metric": "submitted"}], [{"metric": "resolved"}]):
        with pytest.raises(ValueError, match="cost_guards"):
            parent_comparison.resolve({**spec, "cost_guards": bad}, setup["baselines"])
