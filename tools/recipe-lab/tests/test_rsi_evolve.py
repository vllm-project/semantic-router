"""Tests for the RSI self-evolution algorithms, gates and the simulation harness."""

from __future__ import annotations

import random

import pytest

from recipe_lab.rsi.docdiff import diff_sites
from recipe_lab.rsi.docpath import get_path, parse_path, set_path
from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.evolve.bayesopt import BayesOpt1D
from recipe_lab.rsi.evolve.engine import (
    EvolutionEngine,
    Scored,
    dominates,
    non_dominated_sort,
)
from recipe_lab.rsi.evolve.ladder import BayesianLadderProposer, posterior_deltas
from recipe_lab.rsi.evolve.stats import non_inferiority, paired_diff_ci
from recipe_lab.rsi.models import (
    AutonomyMode,
    Candidate,
    CandidateSite,
    CaseResult,
    InventorySnapshot,
    IntentSpec,
    ResolvedGoal,
    Version,
)
from recipe_lab.rsi.mutate import apply_sites
from recipe_lab.rsi.orchestrator import CircuitBreaker
from recipe_lab.rsi.sim.backend import SimReplayBackend
from recipe_lab.rsi.sim.experiment import ARMS, run_trial, static_doc, summarize_trials
from recipe_lab.rsi.sim.world import SimWorld
from recipe_lab.rsi.validate import CandidateValidator


def _goal(**kw) -> ResolvedGoal:
    g = ResolvedGoal(
        intent_name="t",
        profile=kw.pop("profile", "quality_then_cost"),
        autonomy=AutonomyMode.AUTO,
        constraints={},
        objectives={},
        inventory_digest="x",
        **kw,
    )
    g.compute_digest()
    return g


def _version(doc) -> Version:
    return Version(
        id="ver_t",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="d",
        resolved_goal_digest="g",
        document=doc,
    )


def _cand(doc, base_doc) -> Candidate:
    return Candidate(
        id="cand_t",
        parent_version="ver_t",
        proposer="t",
        change_summary="t",
        sites=diff_sites(base_doc, doc),
        document=doc,
    )


def _intent(**long_loop) -> IntentSpec:
    return IntentSpec.from_mapping({"spec": {"long_loop": long_loop}})


# ---------------------------------------------------------------- docpath / diff


def test_docpath_selectors_with_dots_and_slashes():
    doc = {
        "recipes": [
            {"name": "r.v2", "decisions": [{"name": "qwen2.5/7b", "x": {"y": 1}}]}
        ]
    }
    path = "recipes[name=r.v2].decisions[name=qwen2.5/7b].x.y"
    assert parse_path(path)[-1] == ("y", None)
    assert get_path(doc, path) == 1
    set_path(doc, path, 5)
    assert get_path(doc, path) == 5
    with pytest.raises(KeyError):
        set_path(doc, "recipes[name=missing].decisions", [])


def test_apply_sites_generic_and_legacy_paths():
    doc = static_doc(["a", "b"])
    out = apply_sites(
        doc,
        [
            CandidateSite(
                "recipes[name=rsi_bootstrap].decisions[name=default].modelRefs",
                ["a", "b"],
                ["a"],
            ),
            CandidateSite(
                "recipes[name=rsi_bootstrap].decisions[name=default].selection.margin",
                0.0,
                0.2,
            ),
        ],
    )
    d = R.decisions(out)[0]
    assert R.model_names(d) == ["a"]
    assert d["selection"]["margin"] == 0.2
    assert R.model_names(R.decisions(doc)[0]) == ["a", "b"]  # input untouched


def test_diff_sites_leaf_and_structural():
    a = static_doc(["a", "b"])
    b = static_doc(["a"], 0.1)
    paths = {s.path for s in diff_sites(a, b)}
    assert any(p.endswith("modelRefs") for p in paths)
    assert any(p.endswith("selection.margin") for p in paths)
    c = static_doc(["a", "b"])
    c["recipes"][0]["decisions"].insert(
        0, {"name": "code", "modelRefs": [{"model": "a"}]}
    )
    sites = diff_sites(a, c)
    assert sites == [
        CandidateSite(
            "recipes[name=rsi_bootstrap].decisions", ["default"], ["code", "default"]
        )
    ]


# ---------------------------------------------------------------- statistics


def test_noninferiority_three_states():
    rng = random.Random(0)
    same = [rng.choice([-1.0, 0.0, 1.0]) * 0.2 for _ in range(2000)]
    assert non_inferiority(same, 0.05, rng=rng)[0] == "PASS"
    worse = [d - 0.1 for d in same]
    assert non_inferiority(worse, 0.05, rng=rng)[0] == "FAIL"
    assert non_inferiority(same[:10], 0.05, rng=rng)[0] == "INCONCLUSIVE"  # too few
    edge = [d - 0.05 for d in same]
    assert non_inferiority(edge, 0.05, rng=rng)[0] == "INCONCLUSIVE"


def test_paired_diff_ci_bootstrap_and_normal_agree():
    rng = random.Random(1)
    xs = [rng.gauss(0.02, 0.3) for _ in range(400)]
    a = paired_diff_ci(xs, method="normal")
    b = paired_diff_ci(xs, method="bootstrap", rng=random.Random(2))
    assert abs(a.lo - b.lo) < 0.02 and abs(a.hi - b.hi) < 0.02
    assert a.lo < a.mean < a.hi


# ---------------------------------------------------------------- bayesopt


def test_bayesopt_finds_noisy_optimum():
    rng = random.Random(3)
    noise = random.Random(4)

    def f(x):
        return -((x - 0.23) ** 2) + noise.gauss(0, 0.002)

    res = BayesOpt1D(-1.0, 1.0, rng=rng, n_init=4, n_iter=10).optimize(f, seeds=[0.0])
    assert abs(res.best_x - 0.23) < 0.15
    assert len(res.history) == 14


# ---------------------------------------------------------------- engine


def test_pareto_sort_and_dominance():
    a = Scored("a", "a", (1.0, 1.0))
    b = Scored("b", "b", (2.0, 2.0))
    c = Scored("c", "c", (3.0, 0.5))
    bad = Scored("bad", "bad", (9.0, 9.0), feasible=False)
    assert dominates(b, a) and not dominates(a, b)
    assert dominates(a, bad)  # feasibility dominates
    fronts = non_dominated_sort([a, b, c])
    assert {s.key for s in fronts[0]} == {"b", "c"}
    assert [s.key for s in fronts[1]] == ["a"]


def test_engine_improves_toy_biobjective():
    # genome = x in [0,1]; maximize (x, 1-x) -> whole range is the front; but
    # infeasible below 0.2. Engine must return only feasible, non-dominated points.
    def mutate(x, rng):
        return min(1.0, max(0.0, x + rng.gauss(0, 0.2))), "gauss"

    def evaluate(x):
        return (x, 1 - x), x >= 0.2

    eng = EvolutionEngine(
        mutate=mutate,
        evaluate=evaluate,
        key=lambda x: f"{x:.6f}",
        rng=random.Random(0),
        pop_size=6,
        offspring=6,
        generations=6,
    )
    res = eng.run([0.5])
    assert res.front and all(s.feasible for s in res.front)
    spread = max(s.genome for s in res.front) - min(s.genome for s in res.front)
    assert spread > 0.2
    assert res.evaluations == len(res.archive)


# ---------------------------------------------------------------- validator


def test_validator_enforces_redlines_and_schema():
    base = static_doc(["a", "b"])
    intent = IntentSpec.from_mapping(
        {
            "spec": {
                "redlines": {
                    "never_route": ["b"],
                    "never_change": [
                        "recipes[name=rsi_bootstrap].decisions[name=default].selection"
                    ],
                }
            }
        }
    )
    v = CandidateValidator()
    ok, why = v.validate(_cand(static_doc(["a", "b"]), base), intent)
    assert not ok and "never_route" in why
    ok, why = v.validate(_cand(static_doc(["a"], 0.3), base), intent)
    assert not ok and "never_change" in why
    ok, _ = v.validate(_cand(static_doc(["a"]), base), intent)
    assert ok
    empty = static_doc(["a"])
    empty["recipes"][0]["decisions"][0]["modelRefs"] = []
    ok, why = v.validate(_cand(empty, base), intent)
    assert not ok and "empty modelRefs" in why


# ---------------------------------------------------------------- circuit breaker


def test_circuit_breaker_half_opens_after_cooldown():
    cb = CircuitBreaker(threshold=2, cooldown_runs=2)
    cb.record_rollback()
    cb.record_rollback()
    assert cb.open
    assert [cb.allow(), cb.allow()] == [False, False]
    assert cb.allow() is True  # half-open trial
    cb.record_rollback()  # trial fails -> re-opens at once
    assert cb.open
    cb.reset_success()
    assert cb.allow() and not cb.open


# ---------------------------------------------------------------- evaluator gates


@pytest.fixture()
def world_backend():
    w = SimWorld()
    b = SimReplayBackend(w, seed=0)
    b.advance_window()
    return w, b


def _flat(world):
    return static_doc([m.name for m in sorted(world.models, key=lambda m: m.cost)])


def test_evaluator_rejects_clearly_worse_and_no_gain(world_backend):
    world, backend = world_backend
    ev = StatisticalReplayEvaluator(backend, seed=0)
    base_doc = _flat(world)
    base = _version(base_doc)
    goal = _goal()
    # identical recipe: non-inferior but no gain -> INCONCLUSIVE, never PASS
    same = ev.evaluate(_cand(base_doc, base_doc), ["validate", "replay"], base, goal)
    assert same[0].result.value == "PASS" and same[1].result.value == "INCONCLUSIVE"
    # only the tiny model: much cheaper, much worse -> FAIL
    bad = ev.evaluate(
        _cand(static_doc(["m/tiny"]), base_doc),
        ["validate", "replay", "shadow"],
        base,
        goal,
    )
    assert [v.result.value for v in bad] == ["PASS", "FAIL"]  # early stop after FAIL


def test_evaluator_passes_real_improvement(world_backend):
    world, backend = world_backend
    ev = StatisticalReplayEvaluator(backend, seed=0)
    base_doc = static_doc(["m/xl"])  # expensive, high quality
    # same quality target but cheaper: large + xl with conservative margin
    better = static_doc(["m/large", "m/xl"], -0.05)
    goal = _goal(non_inferior_delta=0.05)
    out = ev.evaluate(
        _cand(better, base_doc), ["validate", "replay"], _version(base_doc), goal
    )
    assert out[1].metrics["cost_gain"] > 0
    assert out[1].result.value in {"PASS", "INCONCLUSIVE"}


def test_recovery_mode_rewards_quality_not_cost(world_backend):
    world, backend = world_backend
    ev = StatisticalReplayEvaluator(backend, seed=0)
    weak = static_doc(["m/tiny", "m/small"])
    strong = static_doc(["m/tiny", "m/small", "m/xl"], -0.1)
    goal = _goal(min_quality=0.99)  # floor far above current -> recovery
    out = ev.evaluate(_cand(strong, weak), ["replay"], _version(weak), goal)
    assert out[0].metrics["dq"] > 0
    assert out[0].result.value == "PASS"  # quality gain counts even though cost rose


# ---------------------------------------------------------------- proposers


def test_posterior_deltas_are_paired_and_shrink_with_n():
    base = [CaseResult(f"c{i}", float(i % 2), 1.0) for i in range(400)]
    same = list(base)
    d = posterior_deltas(base, same, random.Random(0), 50)
    assert all(abs(q) < 1e-9 and abs(c) < 1e-9 for q, c in d)
    cheaper = [CaseResult(r.case_id, r.correct, 0.5) for r in base]
    d = posterior_deltas(base, cheaper, random.Random(0), 50)
    assert all(abs(c + 0.5) < 1e-9 for _, c in d)


def test_ladder_proposes_onboarded_model(world_backend):
    world, backend = world_backend
    world.onboard("m/new")
    names = [m.name for m in sorted(world.models, key=lambda m: m.cost)]
    old = [n for n in names if n != "m/new"]
    version = _version(static_doc(old))
    inv = InventorySnapshot(models=names, cost_order=names)
    prop = BayesianLadderProposer(backend, rng=random.Random(0))
    cands = prop.propose([], version, _goal(), inv, _intent())
    assert cands, "an obviously useful new model should be proposed"
    assert any(
        "add m/new" in c.change_summary or "swap" in c.change_summary for c in cands
    )


# ---------------------------------------------------------------- end to end


def test_closed_loop_beats_baselines_without_harm():
    """Small deterministic end-to-end check; the full study lives in `rsi sim`."""
    trials = [
        run_trial(("stationary", a.name, s, 8))
        for s in range(2)
        for a in ARMS
        if a.name in {"A1_static_flat", "A2_pr_as_is", "A6_plus_evolve"}
    ]
    arms = summarize_trials(trials)["stationary"]
    full = arms["A6_plus_evolve"]
    assert full["harmful_per_run"] == 0
    assert full["cost_saving_vs_flat"][0] > 0.05
    assert full["quality_ok_rate"] == 1.0
    # shipping on pass-through verdicts is unsafe: this is why the gate exists
    assert arms["A2_pr_as_is"]["harmful_per_run"] > full["harmful_per_run"]
