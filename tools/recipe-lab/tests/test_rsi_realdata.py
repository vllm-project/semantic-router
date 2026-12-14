"""Real-data replay backend: interpreter semantics, pairing, drift knobs."""

from __future__ import annotations

import random

import pytest

np = pytest.importorskip("numpy")

from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.evolve.space_sae import SpaceSAEProposer
from recipe_lab.rsi.models import (
    AutonomyMode,
    InventorySnapshot,
    IntentSpec,
    ResolvedGoal,
    Version,
)
from recipe_lab.rsi.realdata.backend import (
    RouterBenchBackend,
    RouterBenchInventory,
    static_document,
    v0_document,
)
from recipe_lab.rsi.realdata.labels import DOMAINS
from recipe_lab.rsi.realdata.universe import Universe

MODELS = ["cheap", "mid", "strong"]


def make_universe(n: int = 3000, seed: int = 0) -> Universe:
    rng = np.random.default_rng(seed)
    dom = rng.integers(0, 2, n)  # 0 math, 1 code
    hard = rng.random(n)
    # cheap solves easy math; strong solves everything; mid solves code
    correct = np.zeros((n, 3), dtype=np.float32)
    correct[:, 0] = ((dom == 0) & (hard < 0.6)).astype(np.float32)
    correct[:, 1] = ((dom == 1) & (hard < 0.8)).astype(np.float32)
    correct[:, 2] = (hard < 0.9).astype(np.float32)
    cost = np.tile(np.array([1e-4, 5e-4, 4e-3]), (n, 1))
    p_dom = np.full((n, len(DOMAINS)), 0.0)
    p_dom[np.arange(n), dom] = 0.95
    p_dom[:, 2] = 0.05
    p_cx = np.zeros((n, 3))
    p_cx[np.arange(n), np.digitize(hard, [0.4, 0.7])] = 1.0
    p_ok = np.clip(correct + rng.normal(0, 0.2, correct.shape), 0, 1).astype(np.float32)
    fold = rng.integers(0, 5, n)
    return Universe(MODELS, correct, cost, dom, p_dom, p_cx, p_ok, fold)


@pytest.fixture()
def backend():
    return RouterBenchBackend(
        make_universe(), seed=1, n_calib=300, n_dev=500, n_live=300
    )


def _doc(decisions, signals=None):
    return {
        "recipes": [{"name": "r", "signals": signals or {}, "decisions": decisions}]
    }


def _dec(name, models, prio=0, rules=None, algo=None):
    d = {
        "name": name,
        "priority": prio,
        "modelRefs": [{"model": m} for m in models],
        "algorithm": algo or {"type": "static"},
    }
    if rules:
        d["rules"] = rules
    return d


def test_static_models_have_expected_cost(backend):
    c = summarize(backend.run(static_document("strong"), "dev"))["cost"]
    assert c == pytest.approx(4e-3)


def test_priority_and_rules_route_by_domain(backend):
    rule = lambda d: {"operator": "AND", "conditions": [{"type": "domain", "name": d}]}
    sig = {
        "domains": [
            {"name": "math", "labels": ["math"]},
            {"name": "code", "labels": ["computer science"]},
        ]
    }
    doc = _doc(
        [
            _dec("fallback", ["strong"]),
            _dec("m", ["cheap"], 10, rule("math")),
            _dec("c", ["mid"], 10, rule("code")),
        ],
        sig,
    )
    served = {r.model for r in backend.run(doc, "dev")}
    assert served == {"cheap", "mid"}
    # routing cheaper per domain is cheaper than all-strong at similar-or-better quality on its own domain
    assert summarize(backend.run(doc, "dev"))["cost"] < 4e-3 / 2


def test_not_operator(backend):
    sig = {"domains": [{"name": "math", "labels": ["math"]}]}
    rules = {"operator": "NOT", "conditions": [{"type": "domain", "name": "math"}]}
    doc = _doc([_dec("fallback", ["strong"]), _dec("notmath", ["mid"], 10, rules)], sig)
    res = backend.run(doc, "dev")
    assert all((r.model == "mid") == (r.group != "math") for r in res)


def test_multi_factor_weights_switch_model(backend):
    def doc(wq, wc):
        return _doc(
            [
                _dec(
                    "d",
                    MODELS,
                    algo={
                        "type": "multi_factor",
                        "multi_factor": {"weights": {"quality": wq, "cost": wc}},
                    },
                )
            ]
        )

    assert backend.run(doc(1.0, 0.0), "dev")[0].model == "strong"
    assert backend.run(doc(0.0, 1.0), "dev")[0].model == "cheap"


def test_escalate_pays_for_attempts_and_serves_last_tried(backend):
    algo = {
        "type": "escalate",
        "escalate": {"order": "cost", "accept": {"systemone": {"gte": 2.0}}},
    }
    res = backend.run(_doc([_dec("d", MODELS, algo=algo)]), "dev")
    assert {r.model for r in res} == {"strong"}  # nothing accepted early at 0.99
    assert summarize(res)["cost"] == pytest.approx(1e-4 + 5e-4 + 4e-3)


def test_unavailable_model_is_not_served(backend):
    backend.set_world(available=["cheap", "mid"])
    res = backend.run(static_document("strong"), "dev")
    assert "strong" not in {r.model for r in res}


def test_replay_pairs_by_case_id_and_is_deterministic(backend):
    a = backend.run(static_document("cheap"), "dev")
    b = backend.run(static_document("strong"), "dev")
    assert [r.case_id for r in a] == [r.case_id for r in b]
    assert [r.case_id for r in a] == [
        r.case_id for r in backend.run(static_document("cheap"), "dev")
    ]


def test_windows_resample_and_live_epochs_differ(backend):
    d0 = [r.case_id for r in backend.run(static_document("cheap"), "dev")]
    backend.advance_window()
    d1 = [r.case_id for r in backend.run(static_document("cheap"), "dev")]
    assert d0 != d1
    l0 = [r.case_id for r in backend.run(static_document("cheap"), "live", epoch=0)]
    l1 = [r.case_id for r in backend.run(static_document("cheap"), "live", epoch=1)]
    assert l0 != l1


def test_degradation_lowers_truth_quality_and_price_changes_cost(backend):
    doc = static_document("strong")
    q0, c0 = backend.truth(doc)["quality"], backend.truth(doc)["cost"]
    backend.set_world(degraded={"strong": 0.5})
    assert backend.truth(doc)["quality"] < q0 * 0.7
    backend.set_world(degraded={}, price={"strong": 0.5})
    assert backend.truth(doc)["cost"] == pytest.approx(c0 * 0.5)


def test_mix_shift_changes_truth_weighting(backend):
    doc = static_document("cheap")  # solves math only
    base = backend.truth(doc)["quality"]
    backend.set_world(mix={"math": 5.0})
    assert backend.truth(doc)["quality"] > base


def test_frozen_fold_disjoint_from_streams(backend):
    frozen = set(backend.uni.rows(4).tolist())
    for split in ("calib", "dev", "live"):
        ids = {
            int(r.case_id.rsplit("-", 1)[1])
            for r in backend.run(static_document("cheap"), split)
        }
        assert not (ids & frozen)


def test_oracle_dominates_every_static_recipe(backend):
    o = backend.truth_oracle()
    for m in MODELS:
        assert o["quality"] >= backend.truth(static_document(m))["quality"] - 1e-9


def test_space_sae_can_search_multi_factor_weights(backend, tmp_path):
    goal = ResolvedGoal(
        intent_name="t",
        profile="quality_then_cost",
        autonomy=AutonomyMode.AUTO,
        constraints={},
        objectives={},
        inventory_digest="x",
        min_quality=0.7,
    )
    goal.compute_digest()
    doc = v0_document(backend)
    doc["recipes"][0]["decisions"][0]["algorithm"]["multi_factor"]["weights"] = {
        "quality": 0.5,
        "cost": 0.5,
    }
    version = Version(
        id="v",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="d",
        resolved_goal_digest="g",
        document=doc,
    )
    inv = InventorySnapshot(models=MODELS, cost_order=MODELS)
    prop = SpaceSAEProposer(
        backend,
        default_space(enabled=["algorithm"]),
        rng=random.Random(0),
        state_path=tmp_path / "sae.json",
        max_evaluations=24,
        pool_size=16,
        true_evals=6,
        generations=3,
    )
    cands = prop.propose([], version, goal, inv, IntentSpec.from_mapping({"spec": {}}))
    assert isinstance(cands, list)
    if cands:
        new_q = summarize(backend.run(cands[0].document, "calib"))["quality"]
        old_q = summarize(backend.run(doc, "calib"))["quality"]
        assert new_q >= old_q - 1e-6


def test_inventory_orders_by_price(backend):
    snap = RouterBenchInventory(backend).snapshot(IntentSpec.from_mapping({"spec": {}}))
    assert snap.cost_order == ["cheap", "mid", "strong"]


def test_static_model_scores_list_form_picks_highest(backend):
    sig = {
        "domains": [
            {
                "name": "math",
                "labels": ["math"],
                "model_scores": [
                    {"model": "cheap", "score": 0.2},
                    {"model": "mid", "score": 0.9},
                ],
            }
        ]
    }
    rules = {"operator": "AND", "conditions": [{"type": "domain", "name": "math"}]}
    doc = _doc([_dec("m", ["cheap", "mid"], 10, rules)], sig)
    served = {r.model for r in backend.run(doc, "dev") if r.group == "math"}
    assert served == {"mid"}
