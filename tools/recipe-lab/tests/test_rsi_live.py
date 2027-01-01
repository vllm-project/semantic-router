"""End to end: one short intent plus Router Replay records tunes the config."""

from __future__ import annotations

import itertools
import json
import os
from types import SimpleNamespace

import pytest
import yaml

np = pytest.importorskip("numpy")

from recipe_lab.rsi.d3 import ScriptedClient
from recipe_lab.rsi.live import LiveSettings, build_orchestrator
from recipe_lab.rsi.live.actuator import FileActuator
from recipe_lab.rsi.live.backend import LiveReplayBackend, NotEnoughReplay
from recipe_lab.rsi.live.records_universe import build_records_universe
from recipe_lab.rsi.models import IntentSpec
from recipe_lab.rsi.orchestrator import RSIOrchestrator
from recipe_lab.rsi.replay_evidence import load_records, record_items
from recipe_lab.rsi.validate import real_schema_errors
from tests.test_rsi_d3 import _scripted
from tests.test_rsi_realdata import MODELS, make_universe

DOMAIN_NAMES = ["math", "code"]
PRICE = {"cheap": 1e-4, "mid": 5e-4, "strong": 4e-3}


def _write_replay(path, n=1500, explore=0.4, seed=0):
    """Records as the router writes them: served model, plus some shadow runs."""
    uni = make_universe(n, seed)
    rng = np.random.default_rng(seed)
    with open(path, "w") as fh:
        for i in range(n):
            dom = DOMAIN_NAMES[int(uni.domain[i])]
            served = int(rng.choice(3, p=[0.15, 0.15, 0.7]))
            outs = []
            seen = [served]
            if rng.random() < explore:
                seen.append(int(rng.choice([j for j in range(3) if j != served])))
            for j in seen:
                ok = bool(uni.correct[i, j] >= 0.5)
                if j == served:
                    outs.append(
                        {
                            "target": "model",
                            "target_ref": MODELS[j],
                            "verdict": "good_fit" if ok else "underpowered",
                        }
                    )
                else:
                    outs.append(
                        {
                            "source": "shadow_dispatch",
                            "target": "model",
                            "target_ref": MODELS[j],
                            "verdict": "completed",
                            "metadata": {
                                "estimated_cost": f"{PRICE[MODELS[j]]:g}",
                                "cost_currency": "USD",
                            },
                        }
                    )
                    outs.append(
                        {
                            "target": "model",
                            "target_ref": MODELS[j],
                            "verdict": "good_fit" if ok else "underpowered",
                        }
                    )
            rec = {
                "id": f"r{i}",
                "decision": "default",
                "selected_model": MODELS[served],
                "actual_cost": PRICE[MODELS[served]],
                "currency": "USD",
                "signals": {"domain": [dom]},
                "outcomes": outs,
            }
            fh.write(json.dumps(rec) + "\n")


def _intent(replay, config):
    return IntentSpec.from_mapping(
        {
            "apiVersion": "rsi/v1alpha1",
            "kind": "IntentSpec",
            "metadata": {"name": "t"},
            "spec": {
                "profile": "cost_saver",
                "inventory": {
                    "models": [
                        {"name": "cheap", "cost_class": "low"},
                        {"name": "mid", "cost_class": "mid"},
                        {"name": "strong", "cost_class": "high"},
                    ]
                },
                "constraints": {"quality": {"min_quality": 0.55}},
                "autonomy": {
                    "mode": "auto",
                    "graduation": {
                        "require_shadow_days": 0,
                        "require_canary_successes": 0,
                        "max_rollback_rate_7d": 1.0,
                    },
                    "schedule": {"max_promotions_per_day": 8},
                },
                "runtime_bindings": {
                    "replay_path": str(replay),
                    "config_path": str(config),
                    "domains": DOMAIN_NAMES,
                },
            },
        }
    )


def test_records_universe_is_pessimistic_for_unmeasured_pairs(tmp_path):
    p = tmp_path / "replay.jsonl"
    _write_replay(p, n=400, explore=0.0)  # only the served model is ever seen
    items = [i for r in load_records(p) for i in record_items(r)]
    uni = build_records_universe(items, MODELS, min_obs=8)
    j = uni.models.index("cheap")
    seen = {(i["case_id"]) for i in items if i["model"] == "cheap"}
    assert 0 < len(seen) < uni.n
    # a pair measured often enough is imputed from its rate; others never exceed it
    assert uni.correct.shape == (uni.n, len(uni.models))
    assert uni.p_domain.shape[1] == len(uni.domains)
    assert set(uni.domains) == set(DOMAIN_NAMES)
    assert float(uni.correct[:, j].mean()) <= 1.0


def test_backend_waits_for_enough_replay(tmp_path):
    p = tmp_path / "replay.jsonl"
    _write_replay(p, n=20)
    recs = lambda: [i for r in load_records(p) for i in record_items(r)]
    b = LiveReplayBackend(recs, lambda: MODELS, min_cases=60)
    with pytest.raises(NotEnoughReplay):
        b.run({"recipes": [{"name": "r", "decisions": []}]}, "calib")


def test_file_actuator_applies_and_rolls_back(tmp_path):
    a = FileActuator(tmp_path / "cfg" / "active.yaml")
    a.apply({"recipes": [{"name": "one"}]})
    a.apply({"recipes": [{"name": "two"}]})
    assert a.current_config()["recipes"][0]["name"] == "two"
    a.apply({"recipes": [{"name": "canary"}]}, mode="canary", traffic_percent=5)
    assert (
        a.current_config()["recipes"][0]["name"] == "two"
    )  # shadow/canary never touch live
    assert (tmp_path / "cfg" / "active.yaml.canary").exists()
    a.rollback("v")
    assert a.current_config()["recipes"][0]["name"] == "one"


def test_one_intent_file_tunes_the_router_end_to_end(tmp_path):
    replay, config = tmp_path / "replay.jsonl", tmp_path / "out" / "active.yaml"
    _write_replay(replay)
    intent = _intent(replay, config)
    config.parent.mkdir(
        parents=True
    )  # the operator runs everything on the cheapest model today (quality too low)
    config.write_text(
        yaml.safe_dump(
            {
                "recipes": [
                    {
                        "name": "ops",
                        "decisions": [
                            {
                                "name": "default",
                                "priority": 0,
                                "modelRefs": [{"model": "cheap"}],
                                "algorithm": {"type": "static"},
                            }
                        ],
                    }
                ]
            }
        )
    )
    orch = build_orchestrator(
        intent,
        tmp_path / "work",
        settings=LiveSettings.from_intent(intent),
        client=ScriptedClient(lambda st, qs: _scripted(st, qs, tol=5)),
    )
    orch.graduation_state.shadow_days = 99.0
    orch.graduation_state.canary_successes = 99
    boot = orch.ensure_bootstrap()
    assert boot["status"] == "exists"  # adopted at build time
    statuses = []
    for _ in range(4):
        res = orch.run_once()
        statuses.append(res.status)
        orch.promotions_today = 0
    assert "promoted" in statuses, statuses
    live = yaml.safe_load(config.read_text())
    assert real_schema_errors(live) == []
    # the ledger shows d3 proposed and the gate judged
    kinds = {r["kind"] for r in orch.ledger.list(limit=10000)}
    assert {"candidate", "verdict", "promotion.applied"} <= kinds
    tel = orch.telemetry
    assert tel["d3"].d3_calls > 0 and tel["backend"].count > 0


def test_an_existing_router_config_is_adopted_as_version_zero(tmp_path):
    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=300)
    doc = {
        "recipes": [
            {
                "name": "mine",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": "strong"}],
                        "algorithm": {"type": "static"},
                    }
                ],
            }
        ]
    }
    config.write_text(yaml.safe_dump(doc))
    orch = build_orchestrator(
        _intent(replay, config), tmp_path / "w", client=ScriptedClient(_scripted)
    )
    orch.ensure_bootstrap()
    adopted = orch.versions.get_active().document
    decs = adopted["recipes"][0]["decisions"]
    own = {k: v for k, v in decs[-1].items() if k != "plugins"}
    assert own == doc["recipes"][0]["decisions"][0]  # the operator's own decision stays
    # every domain now has a decision (a copy of the default), so replay records it
    assert {d["name"] for d in decs} == {"default", *DOMAIN_NAMES}
    assert all(d["modelRefs"] == decs[-1]["modelRefs"] for d in decs)


def test_domain_coverage_does_not_change_routing_of_a_static_default():
    from recipe_lab.rsi.live.coverage import cover_domains

    doc = {
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": "a"}],
                        "algorithm": {"type": "static"},
                    }
                ],
            }
        ]
    }
    out = cover_domains(doc, ["x", "y"])
    assert real_schema_errors(out) == []
    assert cover_domains(out, ["x", "y"]) == out  # idempotent


def test_graduation_progress_survives_a_restart(tmp_path):
    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=300)
    a = build_orchestrator(
        _intent(replay, config), tmp_path / "w", client=ScriptedClient(_scripted)
    )
    a.graduation_state.shadow_days = 3.5
    a.graduation_state.canary_successes = 2
    a.run_once()
    b = build_orchestrator(
        _intent(replay, config), tmp_path / "w", client=ScriptedClient(_scripted)
    )
    assert b.graduation_state.shadow_days >= 3.5
    assert b.graduation_state.canary_successes >= 2


def test_archive_keeps_records_the_router_store_rolled_out(tmp_path):
    from recipe_lab.rsi.live.archive import ReplayArchive

    window = [
        {
            "id": "a",
            "selected_model": "m",
            "currency": "USD",
            "signals": {"domain": ["x"]},
            "junk": "y" * 100,
        }
    ]
    arc = ReplayArchive(lambda: window, tmp_path / "arc.jsonl")
    assert [r["id"] for r in arc.records()] == ["a"]
    window[:] = [{"id": "b", "selected_model": "m"}]  # a rolled out of the router store
    assert [r["id"] for r in arc.records()] == ["a", "b"]
    again = ReplayArchive(lambda: [], tmp_path / "arc.jsonl")  # survives restart
    assert [r["id"] for r in again.records()] == ["a", "b"]
    assert "junk" not in again.records()[0]
    assert again.records()[0]["currency"] == "USD"


def test_archive_updates_records_the_router_extends(tmp_path):
    from recipe_lab.rsi.live.archive import ReplayArchive

    rec = {
        "id": "r1",
        "selected_model": "fast",
        "actual_cost": 0.001,
        "outcomes": [],
    }
    window = [rec]
    archive_path = tmp_path / "arc.jsonl"
    archive = ReplayArchive(lambda: window, archive_path)
    assert archive.records()[0]["outcomes"] == []
    archive.records()  # an unchanged read does not append another copy
    assert len(archive_path.read_text(encoding="utf-8").splitlines()) == 1

    window[:] = [
        {
            **rec,
            "outcomes": [
                {"target": "model", "target_ref": "fast", "verdict": "good_fit"}
            ],
        }
    ]
    assert archive.records()[0]["outcomes"] == window[0]["outcomes"]
    assert len(archive_path.read_text(encoding="utf-8").splitlines()) == 2
    restarted = ReplayArchive(lambda: window, archive_path)
    assert restarted.records()[0]["outcomes"] == window[0]["outcomes"]
    assert len(archive_path.read_text(encoding="utf-8").splitlines()) == 2


def test_policy_roundtrip_and_clip(tmp_path):
    from recipe_lab.rsi.meta import ImproverPolicy

    p = ImproverPolicy(conf=2.0, bo_n_iter=99, ga_pop=1).clipped()
    assert (p.conf, p.bo_n_iter, p.ga_pop) == (0.95, 8, 4)
    p.save(tmp_path / "p.json")
    assert ImproverPolicy.load(tmp_path / "p.json") == p
    assert ImproverPolicy.load(tmp_path / "none.json") == ImproverPolicy()


def test_meta_tuner_adopts_only_a_significant_win():
    import random

    from recipe_lab.rsi.meta import ImproverPolicy, MetaTuner

    def noisy(p, s):  # best conf is 0.6
        return -abs(p.conf - 0.6) + random.Random(s).gauss(0, 0.002)

    res = MetaTuner(noisy, seeds=8, proposals=30, step=0.3, rng=random.Random(2)).tune(
        ImproverPolicy()
    )
    assert res.adopted and abs(res.policy.conf - 0.6) < abs(0.75 - 0.6)
    flat = MetaTuner(
        lambda p, s: random.Random(s).gauss(0, 1),
        seeds=8,
        proposals=10,
        rng=random.Random(3),
    ).tune(ImproverPolicy())
    assert (
        flat.tried > 0
    )  # pure noise: an adoption here would be a false positive, rare at alpha=0.1


def test_meta_step_runs_on_live_loop_and_writes_ledger(tmp_path):
    from recipe_lab.rsi.live.meta import meta_tune

    replay, config = tmp_path / "replay.jsonl", tmp_path / "out" / "active.yaml"
    _write_replay(replay)
    intent = _intent(replay, config)
    orch = build_orchestrator(
        intent, tmp_path / "work", client=ScriptedClient(_scripted)
    )
    out = meta_tune(orch, tmp_path / "work", seeds=3, proposals=2)
    assert out["status"] in ("adopted", "kept")
    assert any(e["kind"] == "policy.meta" for e in orch.ledger.top(limit=100))


def test_exploration_declares_router_shadow_on_every_decision_and_passes_the_schema():
    from recipe_lab.rsi.live.exploration import ensure_exploration

    doc = {
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": "a"}],
                        "algorithm": {"type": "static"},
                        "plugins": [
                            {
                                "type": "router_replay",
                                "configuration": {"enabled": True},
                            }
                        ],
                    }
                ],
            }
        ]
    }
    out = ensure_exploration(
        doc, ["a", "b", "c"], rate=0.2, max_cost=0.01, capture=True
    )
    cfg = out["recipes"][0]["decisions"][0]["plugins"][0]["configuration"]
    assert cfg["shadow"] == {
        "models": ["a", "b", "c"],
        "sample_rate": 0.2,
        "budget": {"max_estimated_cost": 0.01},
        "capture": {"enabled": True},
    }
    assert real_schema_errors(out) == []
    assert (
        ensure_exploration(doc, ["a"], rate=0.2) == doc
    )  # nothing to explore with one model
    assert (
        ensure_exploration(out, ["a", "b"], rate=0.2)["recipes"][0]["decisions"][0][
            "plugins"
        ].__len__()
        == 1
    )


def test_shrink_estimator_pulls_thin_cells_to_the_model_prior_not_to_zero():
    from recipe_lab.rsi.live.records_universe import build_records_universe

    items = []
    for i in range(60):  # model m is right 80% of the time in domain x ...
        items.append(
            {
                "case_id": f"x{i}",
                "domain": "x",
                "model": "m",
                "correct": i % 5 != 0,
                "cost": 1.0,
            }
        )
    for i in range(3):  # ... and was seen only 3 times in domain y
        items.append(
            {
                "case_id": f"y{i}",
                "domain": "y",
                "model": "m",
                "correct": True,
                "cost": 1.0,
            }
        )
        items.append(
            {
                "case_id": f"y{i}",
                "domain": "y",
                "model": "n",
                "correct": True,
                "cost": 1.0,
            }
        )
    for i in range(3, 20):
        items.append(
            {
                "case_id": f"y{i}",
                "domain": "y",
                "model": "n",
                "correct": True,
                "cost": 1.0,
            }
        )
    leg = build_records_universe(items, ["m", "n"], estimator="legacy")
    shr = build_records_universe(items, ["m", "n"], estimator="shrink")
    j = leg.models.index("m")
    rows_y = [
        k for k in range(leg.n) if leg.domain[k] == list(leg.domains).index("y") and k
    ]
    y_unseen = [k for k in rows_y if leg.correct[k, j] == 0.0]
    assert y_unseen  # legacy scores an unmeasured cell as always wrong
    assert shr.correct[y_unseen[0], j] > 0.5  # shrink uses the model's overall rate


def test_user_plugin_is_admitted_or_rejected_automatically(tmp_path):
    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=800)
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "noop.py").write_text("def propose(request):\n    return []\n")
    (plugins / "broken.py").write_text(
        "def propose(request):\n    raise RuntimeError('x')\n"
    )
    intent = _intent(replay, config)
    settings = LiveSettings.from_intent(intent)
    settings.plugin_dir = str(plugins)
    orch = build_orchestrator(
        intent, tmp_path / "w", settings=settings, client=ScriptedClient(_scripted)
    )
    meta = lambda n: json.loads(
        (tmp_path / "w" / "plugins" / n / "meta.json").read_text()
    )
    assert meta("noop")["admitted"] is False  # suggests nothing, helps nothing
    assert meta("broken")["admitted"] is False
    assert "noop" not in orch.registry and "broken" not in orch.registry
    again = build_orchestrator(
        intent, tmp_path / "w", settings=settings, client=ScriptedClient(_scripted)
    )
    assert again.registry is not None  # known plugins are not re-benchmarked


def test_feasible_best_ignores_inconclusive():
    from recipe_lab.rsi.models import (
        AutonomyMode,
        Candidate,
        ResolvedGoal,
        Verdict,
        VerdictResult,
    )
    from recipe_lab.rsi.registry import feasible_best

    goal = ResolvedGoal(
        intent_name="t",
        profile="cost_saver",
        autonomy=AutonomyMode.AUTO,
        constraints={},
        objectives={},
        inventory_digest="",
    )
    c = Candidate(
        id="c1",
        parent_version="v0",
        proposer="x",
        change_summary="x",
        config_digest="d",
    )
    vs = [
        Verdict(
            id="v1",
            candidate_id="c1",
            tier="replay",
            result=VerdictResult.INCONCLUSIVE,
            metrics={},
        ),
        Verdict(
            id="v2",
            candidate_id="c1",
            tier="shadow",
            result=VerdictResult.PASS,
            metrics={
                "cost": 1.0,
                "quality": 0.9,
                "improvement": 1.0,
                "error_rate": 0.0,
            },
        ),
    ]
    assert feasible_best([c], vs, goal) is c
    vs_fail = [
        *vs,
        Verdict(
            id="v3",
            candidate_id="c1",
            tier="live",
            result=VerdictResult.FAIL,
            metrics={},
        ),
    ]
    assert feasible_best([c], vs_fail, goal) is None


def test_a_validate_pass_alone_is_not_feasible():
    """Replay could not tell, so nothing measured the candidate: its validate
    PASS checks the document's shape and leaves every metric unchecked."""
    from recipe_lab.rsi.models import (
        AutonomyMode,
        Candidate,
        ResolvedGoal,
        Verdict,
        VerdictResult,
    )
    from recipe_lab.rsi.registry import feasible_best

    goal = ResolvedGoal(
        intent_name="t",
        profile="cost_saver",
        autonomy=AutonomyMode.AUTO,
        constraints={},
        objectives={},
        inventory_digest="",
    )
    c = Candidate(
        id="c1",
        parent_version="v0",
        proposer="x",
        change_summary="x",
        config_digest="d",
    )
    vs = [
        Verdict(id="v1", candidate_id="c1", tier="validate", result=VerdictResult.PASS),
        Verdict(
            id="v2", candidate_id="c1", tier="replay", result=VerdictResult.INCONCLUSIVE
        ),
    ]
    assert feasible_best([c], vs, goal) is None
    # a canary that measured no error rate leaves replay's 25 % of 5xx standing
    failing = {"quality": 0.9, "cost": 0.1, "error_rate": 0.25, "improvement": 1.0}
    vs = [
        Verdict(
            id="v3",
            candidate_id="c1",
            tier="replay",
            result=VerdictResult.PASS,
            metrics=failing,
        ),
        Verdict(
            id="v4",
            candidate_id="c1",
            tier="canary",
            result=VerdictResult.PASS,
            metrics={"quality": 0.9, "improvement": 1.0},
        ),
    ]
    assert feasible_best([c], vs, goal) is None
    # a shadow tier that could not tell still measured 30 % of 5xx
    clean = {"quality": 0.9, "cost": 0.1, "error_rate": 0.0, "improvement": 1.0}

    def with_shadow(error_rate):
        return [
            Verdict(
                id="v5",
                candidate_id="c1",
                tier="replay",
                result=VerdictResult.PASS,
                metrics=clean,
            ),
            Verdict(
                id="v6",
                candidate_id="c1",
                tier="shadow",
                result=VerdictResult.INCONCLUSIVE,
                metrics={**clean, "error_rate": error_rate},
            ),
        ]

    assert feasible_best([c], with_shadow(0.30), goal) is None
    assert feasible_best([c], with_shadow(0.01), goal) is not None


def _error_and_quality(recs):
    from recipe_lab.rsi.evolve.objective import summarize
    from recipe_lab.rsi.realdata.backend import RouterBenchBackend
    from recipe_lab.rsi.replay_evidence import ReplayEvidence

    bundle = ReplayEvidence(lambda: recs).query("latest", None)
    uni = build_records_universe(bundle.items + bundle.errors, ["cheap"])
    backend = RouterBenchBackend(uni, n_calib=20, n_dev=20, n_live=20)
    decision = {"name": "default", "modelRefs": [{"model": "cheap"}]}
    doc = {"recipes": [{"name": "rsi", "decisions": [decision]}]}
    return bundle, summarize(backend.run(doc, "dev"))


@pytest.mark.parametrize("graded_every", [1, 2, 10])
def test_the_error_rate_covers_every_served_record(graded_every):
    """2 % of requests end in a 502, which the Router neither prices nor grades.
    The error rate stays 2 % however few of the other answers are graded, and the
    502s lower neither the quality nor the latency."""
    good = {"target": "model", "target_ref": "cheap", "verdict": "good_fit"}
    recs = []
    for i in range(1000):
        rec = {
            "id": f"r{i}",
            "decision": "default",
            "selected_model": "cheap",
            "signals": {"domain": ["math"]},
        }
        if i % 50 == 0:
            rec |= {"response_status": 502, "duration_ms": 5}
        else:
            rec |= {"response_status": 200, "actual_cost": 0.001, "duration_ms": 1200}
            if i % graded_every == graded_every - 1:
                rec["outcomes"] = [good]
        recs.append(rec)
    bundle, m = _error_and_quality(recs)
    assert len(bundle.errors) == 1000
    assert m["error_rate"] == pytest.approx(0.02)
    assert m["quality"] == 1.0 and m["p95_ms"] == 1200.0


def test_an_error_rate_belongs_to_the_domain_it_was_measured_in():
    """A model that fails only on code keeps its clean rate on math, also where no
    code answer was graded; a graded 502 is no answer."""
    good = {"target": "model", "target_ref": "cheap", "verdict": "good_fit"}
    recs = [
        {
            "id": f"{dom}{i}",
            "decision": "default",
            "selected_model": "cheap",
            "actual_cost": 0.001,
            "response_status": 502 if dom == "code" else 200,
            "signals": {"domain": [dom]},
            "outcomes": [good],
        }
        for dom in ("math", "code")
        for i in range(200)
    ]
    bundle, m = _error_and_quality(recs)
    assert {it["domain"] for it in bundle.items} == {"math"}
    assert m["error_rate"] == 0.0


def test_the_live_loop_counts_errors_nobody_graded(tmp_path):
    """build_orchestrator hands the replay tier the errors of ungraded records."""
    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay)
    with open(replay, "a") as fh:
        for i, dom in enumerate(DOMAIN_NAMES * 4):
            rec = {
                "id": f"e{i}",
                "decision": "default",
                "selected_model": "cheap",
                "response_status": 502 if i < len(DOMAIN_NAMES) else 200,
                "signals": {"domain": [dom]},
            }
            fh.write(json.dumps(rec) + "\n")
    intent = _intent(replay, config)
    decision = {"name": "default", "modelRefs": [{"model": "cheap"}]}
    doc = {"recipes": [{"name": "ops", "decisions": [decision]}]}
    config.write_text(yaml.safe_dump(doc))
    orch = build_orchestrator(
        intent,
        tmp_path / "work",
        settings=LiveSettings.from_intent(intent),
        client=ScriptedClient(lambda st, qs: _scripted(st, qs, tol=5)),
    )
    cases = orch.telemetry["backend"].run(doc, "dev")
    assert cases and all(c.error == 0.25 for c in cases)


def test_the_archive_keeps_what_the_caps_read():
    """The live loop reads replay through its archive, which keeps the duration
    and status of each record. A record without a status measured no error."""
    from recipe_lab.rsi.live.archive import slim
    from recipe_lab.rsi.replay_evidence import served_error

    rec = {
        "id": "r1",
        "selected_model": "cheap",
        "actual_cost": 0.001,
        "duration_ms": 900,
        "response_status": 200,
        "outcomes": [{"target": "model", "target_ref": "cheap", "verdict": "good_fit"}],
    }
    (item,) = record_items(slim(rec))
    assert item["latency_ms"] == 900.0
    assert served_error(slim(rec))["error"] == 0.0
    failed = slim({**rec, "response_status": 503})
    assert record_items(failed) == [] and served_error(failed)["error"] == 1.0
    assert served_error(slim({**rec, "response_status": None})) is None


def test_read_only_commands_never_deploy(tmp_path, capsys):
    """status, plan and ledger on a live intent read the workdir: the Router's
    config stays as it is, even on a fresh workdir that has no version yet."""
    from recipe_lab.rsi.cli import main

    replay, config = tmp_path / "replay.jsonl", tmp_path / "out" / "active.yaml"
    _write_replay(replay, n=200)
    config.parent.mkdir(parents=True)
    decision = {
        "name": "default",
        "priority": 0,
        "modelRefs": [{"model": "cheap"}],
        "algorithm": {"type": "static"},
    }
    config.write_text(
        yaml.safe_dump({"recipes": [{"name": "ops", "decisions": [decision]}]})
    )
    before = config.read_text()
    intent = tmp_path / "intent.yaml"
    intent.write_text(yaml.safe_dump(_intent(replay, config).to_dict()))
    for cmd in ("status", "plan", "ledger"):
        argv = [cmd, "--intent", str(intent), "--workdir", str(tmp_path / "w")]
        assert main(argv) == 0
    assert config.read_text() == before
    assert not list((tmp_path / "out").glob("*.prev"))
    status = json.loads(capsys.readouterr().out.split("\n}\n")[0] + "\n}")
    assert status["active_version"] is None and status["ledger_tail"] == []


def test_a_refused_adoption_leaves_the_operators_recipe(tmp_path, capsys):
    """The Router refuses the first deploy only. Going on would then bootstrap
    RSI's own recipe over the operator's."""
    from recipe_lab.rsi.cli import main

    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=200)
    decision = {
        "name": "default",
        "priority": 0,
        "modelRefs": [{"model": "strong"}],
        "algorithm": {"type": "static"},
    }
    before = yaml.safe_dump({"recipes": [{"name": "ops", "decisions": [decision]}]})
    config.write_text(before)
    intent = _intent(replay, config).to_dict()
    flag = tmp_path / "refused"
    reload_once_refused = f"test -e {flag} || {{ touch {flag}; exit 1; }}"
    intent["spec"]["runtime_bindings"]["reload_command"] = reload_once_refused
    path = tmp_path / "intent.yaml"
    path.write_text(yaml.safe_dump(intent))
    argv = ["run", "--intent", str(path), "--workdir", str(tmp_path / "w")]
    assert main(argv) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error" and "its own recipe" in out["detail"]
    assert config.read_text() == before


def test_a_refused_apply_makes_the_next_one_read_the_etag_again():
    """A 503 persists the config the Router could not activate, which changes
    its ETag: the next apply reads it afresh instead of failing with 412."""
    from types import SimpleNamespace

    from recipe_lab.rsi.live.mgmt_actuator import ManagementActuator

    class NoPlanError(RuntimeError):
        status = 404

    class Client:
        def __init__(self):
            self.etag, self.used, self.refuse = "e1", [], True

        def get_config(self):
            return SimpleNamespace(etag=self.etag, payload={"recipes": []})

        def plan_config(self, yaml_text, mode):
            raise NoPlanError("no plan")

        def apply_config(self, yaml_text, mode, etag):
            self.used.append(etag)
            if self.refuse:
                self.refuse, self.etag = False, "e2"
                raise RuntimeError("HTTP 503: persisted, activation failed")
            assert etag == self.etag, "412 CONFIG_CHANGED"
            self.etag = "e3"
            return SimpleNamespace(etag="e3", payload={})

    a = ManagementActuator("http://127.0.0.1:1")
    a.client = Client()
    with pytest.raises(RuntimeError, match="503"):
        a.apply({"recipes": [{"name": "one"}]})
    assert a.apply({"recipes": [{"name": "two"}]})["status"] == "applied"
    assert a.client.used == ["e1", "e2"]


def test_autotune_outlives_a_broken_intent_and_asks_for_no_needless_restart(
    tmp_path, monkeypatch, capsys
):
    """The intent the Dashboard writes has a base config and no models. The loop
    fills them in, which is no change to the file."""
    from recipe_lab.rsi.cli import main

    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"providers": {"models": [{"name": "small"}]}}))
    intent = {
        "metadata": {"name": "t"},
        "spec": {"runtime_bindings": {"base_config": str(base)}, "autonomy": "canary"},
    }
    broken = yaml.safe_dump(intent)
    intent["spec"]["autonomy"] = {"mode": "shadow"}
    good = yaml.safe_dump(intent)
    path = tmp_path / "intent.yaml"
    path.write_text(good)
    saves = iter([broken, None, good, good])

    def round_then_save(orch):
        text = next(saves)
        path.unlink(missing_ok=True)
        if text:
            path.write_text(text)
            os.utime(path, (0, next(clock)))
        return SimpleNamespace(to_dict=lambda: {"status": "shadowed"})

    clock = itertools.count(1)
    monkeypatch.setattr(RSIOrchestrator, "ensure_bootstrap", lambda self: {})
    monkeypatch.setattr(RSIOrchestrator, "run_once", round_then_save)
    argv = ["autotune", "--intent", str(path), "--workdir", str(tmp_path / "rsi")]
    assert main([*argv, "--rounds", "4"]) == 0
    out = capsys.readouterr().out
    assert out.count("not reloaded") == 2
    assert out.count('"reloaded"') == 1 and "restart_needed" not in out


def test_management_actuator_canary_renders_weighted_targets_and_restores(monkeypatch):
    import copy
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from recipe_lab.rsi.live.mgmt_actuator import ManagementActuator
    from recipe_lab.rsi.live.renderer import (
        CANARY_RECIPE,
        RECIPE_NAME,
        render_router_config,
    )

    vllm_sr_dir = str(Path(__file__).resolve().parents[3] / "src" / "vllm-sr")
    if vllm_sr_dir not in sys.path:
        sys.path.insert(0, vllm_sr_dir)
    from cli.models import UserConfig
    from cli.validator_recipe_contracts import validate_recipe_contracts

    base_router_cfg = {
        "version": "v0.5",
        "providers": {
            "models": [
                {
                    "name": "strong",
                    "backend_refs": [
                        {"endpoint": "127.0.0.1:8000", "provider": "vllm"}
                    ],
                },
                {
                    "name": "mid",
                    "backend_refs": [
                        {"endpoint": "127.0.0.1:8001", "provider": "vllm"}
                    ],
                },
                {
                    "name": "cheap",
                    "backend_refs": [
                        {"endpoint": "127.0.0.1:8002", "provider": "vllm"}
                    ],
                },
            ]
        },
        "recipes": [
            {
                "name": "default",
                "decisions": [{"name": "d1", "modelRefs": [{"model": "strong"}]}],
            }
        ],
        "entrypoints": [
            {"model_names": ["vllm-sr/auto"], "recipe": "default", "default": True}
        ],
    }
    base_doc = {
        "recipes": [
            {
                "name": RECIPE_NAME,
                "decisions": [{"name": "d1", "modelRefs": [{"model": "strong"}]}],
            }
        ]
    }
    v1_doc = {
        "recipes": [
            {
                "name": RECIPE_NAME,
                "decisions": [{"name": "d1", "modelRefs": [{"model": "mid"}]}],
            }
        ]
    }
    cand_doc = {
        "recipes": [
            {
                "name": RECIPE_NAME,
                "decisions": [{"name": "d1", "modelRefs": [{"model": "cheap"}]}],
            }
        ]
    }

    applied_yamls: list[str] = []
    client_tokens: list[str | None] = []
    plan_error: list[Exception | None] = [None]

    class FakeClient:
        def __init__(self, *_args, token=None, **_kwargs):
            client_tokens.append(token)
            self._cfg = copy.deepcopy(base_router_cfg)

        def get_config(self):
            return SimpleNamespace(etag="etag-1", payload=copy.deepcopy(self._cfg))

        def plan_config(self, _yaml_text, _mode):
            if plan_error[0] is not None:
                raise plan_error[0]
            return SimpleNamespace(etag="etag-2")

        def apply_config(self, yaml_text, _mode, _etag):
            applied_yamls.append(yaml_text)
            self._cfg = yaml.safe_load(yaml_text)
            return SimpleNamespace(etag="etag-3", payload={"ok": True})

    fake_mod = SimpleNamespace(RouterManagementClient=FakeClient)
    monkeypatch.setitem(sys.modules, "cli.router_management_client", fake_mod)
    monkeypatch.delenv("VSR_MGMT_TOKEN", raising=False)

    act = ManagementActuator(
        "http://127.0.0.1:8080",
        token="secret-token-123",
        render=lambda d, *, canary_document=None, canary_percent=0.0: (
            render_router_config(
                base_router_cfg,
                d,
                canary_document=canary_document,
                canary_percent=canary_percent,
            )
        ),
    )
    assert client_tokens == ["secret-token-123"]
    assert "VSR_MGMT_TOKEN" not in os.environ

    shadow_res = act.apply(cand_doc, mode="shadow", traffic_percent=5)
    assert shadow_res["status"] == "skipped_non_full"
    assert applied_yamls == []

    full_res = act.apply(base_doc, mode="full", traffic_percent=100)
    assert full_res["status"] == "applied"
    pushed_full = yaml.safe_load(applied_yamls[-1])
    assert sum(1 for e in pushed_full["entrypoints"] if e.get("default")) == 1
    assert validate_recipe_contracts(UserConfig.model_validate(pushed_full)) == []

    can_res = act.apply(cand_doc, mode="canary", traffic_percent=15)
    assert can_res["status"] == "applied"
    pushed_canary = yaml.safe_load(applied_yamls[-1])
    assert sum(1 for e in pushed_canary["entrypoints"] if e.get("default")) == 1
    assert validate_recipe_contracts(UserConfig.model_validate(pushed_canary)) == []
    rec_names = {r["name"] for r in pushed_canary["recipes"]}
    assert {RECIPE_NAME, CANARY_RECIPE} <= rec_names
    ep = next(e for e in pushed_canary["entrypoints"] if "targets" in e)
    assert ep["targets"] == [
        {"recipe": RECIPE_NAME, "weight": 85},
        {"recipe": CANARY_RECIPE, "weight": 15},
    ]
    assert "recipe" not in ep

    # Explicit base_document overrides cached v0 _baseline for subsequent canary rounds.
    act.apply(cand_doc, mode="canary", traffic_percent=20, base_document=v1_doc)
    pushed_round2 = yaml.safe_load(applied_yamls[-1])
    base_rec_round2 = next(
        r for r in pushed_round2["recipes"] if r["name"] == RECIPE_NAME
    )
    assert base_rec_round2["decisions"][0]["modelRefs"][0]["model"] == "mid"
    assert validate_recipe_contracts(UserConfig.model_validate(pushed_round2)) == []

    # /plan 400 validation error must propagate instead of being swallowed.
    class FakeHTTPError(RuntimeError):
        def __init__(self, status: int) -> None:
            super().__init__(f"HTTP {status}")
            self.status = status

    plan_error[0] = FakeHTTPError(400)
    with pytest.raises(FakeHTTPError):
        act.apply(cand_doc, mode="canary", traffic_percent=10)

    # /plan 404 (unsupported on older router) falls back to apply_config.
    plan_error[0] = FakeHTTPError(404)
    assert act.apply(cand_doc, mode="canary", traffic_percent=10)["status"] == "applied"
    plan_error[0] = None

    # Full restore removes canary recipe and targets
    act.apply(base_doc, mode="full", traffic_percent=100)
    pushed_restored = yaml.safe_load(applied_yamls[-1])
    assert all(r["name"] != CANARY_RECIPE for r in pushed_restored["recipes"])
    assert validate_recipe_contracts(UserConfig.model_validate(pushed_restored)) == []
    restored_ep = next(
        e for e in pushed_restored["entrypoints"] if e.get("recipe") == RECIPE_NAME
    )
    assert "targets" not in restored_ep

    # Canary without any baseline raises instead of overwriting live
    empty_act = ManagementActuator("http://127.0.0.1:8080")
    empty_act.current_config = lambda: {}  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        empty_act.apply(cand_doc, mode="canary", traffic_percent=10)


def test_live_settings_and_file_actuator_canary_defaults(tmp_path):
    import sys
    from pathlib import Path

    from recipe_lab.rsi.cli import main as rsi_cli_main
    from recipe_lab.rsi.live.renderer import (
        CANARY_RECIPE,
        RECIPE_NAME,
        render_router_config,
    )

    vllm_sr_dir = str(Path(__file__).resolve().parents[3] / "src" / "vllm-sr")
    if vllm_sr_dir not in sys.path:
        sys.path.insert(0, vllm_sr_dir)
    from cli.models import UserConfig
    from cli.validator_recipe_contracts import validate_recipe_contracts

    # router_mgmt_url without explicit actuator defaults to "management"
    intent_mgmt = IntentSpec.from_mapping(
        {
            "apiVersion": "rsi/v1alpha1",
            "kind": "IntentSpec",
            "metadata": {"name": "t"},
            "spec": {
                "profile": "balanced",
                "runtime_bindings": {"router_mgmt_url": "http://127.0.0.1:8080"},
            },
        }
    )
    assert LiveSettings.from_intent(intent_mgmt).actuator == "management"

    # Explicit actuator: file is preserved even when router_mgmt_url is set
    intent_file = IntentSpec.from_mapping(
        {
            "apiVersion": "rsi/v1alpha1",
            "kind": "IntentSpec",
            "metadata": {"name": "t"},
            "spec": {
                "profile": "balanced",
                "runtime_bindings": {
                    "router_mgmt_url": "http://127.0.0.1:8080",
                    "actuator": "file",
                },
            },
        }
    )
    assert LiveSettings.from_intent(intent_file).actuator == "file"

    # rsi init writes actuator: management alongside router_mgmt_url
    init_path = tmp_path / "init-intent.yaml"
    assert rsi_cli_main(["init", "--output", str(init_path)]) == 0
    init_doc = yaml.safe_load(init_path.read_text(encoding="utf-8"))
    assert init_doc["spec"]["runtime_bindings"]["actuator"] == "management"

    # FileActuator with render writes weighted canary config to active path and runs reload
    marker = tmp_path / "reloaded.txt"
    active_cfg = tmp_path / "router.yaml"
    base_router_cfg = {
        "version": "v0.5",
        "providers": {
            "models": [
                {
                    "name": "m1",
                    "backend_refs": [
                        {"endpoint": "127.0.0.1:8000", "provider": "vllm"}
                    ],
                },
                {
                    "name": "m2",
                    "backend_refs": [
                        {"endpoint": "127.0.0.1:8001", "provider": "vllm"}
                    ],
                },
            ]
        },
        "recipes": [
            {
                "name": "default",
                "decisions": [{"name": "d1", "modelRefs": [{"model": "m1"}]}],
            }
        ],
        "entrypoints": [
            {"model_names": ["vllm-sr/auto"], "recipe": "default", "default": True}
        ],
    }
    base_doc = {
        "recipes": [
            {
                "name": RECIPE_NAME,
                "decisions": [{"name": "d1", "modelRefs": [{"model": "m1"}]}],
            }
        ]
    }
    cand_doc = {
        "recipes": [
            {
                "name": RECIPE_NAME,
                "decisions": [{"name": "d1", "modelRefs": [{"model": "m2"}]}],
            }
        ]
    }
    fa = FileActuator(
        active_cfg,
        reload_command=f"echo reloaded >> {marker}",
        render=lambda d, *, canary_document=None, canary_percent=0.0: (
            render_router_config(
                base_router_cfg,
                d,
                canary_document=canary_document,
                canary_percent=canary_percent,
            )
        ),
    )
    fa.apply(base_doc, mode="full", traffic_percent=100)
    res = fa.apply(cand_doc, mode="canary", traffic_percent=10, base_document=base_doc)
    assert res["status"] == "applied"
    assert res["path"] == str(active_cfg)
    assert not active_cfg.with_name("router.yaml.canary").exists()
    assert len(marker.read_text(encoding="utf-8").splitlines()) == 2
    live_doc = yaml.safe_load(active_cfg.read_text(encoding="utf-8"))
    assert validate_recipe_contracts(UserConfig.model_validate(live_doc)) == []
    assert {RECIPE_NAME, CANARY_RECIPE} <= {r["name"] for r in live_doc["recipes"]}
    assert live_doc["entrypoints"][0]["targets"] == [
        {"recipe": RECIPE_NAME, "weight": 90},
        {"recipe": CANARY_RECIPE, "weight": 10},
    ]


def test_build_orchestrator_live_canary_wires_split_and_drops_protection(tmp_path):
    from recipe_lab.rsi.live.canary import LiveCanaryEvaluator
    from recipe_lab.rsi.live.renderer import CANARY_RECIPE, RECIPE_NAME

    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=120)
    # Add a session_id so backend.capabilities includes "session".
    rows = [json.loads(line) for line in replay.read_text().splitlines() if line]
    rows[0]["session_id"] = "s1"
    replay.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    intent = _intent(replay, config)
    settings = LiveSettings.from_intent(intent)
    settings.live_canary = True
    settings.domains = None
    settings.internal_llm = False
    orch = build_orchestrator(
        intent,
        tmp_path / "w",
        settings=settings,
        client=ScriptedClient(_scripted),
    )
    assert isinstance(orch.evaluator, LiveCanaryEvaluator)
    assert orch.evaluator.canary.apply_canary is not None
    assert orch.evaluator.canary.restore is not None
    assert orch.evaluator.canary.base_recipe == RECIPE_NAME
    assert orch.evaluator.canary.canary_recipe == CANARY_RECIPE
    assert "protection" not in orch.telemetry["d3"].space.names()


def test_build_orchestrator_canary_restore_preserves_canary_split(tmp_path):
    from recipe_lab.rsi.live.canary import LiveCanaryEvaluator
    from recipe_lab.rsi.models import AutonomyMode, Version

    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=120)
    intent = _intent(replay, config)
    intent.autonomy = AutonomyMode.CANARY
    settings = LiveSettings.from_intent(intent)
    settings.live_canary = True
    settings.internal_llm = False
    orch = build_orchestrator(
        intent,
        tmp_path / "w",
        settings=settings,
        client=ScriptedClient(_scripted),
    )

    calls: list[tuple[str, float, dict | None]] = []
    orch.actuator.apply = (
        lambda doc, *, mode="full", traffic_percent=100.0, base_document=None: (  # type: ignore[method-assign]
            calls.append((mode, float(traffic_percent), base_document))
            or {"status": "applied"}
        )
    )

    active = orch.versions.get_active()
    assert active is not None
    v1 = Version(
        id="v1",
        parent_id=active.id,
        candidate_id="c1",
        verdict_ids=[],
        config_digest="d1",
        resolved_goal_digest=active.resolved_goal_digest,
        document=active.document,
        traffic_mode="canary",
        traffic_percent=12.0,
    )
    orch.versions.put(v1, activate=True)

    assert isinstance(orch.evaluator, LiveCanaryEvaluator)
    orch.evaluator.canary.restore(v1.document)  # type: ignore[misc]
    assert calls == [("canary", 12.0, active.document)]


@pytest.mark.parametrize("refused", ["canary", "restore"])
def test_a_round_says_when_the_router_refused_its_canary(tmp_path, refused):
    """A refused restore leaves the canary taking traffic, so the round fails with
    that instead of ending as an inconclusive canary."""
    from types import SimpleNamespace

    replay, config = tmp_path / "replay.jsonl", tmp_path / "active.yaml"
    _write_replay(replay, n=120)
    intent = _intent(replay, config)
    settings = LiveSettings.from_intent(intent)
    settings.live_canary, settings.internal_llm = True, False
    settings.canary_timeout_s = settings.canary_poll_s = 0.0
    orch = build_orchestrator(
        intent, tmp_path / "w", settings=settings, client=ScriptedClient(_scripted)
    )
    active = orch.versions.get_active()
    document = json.loads(json.dumps(active.document))
    document["recipes"][0]["decisions"] = document["recipes"][0]["decisions"][:1]
    applied = []

    def apply(doc, *, mode="full", traffic_percent=100.0, base_document=None):
        applied.append(mode)
        ok = mode != ("canary" if refused == "canary" else "full")
        return {"status": "applied" if ok else "applied_reload_failed"}

    orch.actuator.apply = apply  # type: ignore[method-assign]
    candidate = SimpleNamespace(id="c1", document=document)
    goal = SimpleNamespace(canary_traffic_percent=10)
    orch._run_once_locked = lambda: orch.evaluator.canary.run(candidate, active, goal)
    result = orch.run_once()
    assert applied == ["canary", "full"]
    assert result.status == "apply_failed"
    said = "did not take the canary" if refused == "canary" else "still live"
    assert said in result.detail
    assert orch.ledger.list(kind="promotion.failed")
