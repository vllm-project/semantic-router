"""Unit tests for D3+STAGE-BO proposer, presets, CLI init, and live schema sanitization."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

from recipe_lab.rsi.cli import main as cli_main
from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.evolve.d3_stage_bo import D3StageBOProposer
from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.live.factory import LiveSettings, build_orchestrator
from recipe_lab.rsi.live.renderer import render_router_config
from recipe_lab.rsi.models import IntentSpec, Version
from recipe_lab.rsi.realdata.backend import (
    RouterBenchBackend,
    RouterBenchEvidence,
    RouterBenchInventory,
)
from recipe_lab.rsi.realdata.experiment import domain_document
from recipe_lab.rsi.realdata.universe import Universe
from recipe_lab.rsi.resolve import resolve_goal


def _synthetic_universe(n_per_domain: int = 120) -> Universe:
    rng = np.random.default_rng(7)
    domains = ("math", "code", "general")
    models = ("fast_cheap", "mid_bal", "slow_strong")
    n = n_per_domain * len(domains)
    dom_idx = np.repeat(np.arange(len(domains)), n_per_domain)
    folds = np.arange(n) % 5
    correct = np.zeros((n, len(models)), dtype=np.float32)
    cost = np.zeros((n, len(models)), dtype=np.float32)
    latency_ms = np.zeros((n, len(models)), dtype=np.float32)

    q_table = {
        0: (0.45, 0.72, 0.90),
        1: (0.50, 0.78, 0.88),
        2: (0.80, 0.84, 0.86),
    }
    c_table = (0.0005, 0.0020, 0.0080)
    l_table = (220.0, 620.0, 1650.0)
    for d in range(len(domains)):
        mask = dom_idx == d
        cnt = int(mask.sum())
        for m in range(len(models)):
            correct[mask, m] = (rng.random(cnt) < q_table[d][m]).astype(np.float32)
            cost[mask, m] = c_table[m]
            latency_ms[mask, m] = l_table[m] + rng.normal(0.0, 30.0, size=cnt).clip(-50.0, 120.0)
    p_domain = np.full((n, len(domains)), 0.05, dtype=np.float32)
    p_domain[np.arange(n), dom_idx] = 0.90
    p_complexity = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
    p_success = np.clip(correct * 0.7 + 0.15, 0.05, 0.95).astype(np.float32)
    return Universe(
        models=list(models),
        correct=correct,
        cost=cost,
        domain=dom_idx,
        p_domain=p_domain,
        p_complexity=p_complexity,
        p_success=p_success,
        fold=folds,
        domains=domains,
        latency_ms=latency_ms,
    )


def test_intent_from_preset_english_and_chinese_aliases():
    for raw, expected in [
        ("cost_saver", "cost_saver"),
        ("balanced", "balanced"),
        ("quality_first", "quality_first"),
        ("latency_first", "latency_first"),
        ("省钱优先", "cost_saver"),
        ("均衡", "balanced"),
        ("质量优先", "quality_first"),
        ("低延迟优先", "latency_first"),
    ]:
        intent = IntentSpec.from_preset(
            raw,
            models=["fast_cheap", "mid_bal", "slow_strong"],
            min_quality=0.72,
            max_cost_per_1k=5.0,
            max_p95_ms=1400.0,
            max_error_rate=0.02,
        )
        assert intent.profile == expected
        assert intent.long_loop.proposers == ["d3_stage_bo"]
        assert intent.constraints["quality"]["min_quality"] == 0.72
        assert abs(intent.constraints["cost"]["max_cost"] - 0.005) < 1e-12
        assert intent.constraints["latency"]["max_p95_ms"] == 1400.0
        assert intent.constraints["reliability"]["max_error_rate"] == 0.02


def test_cli_init_preset_and_proposer(tmp_path: Path):
    out = tmp_path / "intent.yaml"
    rc = cli_main(
        [
            "init",
            "--output",
            str(out),
            "--preset",
            "latency_first",
            "--proposer",
            "d3_stage_bo",
            "--min-quality",
            "0.75",
            "--max-cost-per-1k",
            "4.0",
            "--max-p95-ms",
            "1200",
        ]
    )
    assert rc == 0
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["spec"]["profile"] == "latency_first"
    assert doc["spec"]["long_loop"]["proposers"] == ["d3_stage_bo"]
    assert doc["spec"]["constraints"]["quality"]["min_quality"] == 0.75
    assert doc["spec"]["constraints"]["latency"]["max_p95_ms"] == 1200.0


def test_render_router_config_sanitizes_escalate_and_selection():
    base = {"version": "v0.3", "recipes": []}
    rsi_doc = {
        "recipes": [
            {
                "name": "rsi",
                "decisions": [
                    {
                        "name": "d_esc_two",
                        "priority": 100,
                        "modelRefs": [{"model": "fast_cheap"}, {"model": "slow_strong"}],
                        "algorithm": {
                            "type": "escalate",
                            "escalate": {
                                "order": "unknown",
                                "accept": {"systemone": {"gte": 0.77}},
                            },
                        },
                        "selection": {"margin": 0.1},
                    },
                    {
                        "name": "d_esc_one",
                        "priority": 90,
                        "modelRefs": [{"model": "fast_cheap"}],
                        "algorithm": {"type": "escalate", "minimum_candidates": 2},
                    },
                ],
            }
        ]
    }
    rendered = render_router_config(base, rsi_doc)
    rec = rendered["recipes"][0]
    d0, d1 = rec["decisions"]
    assert "selection" not in d0
    assert d0["algorithm"]["escalate"]["order"] == "size"
    assert "systemone" not in d0["algorithm"]["escalate"]["accept"]
    assert d0["algorithm"]["escalate"]["accept"]["confidence"]["gte"] == 0.77
    assert d1["algorithm"]["type"] == "static"
    assert "escalate" not in d1["algorithm"]


def test_live_factory_wires_d3_stage_bo(tmp_path: Path):
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        '{"id":"1","selected_model":"fast_cheap","domain":"math","quality":0.6,"cost":0.001,"latency_ms":200}\n',
        encoding="utf-8",
    )
    cfg = tmp_path / "active.yaml"
    intent = IntentSpec.from_preset(
        "balanced",
        models=[
            {"name": "fast_cheap", "cost_class": "low"},
            {"name": "slow_strong", "cost_class": "high"},
        ],
        proposers=["d3_stage_bo"],
        runtime_bindings={
            "replay_path": str(replay),
            "config_path": str(cfg),
            "internal_llm": False,
            "agent_plugins": 0,
        },
    )
    orch = build_orchestrator(intent, tmp_path / "work", settings=LiveSettings.from_intent(intent))
    assert "d3_stage_bo" in orch.registry


def test_d3_stage_bo_proposer_runs_all_presets_offline(monkeypatch):
    monkeypatch.delenv("VLLM_SR_API_KEY", raising=False)
    monkeypatch.delenv("VLLM_SR_API_KEY_FILE", raising=False)
    uni = _synthetic_universe()
    backend = RouterBenchBackend(uni, seed=0, n_calib=120, n_dev=120, n_live=120)
    # Start from a suboptimal all-strong static document so every preset has room to improve.
    base_doc = domain_document(backend)
    for d in base_doc["recipes"][0]["decisions"]:
        d["modelRefs"] = [{"model": "slow_strong"}]
        d["algorithm"] = {"type": "static"}
    inv = RouterBenchInventory(backend).snapshot(IntentSpec.from_preset("balanced"))
    evidence = RouterBenchEvidence(backend, lambda: base_doc)
    space = default_space(capabilities=getattr(backend, "capabilities", ("single_turn",)))
    active = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="v0",
        resolved_goal_digest="g0",
        document=base_doc,
    )

    for preset in ("cost_saver", "balanced", "quality_first", "latency_first"):
        intent = IntentSpec.from_preset(
            preset,
            models=list(uni.models),
            min_quality=0.65,
            max_cost_per_1k=6.0,
            max_p95_ms=1500.0,
            proposers=["d3_stage_bo"],
        )
        goal = resolve_goal(intent, inv)
        proposer = D3StageBOProposer(
            backend,
            space,
            evidence,
            domain_labels=list(uni.domains),
            rng=random.Random(1),
            max_evaluations=32,
            d3_every=999,
        )
        cands = proposer.propose([], active, goal, inv, intent)
        assert cands, f"preset={preset} returned no candidates"
        metrics = summarize(backend.run(cands[0].document, "dev"))
        assert metrics["quality"] > 0.0
        assert metrics["p95_ms"] > 0.0
