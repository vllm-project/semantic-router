"""Unit tests for STAGE-BO proposer, presets, CLI init, and live schema sanitization."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import yaml

np = pytest.importorskip("numpy")

from recipe_lab.rsi.cli import main as cli_main
from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.d3.client import (
    D3Client,
    LLMDecisionClient,
    LocalSystemOneClient,
    NullClient,
    build_decision_client,
)
from recipe_lab.rsi.d3.local import LocalD3Client
from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.evolve.stage_bo import StageBOProposer
from recipe_lab.rsi.feedback.llm import RouterLLM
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
            latency_ms[mask, m] = l_table[m] + rng.normal(0.0, 30.0, size=cnt).clip(
                -50.0, 120.0
            )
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
        assert intent.long_loop.proposers == ["stage_bo"]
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
            "stage_bo",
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
    assert doc["spec"]["long_loop"]["proposers"] == ["stage_bo"]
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
                        "modelRefs": [
                            {"model": "fast_cheap"},
                            {"model": "slow_strong"},
                        ],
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


def test_live_factory_wires_stage_bo(tmp_path: Path):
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
        proposers=["stage_bo"],
        runtime_bindings={
            "replay_path": str(replay),
            "config_path": str(cfg),
            "internal_llm": False,
            "agent_plugins": 0,
        },
    )
    orch = build_orchestrator(
        intent, tmp_path / "work", settings=LiveSettings.from_intent(intent)
    )
    assert "stage_bo" in orch.registry


def test_stage_bo_proposer_runs_all_presets_offline(monkeypatch):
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
    space = default_space(
        capabilities=getattr(backend, "capabilities", ("single_turn",))
    )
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
            proposers=["stage_bo"],
        )
        goal = resolve_goal(intent, inv)
        proposer = StageBOProposer(
            backend,
            space,
            evidence,
            domain_labels=list(uni.domains),
            rng=random.Random(1),
            max_evaluations=32,
            decision_every=999,
        )
        cands = proposer.propose([], active, goal, inv, intent)
        assert cands, f"preset={preset} returned no candidates"
        metrics = summarize(backend.run(cands[0].document, "dev"))
        assert metrics["quality"] > 0.0
        assert metrics["p95_ms"] > 0.0


def test_llm_decision_client_reuses_router_llm_and_caches(tmp_path: Path):
    calls = {"n": 0}

    def fake_transport(body: dict):
        calls["n"] += 1
        assert body["model"] == "qwen-decision"
        reply = (
            "```json\n"
            '{"action": {"choice": "cascade", "confidence": 0.85}, '
            '"pick": "fast_cheap", '
            '"strong": {"choice": "slow_strong", "confidence": 0.9}, '
            '"gate": {"choice": "0.72", "confidence": 0.8}, '
            '"invalid": {"choice": "not_a_key"}}\n'
            "```"
        )
        return ({"choices": [{"message": {"content": reply}}]}, {})

    llm = RouterLLM(
        base_url="http://127.0.0.1:8899",
        model="qwen-decision",
        transport=fake_transport,
    )
    client = LLMDecisionClient(llm, cache_dir=tmp_path / "cache")
    questions = {
        "action": {
            "type": "choice",
            "choices": [{"key": "keep_static"}, {"key": "cascade"}],
        },
        "pick": {
            "type": "choice",
            "choices": [{"key": "fast_cheap"}, {"key": "mid_bal"}],
        },
        "strong": {
            "type": "choice",
            "choices": [{"key": "mid_bal"}, {"key": "slow_strong"}],
        },
        "gate": {"type": "choice", "choices": [{"key": "0.65"}, {"key": "0.72"}]},
        "invalid": {"type": "choice", "choices": [{"key": "a"}, {"key": "b"}]},
    }
    ans1 = client.ask("state-1", questions)
    assert ans1["action"]["choice"] == "cascade"
    assert abs(ans1["action"]["probabilities"]["cascade"] - 0.85) < 1e-9
    assert ans1["pick"]["choice"] == "fast_cheap"
    assert ans1["strong"]["choice"] == "slow_strong"
    assert ans1["gate"]["choice"] == "0.72"
    assert "invalid" not in ans1
    assert calls["n"] == 1 and client.calls == 1 and client.cache_hits == 0

    # Second identical call hits disk cache without calling LLM again.
    ans2 = client.ask("state-1", questions)
    assert ans2 == ans1
    assert calls["n"] == 1 and client.cache_hits == 1


def test_build_decision_client_dispatches_all_backends():
    assert isinstance(build_decision_client("hosted_d3", api_key="k"), D3Client)
    assert isinstance(
        build_decision_client(
            "local_d3", local_url="http://127.0.0.1:8765/v1/systemone"
        ),
        LocalD3Client,
    )
    assert isinstance(
        build_decision_client("auto", local_url="http://127.0.0.1:8765/v1/systemone"),
        LocalD3Client,
    )
    c_llm = build_decision_client(
        "router_llm", model="qwen-72b", router_url="http://127.0.0.1:8899"
    )
    assert isinstance(c_llm, LLMDecisionClient)
    assert c_llm.model == "qwen-72b"
    c_oai = build_decision_client(
        "openai_chat", model="gpt-4o-mini", url="https://api.example.com/v1/"
    )
    assert isinstance(c_oai, LLMDecisionClient)
    assert c_oai.llm.url == "https://api.example.com/v1/chat/completions"
    assert isinstance(build_decision_client("none"), NullClient)
    local = build_decision_client(
        "local_systemone",
        model="vllm-sr/vela3-flash",
        router_url="http://127.0.0.1:8899",
    )
    assert isinstance(local, LocalSystemOneClient)
    assert local.model == "vllm-sr/vela3-flash"
    assert local.url == "http://127.0.0.1:8899/v1/systemone"
    auto_router = build_decision_client(
        "auto",
        model="vllm-sr/mobius-1-flash",
        router_url="http://127.0.0.1:8899",
    )
    assert isinstance(auto_router, LocalSystemOneClient)
    assert auto_router.model == "vllm-sr/mobius-1-flash"


def test_stage_bo_accepts_swapped_llm_decision_client(tmp_path: Path):
    def fake_transport(_body: dict):
        reply = (
            '{"action": {"choice": "keep_static", "confidence": 0.9}, '
            '"pick": {"choice": "mid_bal", "confidence": 0.88}, '
            '"strong": {"choice": "slow_strong", "confidence": 0.9}, '
            '"gate": {"choice": "0.72", "confidence": 0.8}}'
        )
        return ({"choices": [{"message": {"content": reply}}]}, {})

    llm_client = LLMDecisionClient(
        RouterLLM(model="alt-decision-llm", transport=fake_transport),
        cache_dir=tmp_path / "dec_cache",
    )
    uni = _synthetic_universe()
    backend = RouterBenchBackend(uni, seed=0, n_calib=120, n_dev=120, n_live=120)
    base_doc = domain_document(backend)
    for d in base_doc["recipes"][0]["decisions"]:
        d["modelRefs"] = [{"model": "slow_strong"}]
        d["algorithm"] = {"type": "static"}
    intent = IntentSpec.from_preset(
        "balanced", models=list(uni.models), min_quality=0.65
    )
    inv = RouterBenchInventory(backend).snapshot(intent)
    goal = resolve_goal(intent, inv)
    evidence = RouterBenchEvidence(backend, lambda: base_doc)
    space = default_space(
        capabilities=getattr(backend, "capabilities", ("single_turn",))
    )
    active = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="v0",
        resolved_goal_digest="g0",
        document=base_doc,
    )
    proposer = StageBOProposer(
        backend,
        space,
        evidence,
        client=llm_client,
        domain_labels=list(uni.domains),
        rng=random.Random(2),
        max_evaluations=32,
        decision_every=1,
    )
    cands = proposer.propose([], active, goal, inv, intent)
    assert llm_client.calls >= 1
    assert cands


def test_live_factory_configures_router_llm_decision_backend(tmp_path: Path):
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
        proposers=["stage_bo"],
        runtime_bindings={
            "replay_path": str(replay),
            "config_path": str(cfg),
            "internal_llm": False,
            "agent_plugins": 0,
            "decision_backend": "router_llm",
            "decision_model": "qwen-2.5-72b",
        },
    )
    orch = build_orchestrator(
        intent, tmp_path / "work", settings=LiveSettings.from_intent(intent)
    )
    prop = orch.registry["stage_bo"]
    assert isinstance(prop.client, LLMDecisionClient)
    assert prop.client.model == "qwen-2.5-72b"


def test_live_factory_auto_uses_router_systemone_decision_model(tmp_path: Path):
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
        proposers=["stage_bo"],
        runtime_bindings={
            "replay_path": str(replay),
            "config_path": str(cfg),
            "internal_llm": False,
            "agent_plugins": 0,
            "decision_backend": "auto",
            "decision_model": "vllm-sr/vela3-flash",
            "router_url": "http://127.0.0.1:8899",
        },
    )
    orch = build_orchestrator(
        intent, tmp_path / "work", settings=LiveSettings.from_intent(intent)
    )
    prop = orch.registry["stage_bo"]
    assert isinstance(prop.client, LocalSystemOneClient)
    assert prop.client.model == "vllm-sr/vela3-flash"
    assert prop.client.url == "http://127.0.0.1:8899/v1/systemone"
