"""Unit tests for the RSI control plane (issue #8428)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from recipe_lab.rsi.adapters_builtin import (
    MemoryEvidence,
    PassThroughEvaluator,
    StaticInventory,
)
from recipe_lab.rsi.graduation import GraduationState, check_graduation
from recipe_lab.rsi.models import AutonomyMode, IntentSpec, VerdictResult
from recipe_lab.rsi.monitors import check_canary_monitors
from recipe_lab.rsi.orchestrator import RSIOrchestrator
from recipe_lab.rsi.seed_import import approve_and_stage


def _intent(**overrides):
    base = {
        "apiVersion": "rsi/v1alpha1",
        "kind": "IntentSpec",
        "metadata": {"name": "test"},
        "spec": {
            "profile": "quality_then_cost",
            "inventory": {
                "providers": [
                    {
                        "name": "local",
                        "base_url": "http://127.0.0.1:8000/v1",
                    }
                ]
            },
            "autonomy": {
                "mode": "shadow",
                "graduation": {
                    "require_shadow_days": 1,
                    "require_canary_successes": 1,
                    "max_rollback_rate_7d": 0.5,
                },
            },
            "redlines": {"never_route": ["blocked/model"]},
            "long_loop": {
                "proposers": ["fast", "modelrefs_ladder", "topology"],
                "topology_enabled": True,
            },
        },
    }
    base["spec"].update(overrides)
    return IntentSpec.from_mapping(base)


def test_resolve_and_plan(tmp_path: Path):
    orch = RSIOrchestrator(
        intent=_intent(),
        workdir=tmp_path,
        inventory=StaticInventory(["qwen/3b", "qwen/7b", "qwen/14b", "qwen/32b"]),
    )
    plan = orch.plan()
    assert plan["resolved_goal"]["digest"].startswith("sha256:")
    assert "qwen/3b" in plan["inventory"]["eligible"]
    assert "blocked/model" not in plan["inventory"]["eligible"]


def test_bootstrap_and_shadow_loop(tmp_path: Path):
    evidence = MemoryEvidence(
        [{"outcome": "overprovisioned"} for _ in range(5)]
        + [{"outcome": "good_fit"} for _ in range(2)]
    )
    orch = RSIOrchestrator(
        intent=_intent(),
        workdir=tmp_path,
        inventory=StaticInventory(["qwen/3b", "qwen/7b", "qwen/14b", "qwen/32b"]),
        evidence=evidence,
    )
    boot = orch.ensure_bootstrap()
    assert boot["status"] == "bootstrapped"
    result = orch.run_once()
    assert result.status in {
        "shadowed",
        "proposed",
        "observed",
        "no_feasible",
        "no_candidates",
    }
    assert result.findings
    assert any(f.class_name == "overprovisioned" for f in result.findings)


def test_graduation_fails_closed():
    intent = _intent()
    decision = check_graduation(
        intent,
        GraduationState(shadow_days=0, canary_successes=0),
        target=AutonomyMode.AUTO,
    )
    assert decision.allowed is False
    assert decision.reasons


def test_set_autonomy_auto_rejected(tmp_path: Path):
    orch = RSIOrchestrator(
        intent=_intent(),
        workdir=tmp_path,
        inventory=StaticInventory(["a", "b"]),
    )
    out = orch.set_autonomy("auto")
    assert out["status"] == "rejected"


def test_redline_never_route_in_bootstrap(tmp_path: Path):
    orch = RSIOrchestrator(
        intent=_intent(),
        workdir=tmp_path,
        inventory=StaticInventory(["ok/model", "blocked/model"]),
    )
    boot = orch.ensure_bootstrap()
    doc = boot["version"]["document"]
    refs = doc["recipes"][0]["decisions"][0]["modelRefs"]
    names = [r["model"] for r in refs]
    assert "ok/model" in names
    assert "blocked/model" not in names


def test_canary_monitors_trip_on_quality_drop():
    trips = check_canary_monitors(
        {"quality": 0.9, "error_rate": 0.01, "p95_ms": 100, "switch_rate": 0.01},
        {"quality": 0.7, "error_rate": 0.01, "p95_ms": 100, "switch_rate": 0.01},
        non_inferior_delta=0.01,
    )
    assert any(t.name == "quality_drop" for t in trips)


def test_seed_import_requires_verdict(tmp_path: Path):
    with pytest.raises(PermissionError):
        approve_and_stage({"models": {}}, tmp_path, verdict="fail")
    path = approve_and_stage({"models": {"a": 1}}, tmp_path, verdict="live_pass")
    assert path.exists()


def test_rsi_cli_init_and_plan(tmp_path: Path):
    from recipe_lab.rsi.cli import main

    intent_path = tmp_path / "intent.yaml"
    code = main(
        [
            "init",
            "--output",
            str(intent_path),
            "--autonomy",
            "shadow",
        ]
    )
    assert code == 0
    assert intent_path.exists()
    data = yaml.safe_load(intent_path.read_text())
    assert data["apiVersion"] == "rsi/v1alpha1"

    workdir = tmp_path / "state"
    # plan via orchestrator path using written intent
    orch = RSIOrchestrator(
        intent=IntentSpec.from_mapping(data),
        workdir=workdir,
        inventory=StaticInventory(["m1", "m2"]),
    )
    status = orch.status()
    assert status["autonomy"] == "shadow"


def test_promote_path_with_graduation(tmp_path: Path):
    intent = _intent()
    intent.autonomy = AutonomyMode.AUTO
    orch = RSIOrchestrator(
        intent=intent,
        workdir=tmp_path,
        inventory=StaticInventory(["cheap", "mid", "strong"]),
        evidence=MemoryEvidence([{"outcome": "overprovisioned"}] * 8),
    )
    orch.graduation_state.shadow_days = 10
    orch.graduation_state.canary_successes = 5
    orch.graduation_state.rollback_rate_7d = 0.0
    result = orch.run_once()
    assert result.status in {"promoted", "canary_failed", "shadowed", "no_feasible"}
    # With PassThroughEvaluator canary metrics are healthy -> promoted likely
    if result.status == "promoted":
        assert result.promotion and result.promotion.get("version_id")


class _Measured(PassThroughEvaluator):
    """Passes every tier, measuring the given quality, or fails replay."""

    def __init__(self, quality=0.9, fail_replay=False):
        self.quality, self.fail_replay = quality, fail_replay

    def evaluate(self, candidate, tiers, baseline, goal):
        out = super().evaluate(candidate, tiers, baseline, goal)
        for v in out:
            v.metrics["quality"] = self.quality
            if self.fail_replay and v.tier == "replay":
                v.result = VerdictResult.FAIL
        return [v for v in out if v.tier != "canary"]


def _auto(tmp_path, evaluator, mode="auto"):
    evidence = MemoryEvidence(
        [{"outcome": "overprovisioned"} for _ in range(5)]
        + [{"outcome": "good_fit"} for _ in range(2)]
    )
    zero = {"require_shadow_days": 0, "require_canary_successes": 0}
    return RSIOrchestrator(
        intent=_intent(autonomy={"mode": mode, "graduation": zero}),
        workdir=tmp_path,
        inventory=StaticInventory(["qwen/3b", "qwen/7b", "qwen/14b", "qwen/32b"]),
        evidence=evidence,
        evaluator=evaluator,
    )


def test_promotion_monitors_what_was_measured_without_a_canary(tmp_path: Path):
    """No canary verdict: the monitors compare the baseline with what replay
    measured (quality 0.80 against 0.88), not with a stand-in quality of 0.9."""
    orch = _auto(tmp_path, _Measured(quality=0.80))
    result = orch.run_once()
    assert result.status == "canary_failed", result.status
    assert "quality_drop" in result.detail


def test_the_monitors_compare_with_the_baseline_of_the_same_draw(tmp_path: Path):
    """Replay measured the active version at 0.75 beside the candidate's 0.76:
    the candidate is not compared with a stand-in baseline of 0.88."""

    class Paired(_Measured):
        def evaluate(self, candidate, tiers, baseline, goal):
            out = super().evaluate(candidate, tiers, baseline, goal)
            for v in out:
                v.metrics.update(
                    base_quality=0.75,
                    base_cost=0.05,
                    base_p95_ms=800.0,
                    base_error_rate=0.01,
                )
            return out

    result = _auto(tmp_path, Paired(quality=0.76)).run_once()
    assert result.status == "promoted", (result.status, result.detail)


def test_approval_promotes_only_what_passes_again(tmp_path: Path):
    orch = _auto(tmp_path, _Measured(), mode="propose")
    proposed = orch.run_once()
    assert proposed.status == "proposed"
    before = orch.versions.get_active().id
    applied = len(orch.actuator.apply_calls)
    orch.evaluator = _Measured(fail_replay=True)
    result = orch.approve(proposed.promotion["candidate_id"])
    assert result.status == "rejected"
    assert orch.versions.get_active().id == before
    assert len(orch.actuator.apply_calls) == applied
