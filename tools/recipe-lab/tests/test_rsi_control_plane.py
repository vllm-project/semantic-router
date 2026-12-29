"""Unit tests for the RSI control plane (issue #8428)."""

from __future__ import annotations

import itertools
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from recipe_lab.rsi.adapters_builtin import MemoryEvidence, StaticInventory
from recipe_lab.rsi.graduation import GraduationState, check_graduation
from recipe_lab.rsi.models import AutonomyMode, IntentSpec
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


def _promoting(tmp_path, schedule=None):
    evidence = MemoryEvidence(
        [{"outcome": "overprovisioned"} for _ in range(5)]
        + [{"outcome": "good_fit"} for _ in range(2)]
    )
    zero = {"require_shadow_days": 0, "require_canary_successes": 0}
    return RSIOrchestrator(
        intent=_intent(
            autonomy={"mode": "auto", "graduation": zero, "schedule": schedule or {}}
        ),
        workdir=tmp_path,
        inventory=StaticInventory(["qwen/3b", "qwen/7b", "qwen/14b", "qwen/32b"]),
        evidence=evidence,
    )


def test_a_second_process_on_the_workdir_is_refused(tmp_path: Path):
    import fcntl

    from recipe_lab.rsi.orchestrator import WorkdirBusy

    orch = _promoting(tmp_path)
    with (tmp_path / ".lock").open("a") as held:  # another process's hold
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(WorkdirBusy):
            orch.run_once()
        with pytest.raises(WorkdirBusy):
            orch.rollback()
    assert orch.run_once().status


def test_shadow_days_count_the_time_since_shadowing_passed(tmp_path: Path):
    """Two days after the first shadow pass are two days, however often the
    loop ran in between, not one hour per round."""
    import time

    evidence = MemoryEvidence([{"outcome": "overprovisioned"} for _ in range(5)])
    orch = RSIOrchestrator(
        intent=_intent(),
        workdir=tmp_path,
        inventory=StaticInventory(["qwen/3b", "qwen/7b", "qwen/14b", "qwen/32b"]),
        evidence=evidence,
    )
    orch.graduation_state.shadow_since = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 2 * 86400)
    )
    assert orch.run_once().status == "shadowed"
    assert 1.99 < orch.graduation_state.shadow_days < 2.01
    again = RSIOrchestrator(intent=_intent(), workdir=tmp_path)
    assert again.graduation_state.shadow_since == orch.graduation_state.shadow_since


def test_the_daily_promotion_limit_holds_across_a_restart(tmp_path: Path):
    limit = {"max_promotions_per_day": 1}
    first = _promoting(tmp_path, schedule=limit)
    assert first.run_once().status == "promoted"
    restarted = _promoting(tmp_path, schedule=limit)
    assert restarted.run_once().status == "rate_limited"


def test_a_running_loop_takes_the_saved_intent(tmp_path: Path):
    from recipe_lab.rsi.cli import _persist_autonomy, _reload_intent

    orch = _promoting(tmp_path)
    path = tmp_path / "intent.yaml"
    path.write_text(yaml.safe_dump(orch.intent.to_dict()))
    _persist_autonomy(path, "shadow")
    started = orch.intent
    saved = IntentSpec.from_mapping(yaml.safe_load(path.read_text()))
    out = _reload_intent(orch, saved, started)
    assert orch.intent.autonomy == AutonomyMode.SHADOW and "restart_needed" not in out
    saved.runtime_bindings = {"router_mgmt_url": "http://other:8080"}
    assert "restart_needed" in _reload_intent(orch, saved, started)


def test_promotions_another_process_made_count_today(tmp_path: Path):
    limit = {"max_promotions_per_day": 1}
    loop = _promoting(tmp_path, schedule=limit)
    other = _promoting(tmp_path, schedule=limit)
    loop.ensure_bootstrap()
    assert other.run_once().status == "promoted"
    assert loop.run_once().status == "rate_limited"
    assert loop.status()["promotions_today"] == 1


def test_an_older_shadow_state_keeps_its_days(tmp_path: Path):
    """A ledger from before shadow_since counts on from its shadow_days."""
    orch = RSIOrchestrator(intent=_intent(), workdir=tmp_path)
    orch.graduation_state.shadow_days = 2.5
    orch._shadow_clock()
    assert 2.49 < orch.graduation_state.shadow_days < 2.51
    assert orch.graduation_state.shadow_since


def test_a_reload_names_what_needs_a_restart(tmp_path):
    from recipe_lab.rsi.cli import _persist_autonomy, _reload_intent

    orch = _promoting(tmp_path)
    changed = IntentSpec.from_mapping(orch.intent.to_dict())
    changed.redlines.never_route = ["qwen/32b"]
    out = _reload_intent(orch, changed, orch.intent)
    assert "redlines" in out["restart_needed"]
    path = tmp_path / "intent.yaml"
    path.write_text("metadata: {name: t}\nspec:\n  autonomy:\n")
    _persist_autonomy(path, "canary")
    assert yaml.safe_load(path.read_text())["spec"]["autonomy"] == {"mode": "canary"}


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
