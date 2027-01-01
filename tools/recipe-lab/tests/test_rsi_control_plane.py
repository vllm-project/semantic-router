"""Unit tests for the RSI control plane (issue #8428)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from recipe_lab.rsi.adapters_builtin import (
    MemoryActuator,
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


class _Refusing(MemoryActuator):
    """Deploys the bootstrap, then refuses every full or canary apply."""

    def __init__(self):
        super().__init__()
        self.refuse = False

    def apply(self, document, **kw):
        out = super().apply(document, **kw)
        if self.refuse and kw["mode"] != "shadow":
            return {"status": "applied_reload_failed"}
        return out


class _Tiers(PassThroughEvaluator):
    def __init__(self):
        self.asked = []

    def evaluate(self, candidate, tiers, baseline, goal):
        self.asked.append(list(tiers))
        return super().evaluate(candidate, tiers, baseline, goal)


def _orch(tmp_path, mode="auto", graduation=None, **kw):
    evidence = MemoryEvidence(
        [{"outcome": "overprovisioned"} for _ in range(5)]
        + [{"outcome": "good_fit"} for _ in range(2)]
    )
    zero = {"require_shadow_days": 0, "require_canary_successes": 0}
    return RSIOrchestrator(
        intent=_intent(autonomy={"mode": mode, "graduation": graduation or zero}),
        workdir=tmp_path,
        inventory=StaticInventory(["qwen/3b", "qwen/7b", "qwen/14b", "qwen/32b"]),
        evidence=evidence,
        **kw,
    )


def test_a_version_the_actuator_did_not_deploy_never_becomes_active(tmp_path):
    actuator = _Refusing()
    orch = _orch(tmp_path, actuator=actuator)
    before = orch.ensure_bootstrap()["version"]["id"]
    actuator.refuse = True
    result = orch.run_once()
    assert result.status == "apply_failed", result.status
    assert orch.versions.get_active().id == before
    assert orch.ledger.list(kind="promotion.failed")
    assert not orch.ledger.list(kind="promotion.applied")


def test_rollback_deploys_the_target_and_reports_a_failed_deploy(tmp_path):
    actuator = _Refusing()
    orch = _orch(tmp_path, actuator=actuator)
    orch.ensure_bootstrap()
    assert orch.run_once().status == "promoted"
    promoted = orch.versions.get_active()
    actuator.refuse = True
    out = orch.rollback()
    assert out["status"] == "error"
    assert orch.versions.get_active().id == promoted.id
    actuator.refuse = False
    out = orch.rollback()
    assert out == {"status": "ok", "active": promoted.rollback_target}
    # no RSI version id reaches the actuator's rollback, which the Router's own
    # rollback API would refuse
    assert actuator.rollback_calls == []
    assert actuator.apply_calls[-1]["mode"] == "full"


def test_live_tiers_wait_for_graduation(tmp_path):
    evaluator = _Tiers()
    orch = _orch(
        tmp_path,
        graduation={"require_shadow_days": 3, "require_canary_successes": 3},
        evaluator=evaluator,
    )
    result = orch.run_once()
    assert result.status == "blocked_by_graduation"
    assert evaluator.asked and all(
        "live" not in t and "canary" not in t for t in evaluator.asked
    )


def test_a_rollback_with_no_target_exits_one(tmp_path, capsys):
    from recipe_lab.rsi.cli import main

    intent = tmp_path / "intent.yaml"
    intent.write_text(yaml.safe_dump(_intent().to_dict()))
    code = main(["rollback", "--intent", str(intent), "--workdir", str(tmp_path / "w")])
    assert code == 1
    assert '"status": "error"' in capsys.readouterr().out


def test_a_failed_bootstrap_ends_the_round_instead_of_crashing(tmp_path):
    actuator = _Refusing()
    actuator.refuse = True
    result = _orch(tmp_path, actuator=actuator).run_once()
    assert result.status == "apply_failed"


def test_a_refusing_router_is_a_failed_deploy_not_a_crash(tmp_path):
    class Raising(MemoryActuator):
        def apply(self, document, **kw):
            if self.apply_calls:
                raise RuntimeError("409 config changed")
            return super().apply(document, **kw)

    orch = _orch(tmp_path, actuator=Raising())
    orch.ensure_bootstrap()
    assert orch.run_once().status == "apply_failed"


def test_an_auto_intent_runs_as_canary_until_it_has_its_canary_successes(tmp_path):
    orch = _orch(
        tmp_path,
        graduation={"require_shadow_days": 0, "require_canary_successes": 1},
    )
    result = orch.run_once()
    assert result.status == "promoted" and result.promotion["mode"] == "canary"
    assert orch.graduation_state.canary_successes == 1
    assert orch.run_once().promotion["mode"] == "full"


def test_a_failed_reload_puts_the_previous_file_back(tmp_path):
    from recipe_lab.rsi.live.actuator import FileActuator

    path = tmp_path / "active.yaml"
    a = FileActuator(path, reload_command="exit 1")
    a.apply({"recipes": [{"name": "one"}]})
    out = a.apply({"recipes": [{"name": "two"}]})
    assert out["status"] == "applied_reload_failed"
    assert yaml.safe_load(path.read_text())["recipes"][0]["name"] == "one"


def test_a_canary_that_failed_to_reload_puts_the_live_config_back(tmp_path):
    """The canary is written over the live file, whose .prev is one version older."""
    from recipe_lab.rsi.live.actuator import FileActuator
    from recipe_lab.rsi.live.renderer import RECIPE_NAME

    def recipe(model):
        decision = {"name": "d", "modelRefs": [{"model": model}]}
        return {"recipes": [{"name": RECIPE_NAME, "decisions": [decision]}]}

    path = tmp_path / "active.yaml"
    a = FileActuator(path)
    a.apply(recipe("old"))
    a.apply(recipe("live"))
    live = path.read_text()
    a.reload_command = "exit 1"
    out = a.apply(
        recipe("new"), mode="canary", traffic_percent=5, base_document=recipe("live")
    )
    assert out["status"] == "applied_reload_failed"
    assert path.read_text() == live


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


def test_a_loop_keeps_the_graduation_another_process_saved(tmp_path: Path):
    """The loop was started first, so its own copy of the state is older."""
    loop, other = _promoting(tmp_path), _promoting(tmp_path)
    loop.ensure_bootstrap()
    other.graduation_state.shadow_since = since = "2026-12-01T00:00:00Z"
    assert other.run_once().status == "promoted"
    assert other.graduation_state.canary_successes == 1
    assert loop.run_once().status == "promoted"
    saved = _promoting(tmp_path).graduation_state
    assert (saved.shadow_since, saved.canary_successes) == (since, 2)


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
