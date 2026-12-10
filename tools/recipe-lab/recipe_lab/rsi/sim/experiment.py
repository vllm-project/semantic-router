"""Closed-loop experiments: static recipes vs RSI control-plane variants on SimWorld.

Every RSI arm drives the real ``RSIOrchestrator`` (autonomy=auto with
graduation pre-satisfied, so the gate/canary/rollback path is exercised);
only providers, the replay bank and ground truth are simulated.
Ground truth (frozen_test) is read by the harness only.
"""

from __future__ import annotations

import math
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe_lab.rsi.adapters_builtin import HeuristicDiagnoser, PassThroughEvaluator
from recipe_lab.rsi.diagnoser_stat import OutcomeStatsDiagnoser
from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.evolve.ladder import BayesianLadderProposer
from recipe_lab.rsi.evolve.search import EvolutionaryRecipeProposer
from recipe_lab.rsi.evolve.threshold_bo import ThresholdBOProposer
from recipe_lab.rsi.models import IntentSpec
from recipe_lab.rsi.orchestrator import RSIOrchestrator
from recipe_lab.rsi.registry import build_registry
from recipe_lab.rsi.sim.backend import SimEvidence, SimInventory, SimReplayBackend
from recipe_lab.rsi.sim.world import SimWorld

TUNABLE = {"param": "selection.margin", "lo": -0.35, "hi": 0.45, "init": 0.0}


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # static_strongest | static_flat | rsi
    proposers: tuple[str, ...] = ()
    diagnoser: str = "stats"  # stats | heuristic
    gate: str = "stat"  # stat | point | passthrough
    topology: bool = False
    note: str = ""


ARMS: tuple[Arm, ...] = (
    Arm(
        "A0_static_strongest",
        "static_strongest",
        note="operator default: everything to the strongest model",
    ),
    Arm("A1_static_flat", "static_flat", note="bootstrap V0, no evolution"),
    Arm(
        "A2_pr_as_is",
        "rsi",
        ("fast", "modelrefs_ladder"),
        "heuristic",
        "passthrough",
        note="PR defaults: heuristic ladder + pass-through evaluator",
    ),
    Arm(
        "A3_heuristic_replay",
        "rsi",
        ("fast", "modelrefs_ladder"),
        "heuristic",
        "point",
        note="heuristic ladder + real replay, point-estimate gate",
    ),
    Arm(
        "A4_bayes_ladder",
        "rsi",
        ("bayes_ladder",),
        "stats",
        "stat",
        note="posterior-ranked ladder + non-inferiority gate",
    ),
    Arm(
        "A5_plus_bo",
        "rsi",
        ("bayes_ladder", "threshold_bo"),
        "stats",
        "stat",
        note="A4 + Bayesian optimization of tunables",
    ),
    Arm(
        "A6_plus_evolve",
        "rsi",
        ("bayes_ladder", "threshold_bo", "evolve"),
        "stats",
        "stat",
        True,
        "A5 + Pareto evolution incl. topology",
    ),
    Arm(
        "A8_ceiling",
        "ceiling",
        note="reference: evolution run directly on frozen_test (not deployable)",
    ),
    Arm(
        "A6x_no_gate",
        "rsi",
        ("bayes_ladder", "threshold_bo", "evolve"),
        "stats",
        "point",
        True,
        "ablation: A6 with point-estimate gate",
    ),
)

SCENARIOS = ("stationary", "miscal", "degrade", "onboard")
MIN_QUALITY = 0.62  # absolute SLO floor; recovery mode below it
MISCAL_INIT = -0.30  # initial margin is far too conservative in this scenario


def _intent(arm: Arm, scenario: str = "stationary") -> IntentSpec:
    tun = dict(TUNABLE, init=MISCAL_INIT) if scenario == "miscal" else TUNABLE
    return IntentSpec.from_mapping(
        {
            "metadata": {"name": f"sim-{arm.name}"},
            "spec": {
                "profile": "quality_then_cost",
                "inventory": {
                    "providers": [{"name": "sim", "base_url": "http://sim/v1"}]
                },
                "autonomy": {
                    "mode": "auto",
                    "schedule": {"max_promotions_per_day": 4},
                    "graduation": {
                        "require_shadow_days": 0,
                        "require_canary_successes": 0,
                        "max_rollback_rate_7d": 1.0,
                    },
                },
                "constraints": {
                    "quality": {"min_quality": MIN_QUALITY},
                    "latency": {"p95_blowup": 3.0},
                },
                "long_loop": {
                    "proposers": list(arm.proposers),
                    "topology_enabled": arm.topology,
                    "tunables": [tun],
                    "max_candidates_per_round": 12,
                },
            },
        }
    )


def static_doc(models: list[str], margin: float = 0.0) -> dict[str, Any]:
    return {
        "recipes": [
            {
                "name": "rsi_bootstrap",
                "decisions": [
                    {
                        "name": "default",
                        "modelRefs": [{"model": m} for m in models],
                        "selection": {"margin": margin},
                    }
                ],
            }
        ],
        "metadata": {
            "rsi": {"tunables": [{k: TUNABLE[k] for k in ("param", "lo", "hi")}]}
        },
    }


def _apply_drift(world: SimWorld, scenario: str) -> None:
    if scenario == "degrade":
        world.degrade("m/large", 0.25)
        world.degrade("m/mid", 0.15)
    elif scenario == "onboard":
        world.onboard("m/new")


def _build_orchestrator(
    arm: Arm,
    world: SimWorld,
    backend: SimReplayBackend,
    workdir: Path,
    seed: int,
    scenario: str = "stationary",
):
    holder: dict[str, RSIOrchestrator] = {}

    def active_doc():
        orch = holder.get("o")
        v = orch.versions.get_active() if orch else None
        return v.document if v else None

    evidence = SimEvidence(backend, active_doc)
    alpha = {"stat": 0.05, "point": 0.5}.get(arm.gate, 0.05)
    evaluator: Any = (
        PassThroughEvaluator()
        if arm.gate == "passthrough"
        else StatisticalReplayEvaluator(
            backend, alpha=alpha, min_n=1 if alpha >= 0.5 else 30, seed=seed
        )
    )
    extra: dict[str, Any] = {
        "bayes_ladder": BayesianLadderProposer(backend, rng=random.Random(seed + 1)),
        "threshold_bo": ThresholdBOProposer(backend, rng=random.Random(seed + 2)),
        "evolve": EvolutionaryRecipeProposer(
            backend, evidence, rng=random.Random(seed + 3)
        ),
    }
    orch = RSIOrchestrator(
        intent=_intent(arm, scenario),
        workdir=workdir,
        inventory=SimInventory(world),
        evidence=evidence,
        diagnoser=(
            HeuristicDiagnoser()
            if arm.diagnoser == "heuristic"
            else OutcomeStatsDiagnoser()
        ),
        evaluator=evaluator,
        registry=build_registry(extra),
    )
    orch.graduation_state.shadow_days = 99.0
    orch.graduation_state.canary_successes = 99
    holder["o"] = orch
    return orch


def run_trial(args: tuple[str, str, int, int]) -> dict[str, Any]:
    scenario, arm_name, seed, rounds = args
    arm = next(a for a in ARMS if a.name == arm_name)
    world = SimWorld()
    backend = SimReplayBackend(world, seed=seed)
    drift_at = rounds // 2
    traj: list[dict[str, float]] = []
    promotions = harmful = 0
    names = [m.name for m in sorted(world.models, key=lambda m: m.cost)]

    if arm.kind == "ceiling":
        for r in range(rounds):
            if r == drift_at:
                _apply_drift(world, scenario)
            backend.advance_window()
        margin = MISCAL_INIT if scenario == "miscal" else 0.0
        doc = _ceiling_doc(world, backend, names, margin, seed)
        t = backend.truth(doc)
        return _pack(scenario, arm, seed, [t] * rounds, 0, 0, doc, world, backend)

    if arm.kind != "rsi":
        margin = MISCAL_INIT if scenario == "miscal" else 0.0
        doc = static_doc(["m/xl"] if arm.kind == "static_strongest" else names, margin)
        for r in range(rounds):
            if r == drift_at:
                _apply_drift(world, scenario)
            backend.advance_window()
            if arm.kind == "static_flat" and scenario == "onboard" and r >= drift_at:
                pass  # a static recipe does not pick up new models: that is the point
            traj.append(backend.truth(doc))
        return _pack(scenario, arm, seed, traj, 0, 0, doc, world, backend)

    with tempfile.TemporaryDirectory() as tmp:
        orch = _build_orchestrator(arm, world, backend, Path(tmp), seed, scenario)
        orch.ensure_bootstrap()
        for r in range(rounds):
            if r == drift_at:
                _apply_drift(world, scenario)
            backend.advance_window()
            before_doc = orch.versions.get_active().document
            before = backend.truth(before_doc)
            res = orch.run_once()
            orch.promotions_today = 0
            doc = orch.versions.get_active().document
            after = backend.truth(doc)
            if res.status == "promoted":
                promotions += 1
                if after["quality"] < before["quality"] - 0.01:
                    harmful += 1
            traj.append(after)
        return _pack(
            scenario, arm, seed, traj, promotions, harmful, doc, world, backend
        )


def _ceiling_doc(
    world: SimWorld,
    backend: SimReplayBackend,
    names: list[str],
    margin: float,
    seed: int,
) -> dict[str, Any]:
    from recipe_lab.rsi.evolve.engine import EvolutionEngine
    from recipe_lab.rsi.evolve.operators import RecipeOperators
    from recipe_lab.rsi.models import _stable_digest

    all_names = [m.name for m in sorted(world.models, key=lambda m: m.cost)]
    flat = static_doc(all_names, margin)
    floor = backend.truth(flat)["quality"] - 0.01
    ops = RecipeOperators(
        models=all_names,
        cost_order=all_names,
        domains=[d.name for d in world.domains],
        allow_topology=True,
    )

    def evaluate(doc):
        m = backend.truth(doc)
        return (m["quality"], -m["cost"]), m["quality"] >= floor

    eng = EvolutionEngine(
        mutate=ops.mutate,
        evaluate=evaluate,
        key=_stable_digest,
        rng=random.Random(seed + 99),
        pop_size=12,
        offspring=16,
        generations=14,
        max_evaluations=400,
    )
    res = eng.run([flat, static_doc(["m/xl"], margin)])
    feas = [s for s in res.archive.values() if s.feasible]
    return max(feas, key=lambda s: s.objectives[1]).genome if feas else flat


def _pack(
    scenario, arm, seed, traj, promotions, harmful, doc, world, backend
) -> dict[str, Any]:
    tail = traj[-3:]
    return {
        "scenario": scenario,
        "arm": arm.name,
        "seed": seed,
        "quality": sum(t["quality"] for t in tail) / len(tail),
        "cost": sum(t["cost"] for t in tail) / len(tail),
        "final_quality": traj[-1]["quality"],
        "final_cost": traj[-1]["cost"],
        "slo_met": (
            1.0 if sum(t["quality"] for t in tail) / len(tail) >= MIN_QUALITY else 0.0
        ),
        "promotions": promotions,
        "harmful": harmful,
        "n_decisions": len((doc.get("recipes") or [{}])[0].get("decisions") or []),
    }


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def summarize_trials(
    trials: list[dict[str, Any]], baseline_arm: str = "A1_static_flat"
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scenario in sorted({t["scenario"] for t in trials}):
        rows = [t for t in trials if t["scenario"] == scenario]
        base = {t["seed"]: t for t in rows if t["arm"] == baseline_arm}
        arms: dict[str, Any] = {}
        for name in [a.name for a in ARMS]:
            ts = [t for t in rows if t["arm"] == name]
            if not ts:
                continue
            q = _mean_ci([t["quality"] for t in ts])
            c = _mean_ci([t["cost"] for t in ts])
            sav = [
                1 - t["cost"] / base[t["seed"]]["cost"] for t in ts if t["seed"] in base
            ]
            dq = [
                t["quality"] - base[t["seed"]]["quality"]
                for t in ts
                if t["seed"] in base
            ]
            arms[name] = {
                "n": len(ts),
                "quality": q,
                "cost": c,
                "cost_saving_vs_flat": _mean_ci(sav) if sav else None,
                "dquality_vs_flat": _mean_ci(dq) if dq else None,
                "quality_ok_rate": (
                    sum(1 for x in dq if x >= -0.01) / len(dq) if dq else None
                ),
                "slo_rate": sum(t["slo_met"] for t in ts) / len(ts),
                "promotions": sum(t["promotions"] for t in ts) / len(ts),
                "harmful_per_run": sum(t["harmful"] for t in ts) / len(ts),
                "decisions": sum(t["n_decisions"] for t in ts) / len(ts),
            }
        out[scenario] = arms
    return out


def run_experiments(
    *,
    seeds: int = 8,
    rounds: int = 10,
    scenarios: tuple[str, ...] = SCENARIOS,
    workers: int = 4,
) -> dict[str, Any]:
    jobs = [
        (s, a.name, seed, rounds)
        for s in scenarios
        for a in ARMS
        for seed in range(seeds)
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            trials = list(ex.map(run_trial, jobs, chunksize=2))
    else:
        trials = [run_trial(j) for j in jobs]
    return {
        "config": {"seeds": seeds, "rounds": rounds, "scenarios": list(scenarios)},
        "summary": summarize_trials(trials),
        "trials": trials,
    }


def format_table(summary: dict[str, Any]) -> str:
    lines = []
    for scenario, arms in summary.items():
        lines.append(f"\n== scenario: {scenario} ==")
        lines.append(
            f"{'arm':26s} {'quality':>15s} {'cost':>15s} {'cost_saving':>16s} {'q_ok':>5s} {'slo':>4s} {'promo':>5s} {'harm':>5s} {'dec':>4s}"
        )
        for name, r in arms.items():
            sv = r["cost_saving_vs_flat"]
            lines.append(
                f"{name:26s} {r['quality'][0]:.3f}+-{r['quality'][1]:.3f}  {r['cost'][0]:6.3f}+-{r['cost'][1]:.3f}  "
                f"{(sv[0]*100 if sv else 0):+6.1f}+-{(sv[1]*100 if sv else 0):4.1f}%  "
                f"{(r['quality_ok_rate'] if r['quality_ok_rate'] is not None else 0):4.2f} {r['slo_rate']:4.2f} {r['promotions']:5.1f} {r['harmful_per_run']:5.2f} {r['decisions']:4.1f}"
            )
    return "\n".join(lines)
