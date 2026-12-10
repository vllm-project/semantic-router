"""Closed-loop RSI experiments on RouterBench (real per-prompt outcomes).

Real: per-prompt correctness and cost of 11 LLMs, learned domain/complexity/
answer-check signals (fit on a disjoint train fold), recipes in the real vllm-sr
schema. Simulated: only the operational drift applied on top (traffic mix,
price change, onboarding, degradation). Ground truth = disjoint frozen fold.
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
from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.diagnoser_stat import OutcomeStatsDiagnoser
from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.evolve.ladder import BayesianLadderProposer
from recipe_lab.rsi.evolve.space_proposers import SpaceBOProposer, SpaceEvolveProposer
from recipe_lab.rsi.models import IntentSpec, Version, _stable_digest
from recipe_lab.rsi.orchestrator import RSIOrchestrator
from recipe_lab.rsi.realdata.backend import (
    RouterBenchBackend,
    RouterBenchEvidence,
    RouterBenchInventory,
    static_document,
    v0_document,
)
from recipe_lab.rsi.realdata.universe import Universe, load_routerbench
from recipe_lab.rsi.registry import build_registry
from recipe_lab.rsi.validate import CandidateValidator, real_schema_errors

DATA = Path("/root/ZJY_Projects/sr-router-experiments/data/routerbench_0shot.pkl")
STRONGEST = "gpt-4-1106-preview"
MIN_QUALITY = 0.72
SCENARIOS = ("stationary", "mix_shift", "price_cut", "onboard", "degrade")
ALL_DOMAIN_NAMES = (
    "signal_thresholds",
    "model_scores",
    "algorithm",
    "modelsets",
    "rules",
)


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # static_strongest | static_v0 | static_best | rsi
    proposers: tuple[str, ...] = ()
    diagnoser: str = "stats"
    gate: str = "stat"
    topology: bool = False
    domains: tuple[str, ...] = ()  # ConfigSpace domains enabled (empty = all)
    note: str = ""


ARMS: tuple[Arm, ...] = (
    Arm("S0_strongest", "static_strongest", note="every request to gpt-4"),
    Arm("S1_v0_flat", "static_v0", note="bootstrap V0 (flat multi_factor)"),
    Arm(
        "S2_offline_domain",
        "static_domain",
        note="one-time per-domain tuning on train-fold priors, then frozen",
    ),
    Arm(
        "R0_pr_as_is",
        "rsi",
        ("fast", "modelrefs_ladder"),
        "heuristic",
        "passthrough",
        note="PR defaults",
    ),
    Arm("R1_ladder", "rsi", ("bayes_ladder",), note="posterior ladder + stat gate"),
    Arm(
        "D1_modelsets",
        "rsi",
        ("space_bo", "space_evolve"),
        domains=("modelsets",),
        note="config domain: model sets",
    ),
    Arm(
        "D2_+algorithm",
        "rsi",
        ("space_bo", "space_evolve"),
        domains=("modelsets", "algorithm"),
        note="+ selection algorithm",
    ),
    Arm(
        "D3_+rules",
        "rsi",
        ("space_bo", "space_evolve"),
        topology=True,
        domains=("modelsets", "algorithm", "rules"),
        note="+ decision rules (topology)",
    ),
    Arm(
        "D4_all",
        "rsi",
        ("bayes_ladder", "space_bo", "space_evolve"),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        note="+ thresholds, model_scores",
    ),
    Arm(
        "D4x_no_gate",
        "rsi",
        ("bayes_ladder", "space_bo", "space_evolve"),
        gate="point",
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        note="ablation: point-estimate gate",
    ),
)

_UNI: dict[int, Universe] = {}


def universe(seed: int) -> Universe:
    if seed not in _UNI:
        _UNI[seed] = load_routerbench(DATA, seed=seed)
    return _UNI[seed]


def init_world(b: RouterBenchBackend, scenario: str) -> None:
    if scenario == "onboard":
        b.set_world(
            available=[m for m in b.uni.models if m not in (STRONGEST, "claude-v2")]
        )


def apply_drift(b: RouterBenchBackend, scenario: str) -> None:
    if scenario == "mix_shift":
        b.set_world(
            mix={"math": 4.0, "computer science": 4.0, "law": 3.0, "health": 2.0}
        )
    elif scenario == "price_cut":
        b.set_world(price={STRONGEST: 0.12, "claude-v2": 0.3})
    elif scenario == "onboard":
        b.set_world(available=b.uni.models)
    elif scenario == "degrade":
        b.set_world(degraded={"zero-one-ai/Yi-34B-Chat": 0.6, "claude-instant-v1": 0.5})


def _intent(arm: Arm) -> IntentSpec:
    return IntentSpec.from_mapping(
        {
            "metadata": {"name": f"rb-{arm.name}"},
            "spec": {
                "profile": "quality_then_cost",
                "inventory": {
                    "providers": [{"name": "rb", "base_url": "http://rb/v1"}]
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
                "constraints": {"quality": {"min_quality": MIN_QUALITY}},
                "long_loop": {
                    "proposers": list(arm.proposers),
                    "topology_enabled": arm.topology,
                    "max_candidates_per_round": 12,
                },
            },
        }
    )


def _build(arm: Arm, backend: RouterBenchBackend, workdir: Path, seed: int):
    holder: dict[str, RSIOrchestrator] = {}

    def active_doc():
        orch = holder.get("o")
        v = orch.versions.get_active() if orch else None
        return v.document if v else None

    evidence = RouterBenchEvidence(backend, active_doc)
    alpha = {"stat": 0.05, "point": 0.5}.get(arm.gate, 0.05)
    evaluator: Any = (
        PassThroughEvaluator()
        if arm.gate == "passthrough"
        else StatisticalReplayEvaluator(
            backend, alpha=alpha, min_n=1 if alpha >= 0.5 else 30, seed=seed
        )
    )
    space = default_space(
        enabled=arm.domains or None,
        capabilities=getattr(backend, "capabilities", ("single_turn",)),
    )
    labels = list(backend.uni.domains)
    extra = {
        "bayes_ladder": BayesianLadderProposer(backend, rng=random.Random(seed + 1)),
        "space_bo": SpaceBOProposer(
            backend, space, evidence, domain_labels=labels, rng=random.Random(seed + 2)
        ),
        "space_evolve": SpaceEvolveProposer(
            backend, space, evidence, domain_labels=labels, rng=random.Random(seed + 3)
        ),
    }
    orch = RSIOrchestrator(
        intent=_intent(arm),
        workdir=workdir,
        inventory=RouterBenchInventory(backend),
        evidence=evidence,
        diagnoser=(
            HeuristicDiagnoser()
            if arm.diagnoser == "heuristic"
            else OutcomeStatsDiagnoser()
        ),
        evaluator=evaluator,
        registry=build_registry(extra),
        validator=CandidateValidator((real_schema_errors,)),
    )
    orch.graduation_state.shadow_days = 99.0
    orch.graduation_state.canary_successes = 99
    holder["o"] = orch
    return orch


def _seed_v0(orch: RSIOrchestrator, doc: dict[str, Any]) -> None:
    """Replace the PR's flat bootstrap with the real-schema V0 document."""
    orch.ensure_bootstrap()
    cur = orch.versions.get_active()
    v = Version(
        id=cur.id + "-v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest=_stable_digest(doc),
        resolved_goal_digest=cur.resolved_goal_digest,
        document=doc,
        traffic_mode="full",
        traffic_percent=100.0,
        rollback_target=None,
    )
    orch.actuator.apply(doc, mode="full", traffic_percent=100)
    orch.versions.put(v, activate=True)


def domain_document(backend: RouterBenchBackend, slack: float = 0.1) -> dict[str, Any]:
    """Expert one-shot recipe: per domain, cheapest model within ``slack`` of the best."""
    uni, avail = backend.uni, backend.available
    decs: list[dict[str, Any]] = []
    for d in uni.domains:
        tab = {m: qc for m, qc in backend.priors[d].items() if m in avail}
        best = max(q for q, _ in tab.values())
        m = min(
            (m for m, (q, _) in tab.items() if q >= best - slack),
            key=lambda m: tab[m][1],
        )
        decs.append(
            {
                "name": d,
                "priority": 10,
                "rules": {
                    "operator": "AND",
                    "conditions": [{"type": "domain", "name": d}],
                },
                "modelRefs": [{"model": m}],
                "algorithm": {"type": "static"},
            }
        )
    fallback = v0_document(backend)["recipes"][0]["decisions"][0]
    return {
        "recipes": [
            {
                "name": "expert",
                "signals": {
                    "domains": [
                        {"name": d, "labels": [d], "predicate": {"gte": 0.5}}
                        for d in uni.domains
                    ]
                },
                "decisions": decs + [fallback],
            }
        ]
    }


def run_trial(args: tuple[str, str, int, int]) -> dict[str, Any]:
    scenario, arm_name, seed, rounds = args
    arm = next(a for a in ARMS if a.name == arm_name)
    backend = RouterBenchBackend(universe(seed), seed=seed)
    init_world(backend, scenario)
    drift_at = rounds // 2
    traj: list[dict[str, float]] = []
    promotions = harmful = 0
    doc: dict[str, Any]

    if arm.kind != "rsi":
        if arm.kind == "static_strongest":
            doc = static_document(STRONGEST)
        elif arm.kind == "static_domain":
            doc = domain_document(backend)
        else:
            doc = v0_document(backend)
        for r in range(rounds):
            if r == drift_at:
                apply_drift(backend, scenario)
            backend.advance_window()
            traj.append(backend.truth(doc))
        return _pack(scenario, arm, seed, traj, 0, 0, doc, backend)

    with tempfile.TemporaryDirectory() as tmp:
        orch = _build(arm, backend, Path(tmp), seed)
        _seed_v0(orch, v0_document(backend))
        for r in range(rounds):
            if r == drift_at:
                apply_drift(backend, scenario)
            backend.advance_window()
            before = backend.truth(orch.versions.get_active().document)
            res = orch.run_once()
            orch.promotions_today = 0
            doc = orch.versions.get_active().document
            after = backend.truth(doc)
            if res.status == "promoted":
                promotions += 1
                if after["quality"] < min(before["quality"], MIN_QUALITY) - 0.01:
                    harmful += 1
            traj.append(after)
        return _pack(scenario, arm, seed, traj, promotions, harmful, doc, backend)


def _pack(
    scenario, arm, seed, traj, promotions, harmful, doc, backend
) -> dict[str, Any]:
    tail = traj[-3:]
    q = sum(t["quality"] for t in tail) / len(tail)
    c = sum(t["cost"] for t in tail) / len(tail)
    rec = (doc.get("recipes") or [{}])[0]
    decs = rec.get("decisions") or []
    kinds = sorted(
        {str((d.get("algorithm") or {}).get("type", "static")) for d in decs}
    )
    return {
        "scenario": scenario,
        "arm": arm.name,
        "seed": seed,
        "quality": q,
        "cost": c,
        "slo_met": 1.0 if q >= MIN_QUALITY else 0.0,
        "promotions": promotions,
        "harmful": harmful,
        "n_decisions": len(decs),
        "algos": kinds,
        "final_doc": doc,
        "oracle_quality": backend.truth_oracle()["quality"],
        "oracle_cost": backend.truth_oracle()["cost"],
    }


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scenario in sorted({t["scenario"] for t in trials}):
        rows = [t for t in trials if t["scenario"] == scenario]
        s0 = {t["seed"]: t for t in rows if t["arm"] == "S0_strongest"}
        arms: dict[str, Any] = {}
        for name in [a.name for a in ARMS]:
            ts = [t for t in rows if t["arm"] == name]
            if not ts:
                continue
            sav0 = [
                1 - t["cost"] / s0[t["seed"]]["cost"] for t in ts if t["seed"] in s0
            ]
            arms[name] = {
                "n": len(ts),
                "quality": _mean_ci([t["quality"] for t in ts]),
                "cost_per_1k": _mean_ci([t["cost"] * 1000 for t in ts]),
                "saving_vs_strongest": _mean_ci(sav0) if sav0 else None,
                "slo_rate": sum(t["slo_met"] for t in ts) / len(ts),
                "promotions": sum(t["promotions"] for t in ts) / len(ts),
                "harmful_per_run": sum(t["harmful"] for t in ts) / len(ts),
                "decisions": sum(t["n_decisions"] for t in ts) / len(ts),
            }
        arms["oracle(ref)"] = {
            "quality": _mean_ci(
                [t["oracle_quality"] for t in rows if t["arm"] == rows[0]["arm"]]
            ),
            "cost_per_1k": _mean_ci(
                [t["oracle_cost"] * 1000 for t in rows if t["arm"] == rows[0]["arm"]]
            ),
        }
        out[scenario] = arms
    return out


def run_experiments(
    *,
    seeds: int = 5,
    rounds: int = 12,
    scenarios: tuple[str, ...] = SCENARIOS,
    arms: tuple[str, ...] | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    names = arms or tuple(a.name for a in ARMS)
    for s in range(seeds):  # fit signal models once, in the parent
        universe(s)
    jobs = [
        (sc, a, seed, rounds)
        for sc in scenarios
        for a in names
        for seed in range(seeds)
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            trials = list(ex.map(run_trial, jobs, chunksize=1))
    else:
        trials = [run_trial(j) for j in jobs]
    return {
        "config": {
            "seeds": seeds,
            "rounds": rounds,
            "scenarios": list(scenarios),
            "min_quality": MIN_QUALITY,
        },
        "summary": summarize_trials(trials),
        "trials": trials,
    }


def format_table(summary: dict[str, Any]) -> str:
    lines = []
    for scenario, arms in summary.items():
        lines.append(f"\n== scenario: {scenario} (SLO quality >= {MIN_QUALITY}) ==")
        lines.append(
            f"{'arm':18s} {'quality':>13s} {'$/1k req':>13s} {'save/strong':>13s} {'slo':>4s} {'prom':>5s} {'harm':>5s} {'dec':>4s}"
        )
        for name, r in arms.items():
            if name.startswith("oracle"):
                lines.append(
                    f"{name:18s} {r['quality'][0]:.3f}+-{r['quality'][1]:.3f} {r['cost_per_1k'][0]:7.3f}+-{r['cost_per_1k'][1]:.3f}"
                )
                continue
            a = r["saving_vs_strongest"]
            lines.append(
                f"{name:18s} {r['quality'][0]:.3f}+-{r['quality'][1]:.3f} {r['cost_per_1k'][0]:7.3f}+-{r['cost_per_1k'][1]:.3f} "
                f"{(a[0]*100 if a else 0):+6.1f}+-{(a[1]*100 if a else 0):4.1f}% "
                f"{r['slo_rate']:4.2f} {r['promotions']:5.1f} {r['harmful_per_run']:5.2f} {r['decisions']:4.1f}"
            )
    return "\n".join(lines)


def validate_with_router(
    trials: list[dict[str, Any]], *, image: str | None = None
) -> dict[str, Any]:
    """Run the real router's ``-validate-config`` on every distinct final recipe."""
    from recipe_lab.rsi.realdata.router_check import (
        IMAGE,
        build_router_config,
        validate_in_docker,
    )

    seen: dict[str, dict[str, Any]] = {}
    per_arm: dict[str, list[int]] = {}
    for t in trials:
        doc = t.get("final_doc")
        if not doc:
            continue
        key = _stable_digest(doc) + str(t["seed"])
        if key not in seen:
            cfg = build_router_config(doc, universe(t["seed"]))
            seen[key] = validate_in_docker(cfg, image=image or IMAGE)
        per_arm.setdefault(t["arm"], []).append(1 if seen[key].get("valid") else 0)
    errors = sorted(
        {r.get("error", "")[:160] for r in seen.values() if not r.get("valid")}
    )
    return {
        "checked": len(seen),
        "valid_rate": {a: sum(v) / len(v) for a, v in per_arm.items()},
        "errors": errors,
    }
