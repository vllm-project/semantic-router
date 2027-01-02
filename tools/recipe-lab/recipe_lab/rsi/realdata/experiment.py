"""Closed-loop RSI experiments on RouterBench (real per-prompt outcomes).

Real: per-prompt correctness and cost of 11 LLMs, learned domain/complexity/
answer-check signals (fit on a disjoint train fold), recipes in the real vllm-sr
schema. Simulated: only the operational drift applied on top (traffic mix,
price change, onboarding, degradation). Ground truth = disjoint frozen fold.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe_lab.rsi.adapters_builtin import HeuristicDiagnoser, PassThroughEvaluator
from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.d3 import (
    CountingBackend,
    D3Client,
    D3ItemProposer,
    NullClient,
    RandomClient,
    RandomSpaceProposer,
    TrustBook,
)
from recipe_lab.rsi.diagnoser_stat import OutcomeStatsDiagnoser
from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.evolve.stage_bo import StageBOProposer
from recipe_lab.rsi.meta.policy import ImproverPolicy
from recipe_lab.rsi.models import IntentSpec, Version, _stable_digest
from recipe_lab.rsi.orchestrator import RSIOrchestrator
from recipe_lab.rsi.realdata.backend import (
    RouterBenchBackend,
    RouterBenchEvidence,
    RouterBenchInventory,
    static_document,
    v0_document,
)
from recipe_lab.rsi.realdata.matrix import (
    DatasetSpec,
    World,
    get_dataset,
    routerbench_world,
)
from recipe_lab.rsi.realdata.universe import Universe, load_routerbench
from recipe_lab.rsi.registry import build_registry
from recipe_lab.rsi.store import FileLedger
from recipe_lab.rsi.validate import CandidateValidator, real_schema_errors

_DATA_ROOT = os.getenv("RSI_DATA_ROOT", ".")
_DEFAULT_ROUTERBENCH = Path(_DATA_ROOT) / "routerbench" / "routerbench_0shot.pkl"
DATA = Path(os.getenv("RSI_ROUTERBENCH") or _DEFAULT_ROUTERBENCH)
STRONGEST = "gpt-4-1106-preview"
MIN_QUALITY = 0.72
BUDGET = 64
SCENARIOS = ("stationary", "mix_shift", "price_cut", "onboard", "degrade")
ALL_DOMAIN_NAMES = (
    "signal_thresholds",
    "model_scores",
    "algorithm",
    "modelsets",
    "rules",
    "plugins",
    "generic_knobs",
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
    d3: str = ""  # "" | random | zero | hybrid | null  (item-wise proposer)
    budget: int = 0  # calibration evaluations per proposer call (0 = unbudgeted)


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
    Arm(
        "R1_stage_bo",
        "rsi",
        ("stage_bo",),
        note="decision model + STAGE-BO + stat gate",
    ),
    Arm(
        "D1_modelsets",
        "rsi",
        ("stage_bo",),
        domains=("modelsets",),
        note="config domain: model sets",
    ),
    Arm(
        "D2_+algorithm",
        "rsi",
        ("stage_bo",),
        domains=("modelsets", "algorithm"),
        note="+ selection algorithm",
    ),
    Arm(
        "D3_+rules",
        "rsi",
        ("stage_bo",),
        topology=True,
        domains=("modelsets", "algorithm", "rules"),
        note="+ decision rules (topology)",
    ),
    Arm(
        "D4_all",
        "rsi",
        ("stage_bo",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        note="+ thresholds, model_scores",
    ),
    Arm(
        "D4x_no_gate",
        "rsi",
        ("stage_bo",),
        gate="point",
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        note="ablation: point-estimate gate",
    ),
    # --- strict-RSI ablation: equal evaluation budget per round ---------
    Arm(
        "X0_random_space",
        "rsi",
        ("random_space",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        note="random ConfigSpace edits",
    ),
    Arm(
        "X1_stage_bo",
        "rsi",
        ("stage_bo",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        note="semantic decision model + local STAGE-BO",
    ),
    Arm(
        "X2_random_items",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="random",
        note="same items, random answers",
    ),
    Arm(
        "X3_d3_zero",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="zero",
        note="d3 judges items",
    ),
    Arm(
        "X5_sae_refine",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="null",
        note="SAE refine path, no d3 answers",
    ),
    Arm(
        "X7_hybrid_noparams",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="hybrid_np",
        note="hybrid, d3 judges only the four policy items",
    ),
    Arm(
        "X6_hybrid_learn",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="learn",
        note="hybrid, d3 trust learned from gate verdicts",
    ),
    Arm(
        "X4_hybrid",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="hybrid",
        note="d3 then SAE refine",
    ),
    Arm(
        "X8_local",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="local",
        note="local judge trained from replay (no hosted d3)",
    ),
    Arm(
        "X9_student",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="student",
        note="local judge answers when sure, hosted d3 otherwise",
    ),
    Arm(
        "X10_collect",
        "rsi",
        ("d3_items",),
        topology=True,
        domains=ALL_DOMAIN_NAMES,
        budget=BUDGET,
        d3="hybrid",
        note="X4 that also records questions and replay-truth labels",
    ),
)

_UNI: dict[tuple[str, int], Universe] = {}


def dataset_spec(name: str) -> DatasetSpec:
    if name == "routerbench":  # DATA may be overridden by the CLI
        return DatasetSpec(
            name,
            lambda seed: load_routerbench(DATA, seed=seed),
            routerbench_world,
        )
    return get_dataset(name)


def universe(seed: int, dataset: str = "routerbench") -> Universe:
    k = (dataset, seed)
    if k not in _UNI:
        _UNI[k] = dataset_spec(dataset).load(seed)
    return _UNI[k]


def world_of(dataset: str, uni: Universe) -> World:
    return dataset_spec(dataset).world(uni)


def init_world(b: RouterBenchBackend, scenario: str, w: World) -> None:
    if scenario == "onboard":
        b.set_world(available=[m for m in b.uni.models if m not in w.holdout])


def apply_drift(b: RouterBenchBackend, scenario: str, w: World) -> None:
    if scenario == "mix_shift":
        weights = [4.0, 4.0, 3.0, 2.0]
        b.set_world(mix={d: weights[i] for i, d in enumerate(w.surge)})
    elif scenario == "price_cut":
        b.set_world(price=dict(w.price_cut))
    elif scenario == "onboard":
        b.set_world(available=b.uni.models)
    elif scenario == "degrade":
        b.set_world(degraded=dict(w.degrade))


def _intent(arm: Arm, w: World, opts: dict[str, Any] | None = None) -> IntentSpec:
    opts = opts or {}
    # Search uses true q↑/c↓ Pareto; profile mainly steers recovery scalarization.
    profile = str(opts.get("profile", "pareto_qc"))
    return IntentSpec.from_mapping(
        {
            "metadata": {"name": f"rb-{arm.name}"},
            "spec": {
                "profile": profile,
                "inventory": {
                    "providers": [{"name": "rb", "base_url": "http://rb/v1"}]
                },
                "autonomy": {
                    "mode": "auto",
                    "schedule": {
                        "max_promotions_per_day": int(
                            opts.get("max_promotions_per_day", 8)
                        )
                    },
                    "graduation": {
                        "require_shadow_days": 0,
                        "require_canary_successes": 0,
                        "max_rollback_rate_7d": 1.0,
                    },
                },
                "constraints": {
                    "quality": {
                        "min_quality": w.min_quality,
                        "non_inferior_delta": float(
                            opts.get("non_inferior_delta", 0.005)
                        ),
                    }
                },
                "long_loop": {
                    "proposers": list(arm.proposers),
                    "topology_enabled": arm.topology,
                    "max_candidates_per_round": 12,
                },
            },
        }
    )


def _build(
    arm: Arm,
    backend: RouterBenchBackend,
    workdir: Path,
    seed: int,
    w: World,
    opts: dict[str, Any],
    tag: str = "",
):
    holder: dict[str, RSIOrchestrator] = {}

    def active_doc():
        orch = holder.get("o")
        v = orch.versions.get_active() if orch else None
        return v.document if v else None

    evidence = RouterBenchEvidence(backend, active_doc)
    # Long-horizon default: constraints live in NSGA; orch gate stays thin.
    gate_name = str(opts.get("gate", arm.gate))
    alpha = {"stat": 0.05, "point": 0.5, "passthrough": 1.0}.get(gate_name, 0.05)
    evaluator: Any = (
        PassThroughEvaluator()
        if gate_name == "passthrough"
        else StatisticalReplayEvaluator(
            backend, alpha=alpha, min_n=1 if alpha >= 0.5 else 30, seed=seed
        )
    )
    space = default_space(
        enabled=arm.domains or None,
        capabilities=getattr(backend, "capabilities", ("single_turn",)),
    )
    labels = list(backend.uni.domains)
    cb = CountingBackend(backend)  # proposers pay for every calibration replay
    budget = (opts.get("budget") or arm.budget) if arm.budget else 0
    evolve_cap = budget or 1200
    extra: dict[str, Any] = {
        "stage_bo": StageBOProposer(
            cb,
            space,
            evidence,
            decision_backend=str(opts.get("decision_backend", "hosted_d3")),
            domain_labels=labels,
            rng=random.Random(seed + 3),
            max_evaluations=evolve_cap,
            min_bank=int(opts.get("min_bank", 512)),
            d3_model=str(opts.get("d3_model", "vllm-sr/d3-flash")),
            d3_url=opts.get("d3_url"),
            decision_every=int(opts.get("decision_every", 5)),
            max_decision_domains=int(opts.get("max_decision_domains", 10)),
            nsga_gen=int(opts.get("nsga_gen", 12)),
            max_hist=int(opts.get("max_hist", 40)),
            refit_every=int(opts.get("refit_every", 4)),
        ),
        "random_space": RandomSpaceProposer(
            cb,
            space,
            evidence,
            domain_labels=labels,
            budget=budget or BUDGET,
            rng=random.Random(seed + 4),
        ),
    }
    if arm.d3:

        def _judge_client():
            from recipe_lab.rsi.d3.learn import (
                LocalClient,
                LocalJudge,
                TeacherStudentClient,
            )

            local = LocalClient(LocalJudge.load(opts["judge_path"]))
            if arm.d3 == "local":
                return local
            hosted = _d3_client(opts)
            return TeacherStudentClient(local, hosted, tau=float(opts.get("tau", 0.8)))

        client = (
            _judge_client()
            if arm.d3 in ("local", "student")
            else (
                RandomClient(seed + 5)
                if arm.d3 == "random"
                else NullClient()
                if arm.d3 == "null"
                else _d3_client(opts)
            )
        )
        extra["d3_items"] = D3ItemProposer(
            cb,
            space,
            evidence,
            client,
            domain_labels=labels,
            budget=budget or BUDGET,
            max_ab=max(2, min(8, (budget or BUDGET) // 2)),
            refine=arm.d3
            in ("hybrid", "hybrid_np", "null", "learn", "local", "student"),
            params=arm.d3 != "hybrid_np",
            ledger=(
                FileLedger(Path(workdir) / "ledger.jsonl")
                if arm.d3 == "learn"
                else None
            ),
            trust=(
                TrustBook(state_path=Path(workdir) / "d3_trust.json")
                if arm.d3 == "learn"
                else None
            ),
            policy=(
                ImproverPolicy.from_dict(opts["policy"]) if opts.get("policy") else None
            ),
            oracle=arm.name == "X10_collect",
            rng=random.Random(seed + 6),
        )
    orch = RSIOrchestrator(
        intent=_intent(arm, w, opts),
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
    orch.telemetry = {"cb": cb, "proposers": extra}  # type: ignore[attr-defined]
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
                "decisions": [*decs, fallback],
            }
        ]
    }


def rich_bootstrap_document(backend: RouterBenchBackend) -> dict[str, Any]:
    """Dense seed; inventory stays dataset model names."""
    import copy

    doc = copy.deepcopy(domain_document(backend))
    uni, avail = backend.uni, backend.available
    names = [m for m in uni.models if m in avail]
    # Prefer strongest at head when present in world helpers via priors.
    if "gpt-4-1106-preview" in names:
        names = ["gpt-4-1106-preview"] + [m for m in names if m != "gpt-4-1106-preview"]
    score_models = names[: min(6, len(names))]
    rec = doc["recipes"][0]
    for sig in rec.get("signals", {}).get("domains") or []:
        pred = sig.setdefault("predicate", {})
        pred.setdefault("gte", 0.55)
        sig["model_scores"] = [{"model": m, "score": 0.5} for m in score_models]
    for d in rec.get("decisions") or []:
        d.setdefault("selection", {"margin": 0.05})
        d.setdefault(
            "plugins",
            [
                {
                    "type": "latency_tracker",
                    "configuration": {"sample_rate": 0.2, "timeout_ms": 200},
                }
            ],
        )
        if d.get("name") == "default" or not d.get("algorithm"):
            d["algorithm"] = {
                "type": "multi_factor",
                "multi_factor": {"weights": {"quality": 0.5, "cost": 0.5}},
            }
            d["modelRefs"] = [{"model": m} for m in names]
    return doc


def _param_snapshot(space, doc: dict[str, Any], ctx) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in space.params(doc, ctx):
        try:
            out[p.path] = p.read(doc)
        except Exception:
            continue
    return out


def _struct_fingerprint(doc: dict[str, Any]) -> dict[str, int]:
    rec = (doc.get("recipes") or [{}])[0]
    decs = rec.get("decisions") or []
    n_refs = sum(len(d.get("modelRefs") or []) for d in decs if isinstance(d, dict))
    n_rules = sum(1 for d in decs if isinstance(d, dict) and d.get("rules"))
    n_algo = sum(
        1
        for d in decs
        if isinstance(d, dict) and ((d.get("algorithm") or {}).get("type"))
    )
    return {
        "decisions": len(decs),
        "model_refs": n_refs,
        "rules": n_rules,
        "algorithms": n_algo,
    }


def _coverage_report(
    space, start_doc: dict[str, Any], end_doc: dict[str, Any], ctx
) -> dict[str, Any]:
    start = _param_snapshot(space, start_doc, ctx)
    end = _param_snapshot(space, end_doc, ctx)
    paths = sorted(set(start) | set(end))
    changed = {p for p in paths if start.get(p) != end.get(p)}
    by_dom: dict[str, int] = {}
    changed_dom: dict[str, int] = {}
    for p in space.params(end_doc, ctx):
        by_dom[p.domain] = by_dom.get(p.domain, 0) + 1
        if p.path in changed:
            changed_dom[p.domain] = changed_dom.get(p.domain, 0) + 1
    movers = [d.name for d in space.domains if hasattr(d, "mutate")]
    s0, s1 = _struct_fingerprint(start_doc), _struct_fingerprint(end_doc)
    struct_hit = set()
    if s0["model_refs"] != s1["model_refs"]:
        struct_hit.add("modelsets")
    if s0["rules"] != s1["rules"] or s0["decisions"] != s1["decisions"]:
        struct_hit.add("rules")
    if s0["algorithms"] != s1["algorithms"]:
        struct_hit.add("algorithm")
    covered = set(by_dom) | (struct_hit & set(movers))
    enabled = [d.name for d in space.domains]
    return {
        "n_params_start": len(start),
        "n_params_end": len(end),
        "n_params_changed": len(changed),
        "param_change_rate": (len(changed) / len(paths)) if paths else 0.0,
        "domains_enabled": enabled,
        "domains_covered": sorted(covered),
        "params_by_domain": by_dom,
        "changed_by_domain": changed_dom,
        "struct_fingerprint_start": s0,
        "struct_fingerprint_end": s1,
        "domain_coverage": (len(covered) / max(1, len(enabled))),
    }


def _d3_client(opts: dict[str, Any]):
    """Hosted d3 by default; the real d3 served here when ``d3_url`` is given."""
    if opts.get("d3_url"):
        from recipe_lab.rsi.d3.local import LocalD3Client

        return LocalD3Client(
            opts.get("d3_version", "base"),
            url=opts["d3_url"],
            cache_dir=opts.get("d3_cache"),
        )
    return D3Client(
        opts.get("d3_model", "vllm-sr/d3-flash"), cache_dir=opts.get("d3_cache")
    )


def run_trial(args: tuple) -> dict[str, Any]:
    scenario, arm_name, seed, rounds = args[:4]
    dataset = args[4] if len(args) > 4 else "routerbench"
    opts = dict(args[5]) if len(args) > 5 else {}
    opts["dataset"] = dataset
    arm = next(a for a in ARMS if a.name == arm_name)
    uni = universe(seed, dataset)
    w = world_of(dataset, uni)
    dynamic = bool(opts.get("dynamic_window", False))
    win_min = int(opts.get("win_min", 64))
    win_start = int(opts.get("win_start", 128 if dynamic else 1500))
    # Merge folds 0-3 into one without-replacement ops pool; fold 4 = holdout.
    ops_folds = opts.get("ops_folds", (0, 1, 2, 3) if dynamic else None)
    ops_split = opts.get("ops_split", (0.30, 0.20, 0.50) if dynamic else None)
    if ops_folds is not None:
        ops_folds = tuple(int(x) for x in ops_folds)
    if ops_split is not None:
        ops_split = (float(ops_split[0]), float(ops_split[1]), float(ops_split[2]))
    backend = RouterBenchBackend(
        uni,
        seed=seed,
        n_calib=int(opts.get("n_calib", win_start)),
        n_dev=int(opts.get("n_dev", win_start if dynamic else 3000)),
        n_live=int(opts.get("n_live", win_start if dynamic else 2000)),
        visibility=opts.get("visibility", "full"),
        explore=float(opts.get("explore", 0.1)),
        history=int(opts.get("history", 3)),
        ops_folds=ops_folds,
        ops_split=ops_split,
        bank_cap=int(opts.get("bank_cap", 12000)),
        bank_absorb=tuple(opts.get("bank_absorb", ("calib", "dev"))),
    )
    init_world(backend, scenario, w)
    from recipe_lab.rsi.realdata.windowing import AdaptiveWindowController

    ctl = (
        AdaptiveWindowController(
            min_size=win_min,
            max_size=int(opts.get("win_max", 512)),
            start_size=win_start,
            grow=float(opts.get("win_grow", 1.25)),
            shrink=float(opts.get("win_shrink", 0.5)),
            stable_needed=int(opts.get("win_stable_needed", 3)),
            calib_ratio=float(opts.get("win_calib_ratio", 0.5)),
            dev_ratio=float(opts.get("win_dev_ratio", 0.35)),
            ph_delta=float(opts.get("ph_delta", 0.005)),
            ph_lambda=float(opts.get("ph_lambda", 50.0)),
        )
        if dynamic
        else None
    )
    live_total = backend.remaining("live")
    drift_mark = live_total // 2
    drifted = False
    win_state: dict[str, Any] = {
        "next": ctl.peek(remaining_live=backend.remaining("live")) if ctl else None
    }
    traj: list[dict[str, Any]] = []
    promotions = harmful = holdout_rejects = 0
    # soft: NSGA already gated; holdout only vetoes clear quality regressions.
    # strict: old dual gate (q+cost). off: trust orchestrator fully.
    holdout_gate = str(opts.get("holdout_gate", "soft"))
    soft_delta = float(
        opts.get("holdout_soft_delta", opts.get("non_inferior_delta", 0.01))
    )
    doc: dict[str, Any]

    def maybe_drift() -> None:
        nonlocal drifted
        if drifted:
            return
        if backend.remaining("live") <= drift_mark:
            apply_drift(backend, scenario, w)
            drifted = True

    def consume_window() -> dict[str, int]:
        nxt = win_state["next"]
        if ctl is not None and nxt is not None:
            return backend.set_window_sizes(live=nxt.live, calib=nxt.calib, dev=nxt.dev)
        return backend.set_window_sizes(
            live=backend.n["live"], calib=backend.n["calib"], dev=backend.n["dev"]
        )

    def after_round(quality: float, cost: float, promoted: bool) -> str | None:
        if ctl is None:
            return None
        decision = ctl.observe(
            quality=float(quality),
            cost=float(cost),
            promoted=bool(promoted),
            recovering=float(quality) < w.min_quality,
            remaining_live=backend.remaining("live"),
        )
        win_state["next"] = decision
        return decision.reason

    def score_live(document: dict[str, Any]) -> dict[str, float]:
        """Consume this round's live window and return stream metrics."""
        return summarize(backend.run(document, "live"))

    def stop_streams(sizes: dict[str, int]) -> bool:
        # Long-horizon scoring needs live requests; stop when live is exhausted.
        if backend.remaining("live") <= 0 and sizes.get("live", 0) <= 0:
            return True
        return sizes.get("live", 0) <= 0

    def gate_holdout_promote(
        orch: RSIOrchestrator,
        *,
        before: dict[str, float],
        after: dict[str, float],
        promoted: bool,
        orch_status: str,
    ) -> tuple[bool, str]:
        """Thin outer confirm. Real feasibility/profile selection is inside NSGA."""
        nonlocal holdout_rejects, harmful
        if not promoted:
            return False, orch_status or "hold"
        if holdout_gate == "off":
            return True, "promoted"
        # Soft veto: only block clear holdout quality regressions / SLO breaks.
        if holdout_gate == "soft":
            # Mirror Pareto: non-worse quality, non-worse cost (small tolerance).
            regressed = after["quality"] + 1e-12 < before["quality"] - soft_delta
            costlier = after["cost"] > before["cost"] * (1.0 + max(soft_delta, 0.02))
            broke_slo = (
                after["quality"] + 1e-12 < w.min_quality
                and before["quality"] + 1e-12 >= w.min_quality
            )
            if not regressed and not costlier and not broke_slo:
                return True, "promoted"
            orch.rollback()
            holdout_rejects += 1
            if (regressed or broke_slo) and after["quality"] < min(
                before["quality"], w.min_quality
            ) - 0.01:
                harmful += 1
            return False, "holdout_reject"
        # Strict legacy: require non-worse quality and non-worse cost on holdout.
        q_ok = after["quality"] + 1e-12 >= before["quality"]
        c_ok = after["cost"] <= before["cost"] + 1e-12
        floor_ok = after["quality"] + 1e-12 >= w.min_quality
        if q_ok and c_ok and floor_ok:
            return True, "promoted"
        orch.rollback()
        holdout_rejects += 1
        if after["quality"] < min(before["quality"], w.min_quality) - 0.01:
            harmful += 1
        return False, "holdout_reject"

    if arm.kind != "rsi":
        if arm.kind == "static_strongest":
            doc = static_document(w.strongest)
        elif arm.kind == "static_domain":
            doc = domain_document(backend)
        else:
            doc = v0_document(backend)
        for r in range(rounds):
            maybe_drift()
            sizes = consume_window()
            if stop_streams(sizes):
                break
            backend.advance_window()
            live_m = score_live(doc)
            if live_m["n"] <= 0:
                break
            hold = backend.truth(doc)
            reason = after_round(live_m["quality"], live_m["cost"], False)
            traj.append(
                {
                    "round": r + 1,
                    "quality": live_m["quality"],
                    "cost": live_m["cost"],
                    "holdout_quality": hold["quality"],
                    "holdout_cost": hold["cost"],
                    "status": "static",
                    "promoted": 0,
                    "consumed_live": int(live_m["n"]),
                    "window_live": sizes.get("live", 0),
                    "window_calib": sizes.get("calib", 0),
                    "window_dev": sizes.get("dev", 0),
                    "remaining_live": backend.remaining("live"),
                    "win_reason": reason,
                }
            )
        out = _pack(scenario, arm, seed, traj, 0, 0, doc, backend, w, dataset)
        out["trajectory"] = traj
        out["dynamic_window"] = dynamic
        out["pool_sizes"] = getattr(backend, "pool_sizes", {})
        out["consumed_live_total"] = int(sum(x.get("consumed_live", 0) for x in traj))
        out["stream_remaining"] = {
            "live": backend.remaining("live"),
            "calib": backend.remaining("calib"),
            "dev": backend.remaining("dev"),
        }
        if ctl is not None:
            out["window_history"] = list(ctl.history)
        return out

    tag = f"{dataset}-{arm.name}-{scenario}-{seed}"
    with tempfile.TemporaryDirectory() as tmp:
        orch = _build(arm, backend, Path(tmp), seed, w, opts, tag)
        seed_doc = (
            rich_bootstrap_document(backend)
            if opts.get("rich_seed", True)
            else v0_document(backend)
        )
        _seed_v0(orch, seed_doc)
        start_doc = seed_doc
        doc = seed_doc
        for r in range(rounds):
            maybe_drift()
            sizes = consume_window()
            if stop_streams(sizes):
                break
            backend.advance_window()
            before = backend.truth(orch.versions.get_active().document)
            res = orch.run_once()
            orch.promotions_today = 0
            doc = orch.versions.get_active().document
            after = backend.truth(doc)
            promoted, status = gate_holdout_promote(
                orch,
                before=before,
                after=after,
                promoted=res.status == "promoted",
                orch_status=str(res.status),
            )
            doc = orch.versions.get_active().document
            after = backend.truth(doc)
            if promoted:
                promotions += 1
            live_m = score_live(doc)
            if live_m["n"] <= 0:
                break
            reason = after_round(live_m["quality"], live_m["cost"], promoted)
            traj.append(
                {
                    "round": r + 1,
                    "quality": live_m["quality"],
                    "cost": live_m["cost"],
                    "holdout_quality": after["quality"],
                    "holdout_cost": after["cost"],
                    "status": status if res.status == "promoted" else res.status,
                    "promoted": int(promoted),
                    "consumed_live": int(live_m["n"]),
                    "window_live": sizes.get("live", 0),
                    "window_calib": sizes.get("calib", 0),
                    "window_dev": sizes.get("dev", 0),
                    "remaining_live": backend.remaining("live"),
                    "win_reason": reason,
                }
            )
        out = _pack(
            scenario, arm, seed, traj, promotions, harmful, doc, backend, w, dataset
        )
        out["trajectory"] = traj
        out["dynamic_window"] = dynamic
        out["holdout_rejects"] = holdout_rejects
        out["pool_sizes"] = getattr(backend, "pool_sizes", {})
        out["consumed_live_total"] = int(sum(x.get("consumed_live", 0) for x in traj))
        out["stream_remaining"] = {
            "live": backend.remaining("live"),
            "calib": backend.remaining("calib"),
            "dev": backend.remaining("dev"),
        }
        if ctl is not None:
            out["window_history"] = list(ctl.history)
        tel = orch.telemetry  # type: ignore[attr-defined]
        out["proposer_evals"] = tel["cb"].count
        space = default_space(
            enabled=arm.domains or None,
            capabilities=getattr(backend, "capabilities", ("single_turn",)),
        )
        inv = RouterBenchInventory(backend).snapshot(orch.intent)
        from recipe_lab.rsi.evolve.space_proposers import build_context
        from recipe_lab.rsi.resolve import resolve_goal

        goal = resolve_goal(orch.intent, inv)
        ctx = build_context(inv, orch.intent, orch.evidence, goal)
        out["coverage"] = _coverage_report(space, start_doc, doc, ctx)
        d3p = tel["proposers"].get("d3_items") if arm.d3 else None
        if d3p is not None:
            out["d3_calls"] = d3p.d3_calls
            out["d3_errors"] = len(d3p.errors)
            out["d3_rounds"] = d3p.rounds
            if d3p.trust is not None:
                out["d3_trust"] = d3p.trust.summary()
            if d3p.errors:
                out["d3_error_sample"] = d3p.errors[0]
            if d3p.recorder is not None and opts.get("record_dir"):
                import json as _json

                rd = Path(opts["record_dir"])
                rd.mkdir(parents=True, exist_ok=True)
                with open(rd / f"{tag}.jsonl", "w") as fh:
                    for e in d3p.recorder:
                        fh.write(_json.dumps(e) + "\n")
            cl = d3p.client
            if hasattr(cl, "local_answers"):
                out["student"] = {
                    "local": cl.local_answers,
                    "hosted": cl.hosted_answers,
                }
        return out


def _pack(
    scenario, arm, seed, traj, promotions, harmful, doc, backend, w, dataset
) -> dict[str, Any]:
    if not traj:
        return {
            "dataset": dataset,
            "min_quality": w.min_quality,
            "scenario": scenario,
            "arm": arm.name,
            "seed": seed,
            "quality": 0.0,
            "cost": 0.0,
            "slo_met": 0.0,
            "promotions": promotions,
            "harmful": harmful,
            "n_decisions": 0,
            "algos": [],
            "final_doc": doc,
            "oracle_quality": backend.truth_oracle()["quality"],
            "oracle_cost": backend.truth_oracle()["cost"],
        }
    tail = traj[-3:]
    q = sum(t["quality"] for t in tail) / len(tail)
    c = sum(t["cost"] for t in tail) / len(tail)
    rec = (doc.get("recipes") or [{}])[0]
    decs = rec.get("decisions") or []
    kinds = sorted(
        {str((d.get("algorithm") or {}).get("type", "static")) for d in decs}
    )
    return {
        "dataset": dataset,
        "min_quality": w.min_quality,
        "scenario": scenario,
        "arm": arm.name,
        "seed": seed,
        "quality": q,
        "cost": c,
        "slo_met": 1.0 if q >= w.min_quality else 0.0,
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
            covs = [t.get("coverage") or {} for t in ts]

            def _window(ts_list, lo, hi):
                qs, cs = [], []
                for t in ts_list:
                    traj = t.get("trajectory") or []
                    chunk = [x for x in traj if lo <= int(x.get("round", 0)) <= hi]
                    if not chunk:
                        continue
                    qs.append(sum(x["quality"] for x in chunk) / len(chunk))
                    cs.append(sum(x["cost"] for x in chunk) / len(chunk) * 1000)
                return {
                    "quality": _mean_ci(qs) if qs else None,
                    "cost_per_1k": _mean_ci(cs) if cs else None,
                }

            n_rounds = max(
                (
                    max(
                        (x.get("round", 0) for x in (t.get("trajectory") or [])),
                        default=0,
                    )
                    for t in ts
                ),
                default=0,
            )
            third = max(1, n_rounds // 3)
            arms[name] = {
                "n": len(ts),
                "quality": _mean_ci([t["quality"] for t in ts]),
                "cost_per_1k": _mean_ci([t["cost"] * 1000 for t in ts]),
                "saving_vs_strongest": _mean_ci(sav0) if sav0 else None,
                "slo_rate": sum(t["slo_met"] for t in ts) / len(ts),
                "promotions": sum(t["promotions"] for t in ts) / len(ts),
                "harmful_per_run": sum(t["harmful"] for t in ts) / len(ts),
                "decisions": sum(t["n_decisions"] for t in ts) / len(ts),
                "evals": sum(t.get("proposer_evals", 0) for t in ts) / len(ts),
                "n_params_end": _mean_ci(
                    [float(c.get("n_params_end", 0)) for c in covs]
                ),
                "param_change_rate": _mean_ci(
                    [float(c.get("param_change_rate", 0)) for c in covs]
                ),
                "domain_coverage": _mean_ci(
                    [float(c.get("domain_coverage", 0)) for c in covs]
                ),
                "early": _window(ts, 1, third),
                "mid": _window(ts, third + 1, 2 * third),
                "late": _window(ts, 2 * third + 1, n_rounds),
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
    dataset: str = "routerbench",
    opts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    names = arms or tuple(
        a.name
        for a in ARMS
        if not a.name.startswith("X")  # X* need d3 / budgets
    )
    for s in range(seeds):  # fit signal models once, in the parent
        universe(s, dataset)
    jobs = [
        (sc, a, seed, rounds, dataset, opts or {})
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
            "dataset": dataset,
            "budget": (opts or {}).get("budget") or BUDGET,
        },
        "summary": summarize_trials(trials),
        "trials": trials,
    }


def format_table(summary: dict[str, Any]) -> str:
    lines = []
    for scenario, arms in summary.items():
        lines.append(f"\n== scenario: {scenario} ==")
        lines.append(
            f"{'arm':18s} {'quality':>13s} {'$/1k req':>13s} {'save/strong':>13s} {'slo':>4s} {'prom':>5s} {'harm':>5s} {'dec':>4s} {'evals':>6s}"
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
                f"{(a[0] * 100 if a else 0):+6.1f}+-{(a[1] * 100 if a else 0):4.1f}% "
                f"{r['slo_rate']:4.2f} {r['promotions']:5.1f} {r['harmful_per_run']:5.2f} {r['decisions']:4.1f} {r.get('evals', 0):6.0f}"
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
        key = _stable_digest(doc) + str(t["seed"]) + t.get("dataset", "")
        if key not in seen:
            cfg = build_router_config(
                doc, universe(t["seed"], t.get("dataset", "routerbench"))
            )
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
