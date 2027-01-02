"""Pluggable decision model + local subspace STAGE-BO proposer.

Two-layer architecture for rich vllm-sr routing configs:
  1. Structural semantic layer (pluggable ``DecisionClient``: any System One
     model or chat LLM, including Vela, MOBIUS, and d3):
     Reads observed per-domain quality/cost/traffic summaries and decides
     structural actions per domain:
       - drop_to_default  (prune redundant decision)
       - keep_static      (single static model)
       - cascade          (cheap -> strong `escalate` cascade)
       - split_complexity (`domain AND complexity==hard` vs general domain)
     Plus primary model, escalation/hard fallback model, and initial gate.
  2. Continuous refinement layer (official STAGE-BO, ICML 2026):
     Extracts the active continuous subspace of the current/proposed skeleton
     (default multi_factor weight, top domain gte thresholds, active escalate
     accept thresholds, active complexity thresholds — typically 6~12D) and
     optimizes it with ModelListGP + Matheron TS-NSGA2 + max-min ε-constraint
     + qLogNEI under the exact same ε-Pareto promotion contract.
"""

from __future__ import annotations

import contextlib
import copy
import os
import random
import sys
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from recipe_lab.rsi.configspace import ConfigSpace, SpaceContext
from recipe_lab.rsi.d3.client import DecisionClient, build_decision_client
from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.objective import in_recovery, summarize
from recipe_lab.rsi.evolve.space_proposers import build_context
from recipe_lab.rsi.models import (
    Candidate,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
    _stable_digest,
)
from recipe_lab.rsi.ports import EvidencePort, ReplayBackendPort
from recipe_lab.rsi.validate import doc_validation_errors, ensure_decision_models

GATES = (0.55, 0.65, 0.72, 0.80, 0.88)
_MODS_CACHE: dict[str, Any] | None = None


def _ensure_stage_bo_imports() -> dict[str, Any]:
    """Import official STAGE-BO and BoTorch modules lazily."""
    global _MODS_CACHE
    if _MODS_CACHE is not None:
        return _MODS_CACHE
    src = os.environ.get("STAGE_BO_SRC", "").strip()
    if src and src not in sys.path:
        sys.path.insert(0, src)
    import gpytorch
    import torch

    torch.set_num_threads(1)
    from algorithms.constrained_stage_bo import ConstrainedStageBO
    from algorithms.constraint_selection import select_constraint_via_maxmin
    from botorch.acquisition import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from gpytorch.mlls import ExactMarginalLogLikelihood

    _MODS_CACHE = {
        "torch": torch,
        "gpytorch": gpytorch,
        "SingleTaskGP": SingleTaskGP,
        "ModelListGP": ModelListGP,
        "Standardize": Standardize,
        "ExactMarginalLogLikelihood": ExactMarginalLogLikelihood,
        "fit_gpytorch_mll": fit_gpytorch_mll,
        "ConstrainedStageBO": ConstrainedStageBO,
        "select_constraint_via_maxmin": select_constraint_via_maxmin,
        "qLogNoisyExpectedImprovement": qLogNoisyExpectedImprovement,
        "GenericMCObjective": GenericMCObjective,
        "SobolQMCNormalSampler": SobolQMCNormalSampler,
        "optimize_acqf": optimize_acqf,
        "is_non_dominated": is_non_dominated,
    }
    return _MODS_CACHE


def _eligible_models(ctx: SpaceContext) -> list[str]:
    blocked = set(ctx.never_route or ())
    order = list(ctx.cost_order) if ctx.cost_order else list(ctx.models)
    out = [m for m in order if m not in blocked]
    if not out:
        out = [m for m in ctx.models if m not in blocked]
    return list(dict.fromkeys(out))


class _ProblemAdapter:
    """Minimal BoTorch/STAGE-BO problem interface (no true eval inside __call__)."""

    def __init__(self, dim: int, torch_mod: Any, num_constraints: int = 1) -> None:
        self.dim = dim
        self.num_objectives = 2
        self.num_constraints = max(1, int(num_constraints))
        self.bounds = torch_mod.stack(
            [
                torch_mod.zeros(dim, dtype=torch_mod.double),
                torch_mod.ones(dim, dtype=torch_mod.double),
            ]
        )
        self.ref_point = torch_mod.tensor([0.0, -200.0], dtype=torch_mod.double)

    def __call__(self, X):
        import torch

        return torch.zeros(X.shape[0], 2, dtype=torch.double, device=X.device)


def _default_cache_dir() -> Path | None:
    env = os.environ.get("D3_STAGE_BO_CACHE_DIR", "").strip()
    return Path(env) if env else None


def _usd(c: float) -> str:
    return f"${c * 1000:.3g}/1k"


def _parse_choice(reply: dict[str, Any] | None) -> tuple[str | None, str | None, float]:
    if not isinstance(reply, dict):
        return None, None, 0.0
    probs = reply.get("probabilities")
    if isinstance(probs, dict) and probs:
        order = sorted(probs.items(), key=lambda kv: -float(kv[1]))
        top = str(order[0][0])
        second = str(order[1][0]) if len(order) > 1 else None
        conf = float(reply.get("confidence", order[0][1]))
        return top, second, conf
    ch = reply.get("choice")
    return (
        (str(ch) if ch is not None else None),
        None,
        float(reply.get("confidence", 0.5)),
    )


def _decision_domain(d: dict[str, Any]) -> str | None:
    def _walk(node: Any) -> str | None:
        if not isinstance(node, dict):
            return None
        if "operator" in node:
            for c in node.get("conditions") or []:
                got = _walk(c)
                if got:
                    return got
            return None
        if node.get("type") == "domain" and node.get("name"):
            return str(node["name"])
        return None

    return _walk(d.get("rules"))


def _has_complexity(d: dict[str, Any]) -> bool:
    def _walk(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        if "operator" in node:
            return any(_walk(c) for c in (node.get("conditions") or []))
        return node.get("type") == "complexity"

    return _walk(d.get("rules"))


def _summarize_dom_current(doc: dict[str, Any], dom: str) -> str:
    matched = [
        d
        for d in R.decisions(doc)
        if isinstance(d, dict) and _decision_domain(d) == dom
    ]
    if not matched:
        return "no dedicated rule (handled by default fallback)"
    parts = []
    for d in matched:
        algo = (d.get("algorithm") or {}).get("type", "static")
        ms = R.model_names(d)
        cx = "+complexity" if _has_complexity(d) else ""
        if algo == "escalate":
            gte = (
                (((d.get("algorithm") or {}).get("escalate") or {}).get("accept") or {})
                .get("systemone", {})
                .get("gte", 0.7)
            )
            parts.append(f"escalate({','.join(ms)}, gate={gte:.2f}{cx})")
        else:
            parts.append(f"{algo}({','.join(ms)}{cx})")
    return "; ".join(parts)


class _SubspaceHandle:
    """Extracts a compact continuous subspace [0,1]^D from any vllm-sr recipe skeleton."""

    def __init__(self, doc: dict[str, Any], top_domains: Sequence[str]) -> None:
        self.slots: list[tuple[str, str, float, float]] = []  # (kind, key, lo, hi)
        rec = (doc.get("recipes") or [{}])[0]
        decs = [d for d in (rec.get("decisions") or []) if isinstance(d, dict)]

        # 1. Default decision multi_factor quality weight.
        for d in decs:
            if (not d.get("rules") or d.get("name") == "default") and (
                (d.get("algorithm") or {}).get("type") == "multi_factor"
            ):
                self.slots.append(
                    ("default_wq", str(d.get("name", "default")), 0.05, 0.95)
                )
                break

        # 2. Active escalate acceptance thresholds (up to 6).
        esc_names = [
            str(d.get("name"))
            for d in decs
            if (d.get("algorithm") or {}).get("type") == "escalate" and d.get("name")
        ]
        for nm in esc_names[:6]:
            self.slots.append(("esc_gte", nm, 0.40, 0.95))

        # 3. Active complexity predicate thresholds (up to 3).
        cx_names = [
            str(d.get("name")) for d in decs if _has_complexity(d) and d.get("name")
        ]
        for nm in cx_names[:3]:
            self.slots.append(("cx_gte", nm, 0.25, 0.85))

        # 4. Top active domain signal thresholds (up to 4).
        active_doms = {_decision_domain(d) for d in decs}
        sig_names = [
            str(s.get("name"))
            for s in ((rec.get("signals") or {}).get("domains") or [])
            if isinstance(s, dict) and s.get("name") in active_doms
        ]
        ordered_sigs = [d for d in top_domains if d in sig_names] + [
            d for d in sig_names if d not in top_domains
        ]
        for nm in ordered_sigs[:4]:
            self.slots.append(("dom_gte", nm, 0.25, 0.85))

        self.dim = len(self.slots)
        self.signature = tuple((k, nm) for k, nm, _, _ in self.slots)

    def encode(self, doc: dict[str, Any]) -> list[float]:
        rec = (doc.get("recipes") or [{}])[0]
        decs_by = {
            str(d.get("name")): d
            for d in (rec.get("decisions") or [])
            if isinstance(d, dict) and d.get("name")
        }
        sigs_by = {
            str(s.get("name")): s
            for s in ((rec.get("signals") or {}).get("domains") or [])
            if isinstance(s, dict) and s.get("name")
        }
        vec: list[float] = []
        for kind, nm, lo, hi in self.slots:
            val = 0.5 * (lo + hi)
            if kind == "default_wq":
                d = decs_by.get(nm)
                if d:
                    val = float(
                        (
                            ((d.get("algorithm") or {}).get("multi_factor") or {}).get(
                                "weights"
                            )
                            or {}
                        ).get("quality", 0.5)
                    )
            elif kind == "esc_gte":
                d = decs_by.get(nm)
                if d:
                    val = float(
                        (
                            (
                                ((d.get("algorithm") or {}).get("escalate") or {}).get(
                                    "accept"
                                )
                                or {}
                            ).get("systemone")
                            or {}
                        ).get("gte", 0.72)
                    )
            elif kind == "cx_gte":
                d = decs_by.get(nm)
                if d:
                    for c in (d.get("rules") or {}).get("conditions") or []:
                        if isinstance(c, dict) and c.get("type") == "complexity":
                            val = float((c.get("predicate") or {}).get("gte", 0.50))
                            break
            elif kind == "dom_gte":
                s = sigs_by.get(nm)
                if s:
                    val = float((s.get("predicate") or {}).get("gte", 0.55))
            u = (val - lo) / max(hi - lo, 1e-9)
            vec.append(min(1.0, max(0.0, u)))
        return vec

    def decode(
        self,
        base_doc: dict[str, Any],
        x: Sequence[float],
        models: Sequence[str],
        ctx: SpaceContext,
    ) -> dict[str, Any] | None:
        out = copy.deepcopy(base_doc)
        rec = (out.get("recipes") or [{}])[0]
        decs_by = {
            str(d.get("name")): d
            for d in (rec.get("decisions") or [])
            if isinstance(d, dict) and d.get("name")
        }
        sigs_by = {
            str(s.get("name")): s
            for s in ((rec.get("signals") or {}).get("domains") or [])
            if isinstance(s, dict) and s.get("name")
        }
        for i, (kind, nm, lo, hi) in enumerate(self.slots):
            u = min(1.0, max(0.0, float(x[i])))
            val = round(lo + (hi - lo) * u, 4)
            if kind == "default_wq":
                d = decs_by.get(nm)
                if d is not None:
                    d["algorithm"] = {
                        "type": "multi_factor",
                        "multi_factor": {
                            "weights": {"quality": val, "cost": round(1.0 - val, 4)}
                        },
                    }
            elif kind == "esc_gte":
                d = decs_by.get(nm)
                if d is not None:
                    esc = (d.setdefault("algorithm", {})).setdefault("escalate", {})
                    esc.setdefault("order", "cost")
                    esc.setdefault("accept", {}).setdefault("systemone", {})["gte"] = (
                        val
                    )
            elif kind == "cx_gte":
                d = decs_by.get(nm)
                if d is not None:
                    for c in (d.get("rules") or {}).get("conditions") or []:
                        if isinstance(c, dict) and c.get("type") == "complexity":
                            c.setdefault("predicate", {})["gte"] = val
            elif kind == "dom_gte":
                s = sigs_by.get(nm)
                if s is not None:
                    s.setdefault("predicate", {})["gte"] = val
        out, _ = ensure_decision_models(
            out, models, never_route=set(ctx.never_route or ())
        )
        if doc_validation_errors(out):
            return None
        return out


class StageBOProposer:
    """Pluggable semantic decision model + local subspace STAGE-BO refiner."""

    name = "stage_bo"
    ungated = True

    def __init__(
        self,
        backend: ReplayBackendPort,
        space: ConfigSpace,
        evidence: EvidencePort | None = None,
        *,
        client: DecisionClient | None = None,
        decision_backend: str = "hosted_d3",
        domain_labels: Sequence[str] = (),
        rng: random.Random | None = None,
        max_evaluations: int = 64,
        top_k: int = 3,
        min_bank: int = 512,
        d3_model: str = "vllm-sr/d3-flash",
        d3_url: str | None = None,
        d3_api_key: str | None = None,
        d3_cache_dir: str | Path | None = None,
        decision_every: int = 5,
        decision_workers: int = 8,
        max_decision_domains: int = 10,
        nsga_gen: int = 12,
        max_hist: int = 40,
        refit_every: int = 4,
    ) -> None:
        self.backend = backend
        self.space = space
        self.evidence = evidence
        self.domain_labels = list(domain_labels)
        self.rng = rng or random.Random(0)
        self.max_evaluations = max(4, int(max_evaluations))
        self.top_k = top_k
        self.min_bank = max(0, int(min_bank))
        self.decision_every = max(1, int(decision_every))
        self.decision_workers = max(1, int(decision_workers))
        self.max_decision_domains = max(1, int(max_decision_domains))
        self.nsga_gen = max(10, int(nsga_gen))
        self.max_hist = max(20, int(max_hist))
        self.refit_every = max(1, int(refit_every))

        if client is not None:
            self.client: DecisionClient = client
        else:
            cache_dir = (
                d3_cache_dir if d3_cache_dir is not None else _default_cache_dir()
            )
            self.client = build_decision_client(
                decision_backend,
                model=d3_model,
                url=d3_url,
                api_key=d3_api_key,
                cache_dir=cache_dir,
                timeout=25.0,
                retries=3,
            )

        self._round = 0
        self._iter = 0
        self._stall = 0
        self._last_decision_round = -999
        self._tr_radius = 0.35
        self._cost_scale: float | None = None
        self._lat_scale: float | None = None
        self._sub_sig: tuple | None = None
        self._last_parent_qc: tuple[str, float, float, float] | None = None
        self._archive: dict[str, dict[str, Any]] = {}
        self._gp_states: list[dict[str, Any] | None] = [None, None]
        self._last_fit_round = -999

        # Telemetry
        self.decision_calls = 0
        self.decision_cache_hits = 0
        self.decision_errors: list[str] = []

    @staticmethod
    def _norm_profile(profile: str) -> str:
        p = str(profile or "balanced").lower()
        if p in {"cost_saver", "quality_then_cost"}:
            return "cost_saver"
        if p in {"quality_first", "agent_stable"}:
            return "quality_first"
        if p in {"latency_first"}:
            return "latency_first"
        return "balanced"

    @staticmethod
    def _extract_caps(goal: ResolvedGoal) -> dict[str, float | None]:
        cons = goal.constraints or {}
        c_blk = cons.get("cost") or {}
        max_cost = c_blk.get("max_cost")
        if max_cost is None and c_blk.get("max_cost_per_1k") is not None:
            max_cost = float(c_blk["max_cost_per_1k"]) / 1000.0
        l_blk = cons.get("latency") or {}
        max_p95 = l_blk.get("max_p95_ms")
        return {
            "max_cost": float(max_cost) if max_cost is not None else None,
            "max_p95_ms": float(max_p95) if max_p95 is not None else None,
            "max_error_rate": (
                float(goal.max_error_rate) if goal.max_error_rate is not None else 0.02
            ),
        }

    def _eval(self, doc: dict[str, Any]) -> tuple[float, float, float, float]:
        bank_n = int(getattr(self.backend, "bank_size", lambda: 0)())
        if bank_n >= self.min_bank and hasattr(self.backend, "run_bank"):
            raw = self.backend.run_bank(doc)
        else:
            raw = self.backend.run(doc, "calib")
        m = summarize(raw)
        return (
            float(m["quality"]),
            float(m["cost"]),
            float(m.get("p95_ms", 0.0)),
            float(m.get("error_rate", 0.0)),
        )

    @staticmethod
    def _model_latencies(
        items: Sequence[dict[str, Any]],
    ) -> dict[str, dict[str, float]]:
        """Observed per-(domain, model) and global ('*', model) P95 latency in ms."""
        buckets: dict[tuple[str, str], list[float]] = {}
        for it in items:
            lat = it.get("latency_ms")
            m = it.get("model")
            if lat is None or not m:
                continue
            val = float(lat)
            if val <= 0.0:
                continue
            d = str(it.get("domain") or "*")
            buckets.setdefault((d, str(m)), []).append(val)
            buckets.setdefault(("*", str(m)), []).append(val)
        out: dict[str, dict[str, float]] = {}
        for (d, m), vals in buckets.items():
            vals.sort()
            p95 = vals[min(len(vals) - 1, int(0.95 * len(vals)))]
            out.setdefault(d, {})[m] = p95
        return out

    @staticmethod
    def _violation(
        q: float,
        c: float,
        p95: float,
        err: float,
        floor: float,
        caps: dict[str, float | None],
        cost_scale: float,
        lat_scale: float,
    ) -> float:
        v = 0.0
        if q + 1e-12 < floor:
            v += (floor - q) * 10.0
        mc = caps.get("max_cost")
        if mc is not None and c > mc + 1e-12:
            v += (c - mc) / max(cost_scale, 1e-6)
        ml = caps.get("max_p95_ms")
        if ml is not None and p95 > 0.0 and p95 > ml + 1e-6:
            v += (p95 - ml) / max(lat_scale, 1.0)
        me = caps.get("max_error_rate")
        if me is not None and err > me + 1e-12:
            v += (err - me) * 10.0
        return v

    @staticmethod
    def _domain_shares(items: Sequence[dict[str, Any]]) -> dict[str, float]:
        cases: dict[str, str] = {}
        for it in items:
            d = it.get("domain")
            if d:
                cases[str(it.get("case_id"))] = str(d)
        n = max(len(cases), 1)
        out: dict[str, float] = {}
        for d in cases.values():
            out[d] = out.get(d, 0.0) + 1.0 / n
        return out

    def _ask_decision_domain(
        self,
        dom: str,
        share: float,
        rows: list[tuple[str, float, float, float]],
        cur_desc: str,
        parent_m: tuple[float, float, float, float],
        floor: float,
        recovering: bool,
        profile: str,
        caps: dict[str, float | None],
    ) -> dict[str, Any]:
        parent_q, parent_c, parent_p95, _ = parent_m
        best_m = max(rows, key=lambda r: (r[1], -r[2]))[0]
        cheapest_m = min(rows, key=lambda r: r[2])[0]
        has_lat = any(r[3] > 0.0 for r in rows)
        fastest_m = min(rows, key=lambda r: r[3])[0] if has_lat else None

        shown = list(rows[:8])
        extras = sorted(
            rows[8:],
            key=lambda r: r[3] if (profile == "latency_first" and has_lat) else r[2],
        )[:3]
        shown.extend(extras)

        if profile == "quality_first":
            goal_line = "Goal (quality_first): MAXIMIZE overall quality while respecting budget/latency caps."
        elif profile == "latency_first":
            goal_line = (
                f"Goal (latency_first): MINIMIZE P95 latency while keeping overall quality >= {floor:.1%}. "
                "Prefer fast single-step static models; avoid cascade unless cheap model is very fast and reliable."
            )
        elif profile == "cost_saver":
            goal_line = f"Goal (cost_saver): MINIMIZE cost while keeping overall quality >= {floor:.1%}."
        else:
            goal_line = f"Goal (balanced): Pareto-optimize quality and cost while keeping quality >= {floor:.1%}."

        cap_parts = []
        if caps.get("max_cost") is not None:
            cap_parts.append(f"max cost <= {_usd(float(caps['max_cost']))}")
        if caps.get("max_p95_ms") is not None and has_lat:
            cap_parts.append(f"max P95 latency <= {float(caps['max_p95_ms']):.0f}ms")

        lines = [
            "You are optimizing a semantic LLM router configuration.",
            goal_line,
            (
                f"Hard caps: {', '.join(cap_parts)}."
                if cap_parts
                else "No extra hard caps beyond quality floor."
            ),
            f"Current overall metrics: quality {parent_q:.1%}, cost {_usd(parent_c)}"
            + (f", P95 {parent_p95:.0f}ms" if parent_p95 > 0 else "")
            + (
                " (VIOLATING constraints: prioritize restoring feasibility!)"
                if recovering
                else " (feasible)."
            ),
            f"Domain: '{dom}' ({share:.1%} of traffic).",
            f"Current rule for '{dom}': {cur_desc}.",
            "Observed per-model performance on this domain:",
        ]
        for m, q, c, lat in shown:
            lat_s = f", P95 {lat:.0f}ms" if lat > 0 else ""
            lines.append(f"- {m}: quality {q:.1%}, cost {_usd(c)}{lat_s}")
        state = "\n".join(lines)

        pick_choices = []
        for m, q, c, lat in shown[:10]:
            tags = []
            if m == best_m:
                tags.append("best quality")
            if m == cheapest_m:
                tags.append("cheapest")
            if fastest_m and m == fastest_m:
                tags.append("fastest")
            tag_s = f" ({', '.join(tags)})" if tags else ""
            lat_s = f", P95 {lat:.0f}ms" if lat > 0 else ""
            pick_choices.append(
                {
                    "key": m,
                    "description": f"quality {q:.1%}, cost {_usd(c)}{lat_s}{tag_s}",
                }
            )

        strong_choices = [
            {
                "key": m,
                "description": f"quality {q:.1%}, cost {_usd(c)}"
                + (f", P95 {lat:.0f}ms" if lat > 0 else ""),
            }
            for m, q, c, lat in sorted(rows, key=lambda r: (-r[1], r[2]))[:6]
        ]

        questions: dict[str, Any] = {
            "action": {
                "type": "choice",
                "instructions": (
                    f"Choose the best structural config action for domain '{dom}' under profile '{profile}'. "
                    "Use drop_to_default if a dedicated rule is unnecessary. "
                    "Use cascade (cheap->strong escalate) when a cheap model is decent and extra latency is acceptable. "
                    "Use split_complexity when hard requests need a strong model while easy requests can use a cheap/fast model."
                ),
                "choices": [
                    {
                        "key": "keep_static",
                        "description": "Single static model rule for this domain",
                    },
                    {
                        "key": "cascade",
                        "description": "Cheap->strong escalate cascade with answer check",
                    },
                    {
                        "key": "split_complexity",
                        "description": "Two rules: domain AND hard -> strong, else cheap",
                    },
                    {
                        "key": "drop_to_default",
                        "description": "Remove dedicated rule and fall back to default",
                    },
                ],
            },
            "pick": {
                "type": "choice",
                "instructions": f"Which primary model should serve '{dom}' under profile '{profile}'?",
                "choices": pick_choices,
            },
            "strong": {
                "type": "choice",
                "instructions": (
                    f"If '{dom}' uses a cascade or complexity split, which stronger fallback model should handle hard/escalated requests?"
                ),
                "choices": strong_choices,
            },
            "gate": {
                "type": "choice",
                "instructions": "If using cascade escalation, which answer-check acceptance threshold (gte) is best?",
                "choices": [
                    {
                        "key": f"{g:.2f}",
                        "description": f"accept cheap answer if confidence >= {g:.2f}",
                    }
                    for g in GATES
                ],
            },
        }
        try:
            reply = self.client.ask(state, questions)
            self.decision_calls = self.client.calls
            self.decision_cache_hits = self.client.cache_hits
        except Exception as e:
            self.decision_errors.append(str(e)[:120])
            return {}

        act1, act2, act_c = _parse_choice(reply.get("action"))
        p1, p2, p_c = _parse_choice(reply.get("pick"))
        s1, s2, s_c = _parse_choice(reply.get("strong"))
        g1, g2, g_c = _parse_choice(reply.get("gate"))
        return {
            "dom": dom,
            "share": share,
            "action": (act1, act2, act_c),
            "pick": (p1, p2, p_c),
            "strong": (s1, s2, s_c),
            "gate": (float(g1) if g1 else 0.72, float(g2) if g2 else 0.65, g_c),
            "best": best_m,
            "rows": rows,
        }

    def _apply_domain_spec(
        self,
        doc: dict[str, Any],
        dom: str,
        action: str,
        primary: str | None,
        strong: str | None,
        gate: float,
        models: Sequence[str],
        ctx: SpaceContext,
    ) -> dict[str, Any] | None:
        out = copy.deepcopy(doc)
        rec = (out.get("recipes") or [{}])[0]
        decs = [d for d in (rec.get("decisions") or []) if isinstance(d, dict)]
        default_tpl = next(
            (d for d in decs if not d.get("rules") or d.get("name") == "default"),
            decs[-1] if decs else {"name": "default", "priority": 0},
        )
        # Ensure domain signal exists if keeping/adding rules.
        sig_doms = rec.setdefault("signals", {}).setdefault("domains", [])
        if action != "drop_to_default" and not any(
            isinstance(s, dict) and s.get("name") == dom for s in sig_doms
        ):
            sig_doms.append({"name": dom, "labels": [dom], "predicate": {"gte": 0.55}})

        # Remove existing decisions for this domain, inheriting highest existing priority.
        orig_for_dom = [d for d in decs if _decision_domain(d) == dom]
        kept = [d for d in decs if _decision_domain(d) != dom]
        other_prios = [int(d.get("priority", 0)) for d in kept if d.get("rules")]
        base_prio = (
            max(int(d.get("priority", 10)) for d in orig_for_dom)
            if orig_for_dom
            else (max(other_prios) if other_prios else 10)
        )
        base_prio = max(10, base_prio)
        plugs = (
            copy.deepcopy(orig_for_dom[0]["plugins"])
            if orig_for_dom and "plugins" in orig_for_dom[0]
            else (
                copy.deepcopy(default_tpl["plugins"])
                if "plugins" in default_tpl
                else None
            )
        )
        cx_sigs = [
            str(s.get("name"))
            for s in ((rec.get("signals") or {}).get("complexity") or [])
            if isinstance(s, dict) and s.get("name")
        ]
        cx_cond: dict[str, Any] = {
            "type": "complexity",
            "label": "hard",
            "predicate": {"gte": 0.50},
        }
        if cx_sigs:
            cx_cond["name"] = cx_sigs[0]

        if action != "drop_to_default" and primary in models:
            fb = strong if (strong in models and strong != primary) else None
            if action == "cascade" and fb is not None:
                new_d = {
                    "name": dom,
                    "priority": base_prio + 2,
                    "rules": {
                        "operator": "AND",
                        "conditions": [{"type": "domain", "name": dom}],
                    },
                    "modelRefs": [{"model": primary}, {"model": fb}],
                    "algorithm": {
                        "type": "escalate",
                        "escalate": {
                            "order": "cost",
                            "accept": {"systemone": {"gte": round(gate, 3)}},
                        },
                    },
                }
                if plugs:
                    new_d["plugins"] = copy.deepcopy(plugs)
                kept.insert(0, new_d)
            elif action == "split_complexity" and fb is not None:
                d_hard = {
                    "name": f"{dom}__hard",
                    "priority": base_prio + 5,
                    "rules": {
                        "operator": "AND",
                        "conditions": [
                            {"type": "domain", "name": dom},
                            cx_cond,
                        ],
                    },
                    "modelRefs": [{"model": fb}],
                    "algorithm": {"type": "static"},
                }
                d_base = {
                    "name": dom,
                    "priority": base_prio,
                    "rules": {
                        "operator": "AND",
                        "conditions": [{"type": "domain", "name": dom}],
                    },
                    "modelRefs": [{"model": primary}],
                    "algorithm": {"type": "static"},
                }
                if plugs:
                    d_hard["plugins"] = copy.deepcopy(plugs)
                    d_base["plugins"] = copy.deepcopy(plugs)
                kept.insert(0, d_base)
                kept.insert(0, d_hard)
            else:
                new_d = {
                    "name": dom,
                    "priority": base_prio,
                    "rules": {
                        "operator": "AND",
                        "conditions": [{"type": "domain", "name": dom}],
                    },
                    "modelRefs": [{"model": primary}],
                    "algorithm": {"type": "static"},
                }
                if plugs:
                    new_d["plugins"] = copy.deepcopy(plugs)
                kept.insert(0, new_d)

        # Ensure default stays at lowest priority.
        rec["decisions"] = kept
        out, _ = ensure_decision_models(
            out, models, never_route=set(ctx.never_route or ())
        )
        if doc_validation_errors(out):
            return None
        return out

    def _decision_structural_candidates(
        self,
        parent: dict[str, Any],
        ctx: SpaceContext,
        models: Sequence[str],
        shares: dict[str, float],
        parent_m: tuple[float, float, float, float],
        floor: float,
        recovering: bool,
        profile: str,
        caps: dict[str, float | None],
        lat_map: dict[str, dict[str, float]],
    ) -> list[tuple[dict[str, Any], str]]:
        dom_pool = list(
            dict.fromkeys(
                [d for d, _ in sorted(shares.items(), key=lambda kv: -kv[1])]
                + list(self.domain_labels)
                + list(ctx.domain_labels)
            )
        )
        tasks = []
        glob_lat = lat_map.get("*") or {}
        for dom in dom_pool:
            if len(tasks) >= self.max_decision_domains:
                break
            raw = ctx.stats.get(dom) or ctx.stats.get("*") or {}
            st = {m: v for m, v in raw.items() if m in models}
            if len(st) < 2:
                continue
            d_lat = lat_map.get(dom) or glob_lat
            rows = sorted(
                [
                    (m, float(q), float(c), float(d_lat.get(m, glob_lat.get(m, 0.0))))
                    for m, (q, c) in st.items()
                ],
                key=lambda r: (-r[1], r[2]),
            )
            cur_desc = _summarize_dom_current(parent, dom)
            tasks.append((dom, float(shares.get(dom, 0.0)), rows, cur_desc))

        if not tasks:
            return []

        cands: list[tuple[dict[str, Any], str]] = []

        # Deterministic profile-aware structural seeds (cheap, immune to conservative LLM bias).
        max_c_cap = caps.get("max_cost")
        max_l_cap = caps.get("max_p95_ms")

        def _eligible_rows(
            rows: list[tuple[str, float, float, float]],
        ) -> list[tuple[str, float, float, float]]:
            out = [
                r
                for r in rows
                if (max_l_cap is None or r[3] <= 0.0 or r[3] <= max_l_cap * 0.92)
            ]
            return out or rows

        # Also prepare a profile-appropriate default fallback model so uncovered tail domains
        # don't stay pinned to a weak/slow V0 default model.
        glob_raw = ctx.stats.get("*") or {}
        glob_rows = [
            (m, float(q), float(c), float(glob_lat.get(m, 0.0)))
            for m, (q, c) in glob_raw.items()
            if m in models
        ]

        def _set_default_model(
            doc: dict[str, Any], pick_models: Sequence[str], mf: bool = False
        ) -> dict[str, Any]:
            if not pick_models:
                return doc
            rec = (doc.get("recipes") or [{}])[0]
            decs = [d for d in (rec.get("decisions") or []) if isinstance(d, dict)]
            target = None
            for d in decs:
                if d.get("name") == "default" or not d.get("rules"):
                    target = d
                    break
            if target is None:
                target = {
                    "name": "default",
                    "priority": 0,
                    "rules": {"operator": "AND", "conditions": []},
                    "modelRefs": [],
                    "algorithm": {"type": "static"},
                }
                decs.append(target)
                rec["decisions"] = decs
            target["modelRefs"] = [{"model": m} for m in pick_models]
            if mf and len(pick_models) >= 2:
                target["algorithm"] = {
                    "type": "multi_factor",
                    "multi_factor": {"weights": {"quality": 0.65, "cost": 0.35}},
                }
            else:
                target["algorithm"] = {"type": "static"}
            return doc

        def _profile_default_models() -> tuple[list[str], bool]:
            if not glob_rows:
                return [], False
            er = _eligible_rows(glob_rows)
            if profile == "quality_first":
                if max_c_cap is not None:
                    under = [r for r in er if r[2] <= max_c_cap * 1.5]
                    er = under or er
                best = max(er, key=lambda r: (r[1], -r[2]))[0]
                return [best], False
            if profile == "latency_first":
                best_q = max(r[1] for r in er)
                pool = [r for r in er if r[1] >= best_q - 0.06] or er
                best = min(pool, key=lambda r: (r[3] if r[3] > 0 else r[2], -r[1]))[0]
                return [best], False
            # cost_saver / balanced: strong quality-to-cost fallback
            best_q = max(r[1] for r in er)
            pool = [r for r in er if r[1] >= best_q - 0.14] or er
            top = sorted(pool, key=lambda r: (r[2], -r[1]))[:2]
            top_q = max(er, key=lambda r: r[1])
            picks = list(dict.fromkeys([r[0] for r in top] + [top_q[0]]))
            return picks[:3], True

        def_models, def_mf = _profile_default_models()

        if profile == "quality_first":
            for slack, tag in ((0.0, "profile:qf_maxq"), (0.02, "profile:qf_near")):
                seed_doc = _set_default_model(copy.deepcopy(parent), def_models, def_mf)
                for dom, _, rows, _ in tasks:
                    er = _eligible_rows(rows)
                    if max_c_cap is not None:
                        under = [r for r in er if r[2] <= max_c_cap * 1.5]
                        er = under or er
                    best_q = max(r[1] for r in er)
                    pick = min(
                        (r for r in er if r[1] >= best_q - slack),
                        key=lambda r: (r[2], r[3]),
                    )[0]
                    nxt = self._apply_domain_spec(
                        seed_doc, dom, "keep_static", pick, pick, 0.72, models, ctx
                    )
                    if nxt is not None:
                        seed_doc = nxt
                cands.append((seed_doc, tag))
        elif profile == "latency_first":
            for slack, tag in ((0.03, "profile:lf_tight"), (0.08, "profile:lf_fast")):
                seed_doc = _set_default_model(copy.deepcopy(parent), def_models, def_mf)
                for dom, _, rows, _ in tasks:
                    er = _eligible_rows(rows)
                    best_q = max(r[1] for r in er)
                    pool = [r for r in er if r[1] >= best_q - slack] or er
                    pick = min(
                        pool, key=lambda r: (r[3] if r[3] > 0 else r[2], r[2], -r[1])
                    )[0]
                    nxt = self._apply_domain_spec(
                        seed_doc, dom, "keep_static", pick, pick, 0.72, models, ctx
                    )
                    if nxt is not None:
                        seed_doc = nxt
                cands.append((seed_doc, tag))
        elif profile == "cost_saver":
            for slack, tag in ((0.04, "profile:cs_tight"), (0.10, "profile:cs_cheap")):
                seed_doc = _set_default_model(copy.deepcopy(parent), def_models, def_mf)
                for dom, _, rows, _ in tasks:
                    er = _eligible_rows(rows)
                    best_q = max(r[1] for r in er)
                    pool = [r for r in er if r[1] >= best_q - slack] or er
                    pick = min(pool, key=lambda r: (r[2], -r[1]))[0]
                    nxt = self._apply_domain_spec(
                        seed_doc, dom, "keep_static", pick, pick, 0.72, models, ctx
                    )
                    if nxt is not None:
                        seed_doc = nxt
                cands.append((seed_doc, tag))
        else:
            # balanced seed
            seed_doc = _set_default_model(copy.deepcopy(parent), def_models, def_mf)
            for dom, _, rows, _ in tasks:
                er = _eligible_rows(rows)
                best_q = max(r[1] for r in er)
                pool = [r for r in er if r[1] >= best_q - 0.06] or er
                pick = min(pool, key=lambda r: (r[2], -r[1]))[0]
                nxt = self._apply_domain_spec(
                    seed_doc, dom, "keep_static", pick, pick, 0.72, models, ctx
                )
                if nxt is not None:
                    seed_doc = nxt
            cands.append((seed_doc, "profile:bal_seed"))

        if (
            self.client is None
            or not self.client.available()
            or getattr(self.client, "model", None) == "none"
        ):
            return cands

        judgments: list[dict[str, Any]] = []
        with ThreadPoolExecutor(
            max_workers=min(self.decision_workers, len(tasks))
        ) as ex:
            futs = [
                ex.submit(
                    self._ask_decision_domain,
                    dom,
                    sh,
                    rows,
                    cur_desc,
                    parent_m,
                    floor,
                    recovering,
                    profile,
                    caps,
                )
                for dom, sh, rows, cur_desc in tasks
            ]
            for f in futs:
                j = f.result()
                if j:
                    judgments.append(j)
        if not judgments:
            return cands

        # 1. Full decision-model top-1 structural proposal across all judged domains.
        full_doc = _set_default_model(copy.deepcopy(parent), def_models, def_mf)
        for j in judgments:
            act = j["action"][0] or "keep_static"
            p1 = j["pick"][0]
            s1 = j["strong"][0] or j["best"]
            g1 = j["gate"][0]
            nxt = self._apply_domain_spec(
                full_doc, j["dom"], act, p1, s1, g1, models, ctx
            )
            if nxt is not None:
                full_doc = nxt
        cands.append((full_doc, "decision:full_top1"))

        # 2. High-confidence only proposal.
        conf_doc = copy.deepcopy(parent)
        changed_conf = False
        for j in judgments:
            if j["action"][2] >= 0.70 or j["pick"][2] >= 0.70:
                act = j["action"][0] or "keep_static"
                p1 = j["pick"][0]
                s1 = j["strong"][0] or j["best"]
                g1 = j["gate"][0]
                nxt = self._apply_domain_spec(
                    conf_doc, j["dom"], act, p1, s1, g1, models, ctx
                )
                if nxt is not None:
                    conf_doc = nxt
                    changed_conf = True
        if changed_conf:
            cands.append((conf_doc, "decision:conf_top1"))

        # 3. Single-domain surgical edits.
        ranked = sorted(
            judgments,
            key=lambda j: j["share"] * (1.2 - 0.5 * min(j["action"][2], j["pick"][2])),
            reverse=True,
        )
        for j in ranked[:6]:
            dom = j["dom"]
            p1, p2, _ = j["pick"]
            s1 = j["strong"][0] or j["best"]
            g1 = j["gate"][0]
            act1, act2, _ = j["action"]
            d1 = self._apply_domain_spec(
                parent, dom, act1 or "keep_static", p1, s1, g1, models, ctx
            )
            if d1 is not None:
                cands.append((d1, f"decision:dom:{dom}:{act1}"))
            if act2 and act2 != act1:
                d2 = self._apply_domain_spec(parent, dom, act2, p1, s1, g1, models, ctx)
                if d2 is not None:
                    cands.append((d2, f"decision:alt_act:{dom}:{act2}"))
            if p2 and p2 != p1:
                alt_doc = self._apply_domain_spec(
                    parent, dom, act1 or "keep_static", p2, s1, g1, models, ctx
                )
                if alt_doc is not None:
                    cands.append((alt_doc, f"decision:alt_pick:{dom}"))
            if (
                profile != "latency_first"
                and j in ranked[:3]
                and p1
                and s1
                and p1 != s1
                and act1 != "cascade"
            ):
                dc = self._apply_domain_spec(
                    parent, dom, "cascade", p1, s1, g1, models, ctx
                )
                if dc is not None:
                    cands.append((dc, f"decision:probe_casc:{dom}"))
        return cands

    # ---- Inner local subspace STAGE-BO (official ICML 2026 core) ----
    def _record_sub(
        self, dig: str, x: list[float], q: float, c: float, p95: float, err: float
    ) -> None:
        prev = self._archive.get(dig)
        if prev is None:
            q_u, c_u, l_u, e_u = q, c, p95, err
        else:
            q_u = 0.25 * float(prev["q"]) + 0.75 * q
            c_u = 0.25 * float(prev["c"]) + 0.75 * c
            l_u = 0.25 * float(prev.get("p95", p95)) + 0.75 * p95
            e_u = 0.25 * float(prev.get("err", err)) + 0.75 * err
        self._archive[dig] = {
            "x": list(x),
            "q": q_u,
            "c": c_u,
            "p95": l_u,
            "err": e_u,
            "round": self._round,
        }

    def _trim_archive(
        self,
        floor: float,
        caps: dict[str, float | None],
        profile: str,
        torch_mod: Any,
        is_non_dominated: Any,
    ) -> None:
        if len(self._archive) <= self.max_hist:
            return
        keys = list(self._archive.keys())
        rows = [self._archive[k] for k in keys]
        keep: set[str] = set()
        mc = caps.get("max_cost")
        ml = caps.get("max_p95_ms")
        feas_idx = [
            i
            for i, r in enumerate(rows)
            if r["q"] + 1e-12 >= floor
            and (mc is None or r["c"] <= mc + 1e-12)
            and (ml is None or r["p95"] <= 0.0 or r["p95"] <= ml + 1e-6)
        ]
        if feas_idx:
            if profile == "latency_first":
                Y = torch_mod.tensor(
                    [[rows[i]["q"], -rows[i]["p95"]] for i in feas_idx],
                    dtype=torch_mod.double,
                )
            else:
                Y = torch_mod.tensor(
                    [[rows[i]["q"], -rows[i]["c"]] for i in feas_idx],
                    dtype=torch_mod.double,
                )
            mask = is_non_dominated(Y).tolist()
            for idx, ok in zip(feas_idx, mask):
                if ok:
                    keep.add(keys[idx])
        recent = sorted(keys, key=lambda k: self._archive[k]["round"], reverse=True)
        for k in recent:
            if len(keep) >= self.max_hist:
                break
            keep.add(k)
        self._archive = {k: self._archive[k] for k in keep}

    def _fit_model_list_fast(
        self, mods: dict[str, Any], train_x: Any, train_y: Any
    ) -> Any:
        SingleTaskGP = mods["SingleTaskGP"]
        ModelListGP = mods["ModelListGP"]
        Standardize = mods["Standardize"]
        ExactMLL = mods["ExactMarginalLogLikelihood"]
        fit_mll = mods["fit_gpytorch_mll"]
        gpytorch = mods["gpytorch"]

        n_cols = int(train_y.shape[-1])
        do_fit = (
            self._gp_states[0] is None
            or self._gp_states[1] is None
            or (self._round - self._last_fit_round) >= self.refit_every
        )
        gp_list = []
        for col in (0, 1):
            gp = SingleTaskGP(
                train_x, train_y[..., col : col + 1], outcome_transform=Standardize(m=1)
            )
            if self._gp_states[col] is not None:
                with contextlib.suppress(Exception):
                    gp.load_state_dict(self._gp_states[col], strict=False)
            if do_fit:
                mll = ExactMLL(gp.likelihood, gp)
                with gpytorch.settings.cholesky_jitter(1e-3):
                    fit_mll(mll, optimizer_kwargs={"options": {"maxiter": 20}})
                self._gp_states[col] = {
                    k: v.detach().clone()
                    for k, v in gp.state_dict().items()
                    if not k.startswith("outcome_transform.")
                }
            gp_list.append(gp)
        if do_fit:
            self._last_fit_round = self._round

        for col in range(2, n_cols):
            gp_con = SingleTaskGP(
                train_x, train_y[..., col : col + 1], outcome_transform=Standardize(m=1)
            )
            src = 0 if col == 2 else 1
            if self._gp_states[src] is not None:
                with contextlib.suppress(Exception):
                    gp_con.load_state_dict(self._gp_states[src], strict=False)
            gp_list.append(gp_con)
        return ModelListGP(*gp_list)

    @staticmethod
    def _relax_bounds(aux_targets, full_bounds):
        feasible = aux_targets >= full_bounds
        if (~feasible.any(dim=0)).any():
            has_feas = feasible.any(dim=0)
            full_bounds = full_bounds.clone()
            full_bounds[~has_feas] = aux_targets[:, ~has_feas].max(dim=0).values
        return full_bounds

    def _stage_bo_subspace(
        self,
        mods: dict[str, Any],
        dim: int,
        floor: float,
        caps: dict[str, float | None],
        profile: str,
        cost_scale: float,
        lat_scale: float,
        x_center: Sequence[float],
        recovering: bool,
        large_bank: bool,
    ) -> list[tuple[list[float], str]]:
        torch = mods["torch"]
        rows = list(self._archive.values())
        train_x = torch.tensor([r["x"] for r in rows], dtype=torch.double).clamp(
            0.0, 1.0
        )
        use_lat_obj = profile == "latency_first" and lat_scale > 1.0
        if use_lat_obj:
            train_obj = torch.tensor(
                [[r["q"] * 100.0, -(r["p95"] / lat_scale) * 100.0] for r in rows],
                dtype=torch.double,
            )
        else:
            train_obj = torch.tensor(
                [[r["q"] * 100.0, -(r["c"] / cost_scale) * 100.0] for r in rows],
                dtype=torch.double,
            )

        con_cols: list[list[float]] = [[(r["q"] - floor) * 100.0 for r in rows]]
        if caps.get("max_cost") is not None:
            mc = float(caps["max_cost"])
            con_cols.append([((mc - r["c"]) / cost_scale) * 100.0 for r in rows])
        if caps.get("max_p95_ms") is not None and lat_scale > 1.0:
            ml = float(caps["max_p95_ms"])
            con_cols.append([((ml - r["p95"]) / lat_scale) * 100.0 for r in rows])
        if any(r["err"] > 0.0 for r in rows) and caps.get("max_error_rate") is not None:
            me = float(caps["max_error_rate"])
            con_cols.append([(me - r["err"]) * 100.0 for r in rows])
        n_con = len(con_cols)
        train_con = torch.tensor(list(zip(*con_cols)), dtype=torch.double)
        train_y = torch.cat([train_obj, train_con], dim=-1)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = self._fit_model_list_fast(mods, train_x, train_y)
            prob = _ProblemAdapter(dim, torch, num_constraints=n_con)
            sbo = mods["ConstrainedStageBO"](
                prob,
                noise_se=torch.tensor([0.01, 0.01], dtype=torch.double),
                seed=self.rng.randint(0, 100000),
            )
            _, post_mean, post_x = sbo.get_pareto_constrained_nsga2(
                model,
                ThompsonSampling=True,
                max_gen=self.nsga_gen,
                seed=self.rng.randint(0, 100000),
            )
            self._iter += 1
            pf_obj = (
                post_mean[:, :2]
                if post_mean.numel() > 0
                else torch.empty(0, 2, dtype=torch.double)
            )
            if recovering or profile == "quality_first":
                iter_arg = 0
            elif profile in {"cost_saver", "latency_first"}:
                iter_arg = 1
            else:
                iter_arg = self._iter
            constraint_values, _, _, obj_idx = mods["select_constraint_via_maxmin"](
                posterior_pareto_front=pf_obj,
                train_obj=train_obj,
                iteration=iter_arg,
            )
            obj_mask = torch.arange(2, dtype=torch.long) != obj_idx
            aux_targets = torch.cat([train_obj[:, obj_mask], train_con], dim=-1)
            full_bounds = torch.cat(
                [constraint_values, torch.zeros(n_con, dtype=torch.double)]
            )
            full_bounds = self._relax_bounds(aux_targets, full_bounds)

            keep_indices = [i for i in range(2 + n_con) if i != obj_idx]
            objective = mods["GenericMCObjective"](lambda Z, X=None: Z[..., obj_idx])

            def constraint_callable(Z, X=None):
                return (full_bounds - Z[..., keep_indices]).max(dim=-1).values

            sampler = mods["SobolQMCNormalSampler"](sample_shape=torch.Size([32]))
            acq = mods["qLogNoisyExpectedImprovement"](
                model=model,
                X_baseline=train_x,
                sampler=sampler,
                prune_baseline=True,
                constraints=[constraint_callable],
                objective=objective,
            )
            center = torch.tensor(x_center, dtype=torch.double)
            tr_bounds = torch.stack(
                [
                    (center - self._tr_radius).clamp(0.0, 1.0),
                    (center + self._tr_radius).clamp(0.0, 1.0),
                ]
            )
            cand_tr, _ = mods["optimize_acqf"](
                acq_function=acq,
                bounds=tr_bounds,
                q=1,
                num_restarts=2,
                raw_samples=32,
                options={"batch_limit": 5, "maxiter": 20},
            )

        c_vec = cand_tr[0].detach().cpu().tolist()
        out: list[tuple[list[float], str]] = [(c_vec, "sub_sbo:cei")]
        if post_x.numel() > 0 and post_mean.shape[0] > 0:
            n_pf = post_mean.shape[0]
            order_c = torch.argsort(post_mean[:, 1], descending=True).tolist()
            order_q = torch.argsort(post_mean[:, 0], descending=True).tolist()
            max_picks = 10 if large_bank else 3
            stride = max(1, n_pf // max_picks)
            spread = [order_c[i] for i in range(0, n_pf, stride)]
            picks = list(dict.fromkeys(order_c[:3] + order_q[:3] + spread))[:max_picks]
            for idx in picks:
                out.append((post_x[idx].detach().cpu().tolist(), "sub_sbo:ts_pf"))
        return out

    def _is_better_for_profile(
        self,
        cand_m: tuple[float, float, float, float],
        ref_m: tuple[float, float, float, float],
        profile: str,
        floor: float,
        caps: dict[str, float | None],
        cost_scale: float,
        lat_scale: float,
        delta: float,
    ) -> bool:
        q, c, p95, err = cand_m
        rq, rc, rp95, rerr = ref_m
        cv = self._violation(q, c, p95, err, floor, caps, cost_scale, lat_scale)
        rv = self._violation(rq, rc, rp95, rerr, floor, caps, cost_scale, lat_scale)
        if rv > 1e-12:
            return cv + 1e-12 < rv
        if cv > 1e-12:
            return False
        if profile == "quality_first":
            return (q > rq + 1e-12) or (q + 1e-12 >= rq and c + 1e-12 < rc)
        if profile == "latency_first":
            if rp95 > 0.0 and p95 > 0.0:
                return (
                    (p95 + 1e-6 < rp95 and q + 1e-12 >= max(floor, rq - delta))
                    or (p95 <= rp95 + 1e-6 and q > rq + 1e-12)
                    or (p95 <= rp95 + 1e-6 and q + 1e-12 >= rq and c + 1e-12 < rc)
                )
            return (q + 1e-12 >= rq and c + 1e-12 < rc) or (
                q > rq + 1e-12 and c <= rc + 1e-12
            )
        if profile == "cost_saver":
            return (c + 1e-12 < rc and q + 1e-12 >= max(floor, rq - delta)) or (
                c <= rc + 1e-12 and q > rq + 1e-12
            )
        q_ok = q + 1e-12 >= rq
        c_ok = c <= rc + 1e-12
        better = (q > rq + 1e-12) or (c + 1e-12 < rc)
        return q_ok and c_ok and better

    def _sort_key_for_profile(
        self,
        m: tuple[float, float, float, float],
        profile: str,
        floor: float,
        caps: dict[str, float | None],
        cost_scale: float,
        lat_scale: float,
    ) -> tuple[float, ...]:
        q, c, p95, err = m
        viol = self._violation(q, c, p95, err, floor, caps, cost_scale, lat_scale)
        if profile == "quality_first":
            return (viol, -q, c, p95)
        if profile == "latency_first":
            return (viol, p95, -q, c)
        if profile == "cost_saver":
            return (viol, c, -q, p95)
        return (viol, c / max(cost_scale, 1e-6) - 2.0 * q, -q, c)

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        self._round += 1
        ctx = build_context(
            inventory, intent, self.evidence, goal, domain_labels=self.domain_labels
        )
        models = _eligible_models(ctx)
        parent = copy.deepcopy(version.document)
        parent, _ = ensure_decision_models(
            parent, models, never_route=set(ctx.never_route or ())
        )
        parent_dig = _stable_digest(parent)
        parent_m = self._eval(parent)
        parent_q, parent_c, parent_p95, parent_err = parent_m
        used = 1

        profile = self._norm_profile(goal.profile)
        caps = self._extract_caps(goal)

        drifted = False
        if self._last_parent_qc is not None and self._last_parent_qc[0] == parent_dig:
            dq = abs(parent_q - self._last_parent_qc[1])
            dc = abs(parent_c - self._last_parent_qc[2]) / max(
                self._last_parent_qc[2], 1e-9
            )
            dl = (
                abs(parent_p95 - self._last_parent_qc[3])
                / max(self._last_parent_qc[3], 1.0)
                if self._last_parent_qc[3] > 0
                else 0.0
            )
            if dq > 0.03 or dc > 0.10 or dl > 0.15:
                drifted = True
        self._last_parent_qc = (parent_dig, parent_q, parent_c, parent_p95)
        if self._cost_scale is None or parent_c > self._cost_scale:
            self._cost_scale = max(parent_c, 1e-6)
        if parent_p95 > 0.0 and (
            self._lat_scale is None or parent_p95 > self._lat_scale
        ):
            self._lat_scale = max(parent_p95, 1.0)
        cost_scale = float(self._cost_scale or 1.0)
        lat_scale = float(self._lat_scale or 0.0)

        bank_n = int(getattr(self.backend, "bank_size", lambda: 0)())
        live_n = int(
            getattr(self.backend, "n_cases", 0)
            or getattr(getattr(self.backend, "inner", None), "n_cases", 0)
        )
        has_bank = hasattr(self.backend, "run_bank")
        large_bank = (
            (bank_n >= self.min_bank) if has_bank else (live_n >= 120 or not has_bank)
        )
        eff_budget = (
            self.max_evaluations if large_bank else min(self.max_evaluations, 16)
        )

        delta = float(goal.non_inferior_delta)
        rel_floor = parent_q - delta
        abs_floor = float(goal.min_quality) if goal.min_quality is not None else None
        if abs_floor is None:
            floor = rel_floor
        elif parent_q + 1e-12 >= abs_floor:
            floor = max(rel_floor, abs_floor)
        else:
            floor = abs_floor
        parent_viol = self._violation(
            parent_q,
            parent_c,
            parent_p95,
            parent_err,
            floor,
            caps,
            cost_scale,
            lat_scale,
        )
        recovering = in_recovery(goal, parent_q) or (parent_viol > 1e-12)

        round_evals: dict[
            str, tuple[float, float, float, float, dict[str, Any], str]
        ] = {}

        def _eval_doc(
            doc: dict[str, Any], origin: str
        ) -> tuple[str, float, float, float, float] | None:
            nonlocal used, cost_scale, lat_scale
            if used >= eff_budget:
                return None
            dig = _stable_digest(doc)
            if dig == parent_dig or dig in round_evals:
                return None
            q, c, p95, err = self._eval(doc)
            used += 1
            if c > cost_scale:
                self._cost_scale = cost_scale = max(c, 1e-6)
            if p95 > lat_scale:
                self._lat_scale = lat_scale = max(p95, 1.0)
            round_evals[dig] = (q, c, p95, err, doc, origin)
            return dig, q, c, p95, err

        shares: dict[str, float] = {}
        lat_map: dict[str, dict[str, float]] = {}
        if self.evidence is not None:
            try:
                bundle = self.evidence.query("latest", goal)
                shares = self._domain_shares(bundle.items)
                lat_map = self._model_latencies(bundle.items)
            except Exception:
                shares = {}
                lat_map = {}
        top_domains = [d for d, _ in sorted(shares.items(), key=lambda kv: -kv[1])]

        run_decision = (
            self._round == 1
            or drifted
            or recovering
            or (self._round - self._last_decision_round) >= self.decision_every
            or self._stall >= 2
        )
        best_struct_doc = parent
        best_struct_m = parent_m
        if run_decision:
            self._last_decision_round = self._round
            decision_cands = self._decision_structural_candidates(
                parent,
                ctx,
                models,
                shares,
                parent_m,
                floor,
                recovering,
                profile,
                caps,
                lat_map,
            )
            for doc, tag in decision_cands:
                res = _eval_doc(doc, tag)
                if res is None:
                    continue
                _, q, c, p95, err = res
                cand_m = (q, c, p95, err)
                if self._is_better_for_profile(
                    cand_m,
                    best_struct_m,
                    profile,
                    floor,
                    caps,
                    cost_scale,
                    lat_scale,
                    delta,
                ):
                    best_struct_doc, best_struct_m = doc, cand_m

        sub = _SubspaceHandle(best_struct_doc, top_domains)
        if sub.dim >= 1 and used < eff_budget:
            if (
                drifted
                or self._sub_sig != sub.signature
                or best_struct_doc is not parent
            ):
                self._archive.clear()
                self._gp_states = [None, None]
                self._last_fit_round = -999
                self._sub_sig = sub.signature
                self._tr_radius = 0.35

            x0 = sub.encode(best_struct_doc)
            self._record_sub(_stable_digest(best_struct_doc), x0, *best_struct_m)

            min_init = min(8, max(4, sub.dim + 2))
            attempts = 0
            while (
                len(self._archive) < min_init
                and used < eff_budget
                and attempts < min_init * 3
            ):
                attempts += 1
                xp = list(x0)
                k = self.rng.randint(1, min(2, sub.dim))
                for j in self.rng.sample(range(sub.dim), k):
                    xp[j] = min(1.0, max(0.0, xp[j] + self.rng.gauss(0.0, 0.25)))
                doc = sub.decode(best_struct_doc, xp, models, ctx)
                if doc is None:
                    continue
                res = _eval_doc(doc, "sub_sbo:init")
                if res is not None:
                    self._record_sub(res[0], xp, res[1], res[2], res[3], res[4])

            if len(self._archive) >= 4 and used < eff_budget:
                sub_cands: list[tuple[list[float], str]] = []
                try:
                    mods = _ensure_stage_bo_imports()
                    self._trim_archive(
                        floor, caps, profile, mods["torch"], mods["is_non_dominated"]
                    )
                    sub_cands = self._stage_bo_subspace(
                        mods,
                        sub.dim,
                        floor,
                        caps,
                        profile,
                        cost_scale,
                        lat_scale,
                        x0,
                        recovering,
                        large_bank,
                    )
                except Exception:
                    # Graceful fallback when optional STAGE-BO / BoTorch deps are absent.
                    rem = max(0, min(6, eff_budget - used))
                    for _ in range(rem):
                        xp = [
                            min(
                                1.0,
                                max(
                                    0.0, v + self.rng.gauss(0.0, self._tr_radius * 0.5)
                                ),
                            )
                            for v in x0
                        ]
                        sub_cands.append((xp, "sub_sbo:fallback_tr"))
                for xv, tag in sub_cands:
                    if used >= eff_budget:
                        break
                    doc = sub.decode(best_struct_doc, xv, models, ctx)
                    if doc is None:
                        continue
                    res = _eval_doc(doc, tag)
                    if res is not None:
                        self._record_sub(res[0], xv, res[1], res[2], res[3], res[4])

        incumbents: list[
            tuple[tuple[float, float, float, float], dict[str, Any], str]
        ] = []
        for _dig, (q, c, p95, err, doc, origin) in round_evals.items():
            cand_m = (q, c, p95, err)
            if not self._is_better_for_profile(
                cand_m, parent_m, profile, floor, caps, cost_scale, lat_scale, delta
            ):
                continue
            incumbents.append((cand_m, doc, origin))

        if incumbents:
            self._stall = 0
            self._tr_radius = min(0.55, self._tr_radius * 1.2)
        else:
            self._stall += 1
            self._tr_radius = max(0.12, self._tr_radius * 0.85)

        incumbents.sort(
            key=lambda t: self._sort_key_for_profile(
                t[0], profile, floor, caps, cost_scale, lat_scale
            )
        )

        out: list[Candidate] = []
        for (q, c, p95, _err), doc, origin in incumbents[: self.top_k]:
            lat_msg = (
                f", p95 {parent_p95:.0f}->{p95:.0f}ms"
                if (parent_p95 > 0 or p95 > 0)
                else ""
            )
            cand = build_candidate(
                self.name,
                version,
                doc,
                f"STAGE-BO[{profile}] ({origin}): q {parent_q:.3f}->{q:.3f}, c {parent_c:.4f}->{c:.4f}{lat_msg}, evals={used}, decision={self.decision_calls}/{self.decision_cache_hits}",
                findings,
            )
            if cand is not None and not doc_validation_errors(cand.document):
                out.append(cand)
        return out
