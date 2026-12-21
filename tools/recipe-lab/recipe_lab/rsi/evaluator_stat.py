"""Evaluator with statistical acceptance gates over a ReplayBackendPort.

Tiers map to independent data draws so that confirmations are not reusing the
same noise:

    validate -> schema only
    replay   -> backend split "dev" (fixed)
    shadow   -> backend split "live", fresh epoch
    live     -> backend split "live", fresh epoch
    canary   -> backend split "live", fresh epoch

A candidate PASSes a data tier only if (1) quality is non-inferior to the
baseline by a one-sided paired test at ``alpha`` and (2) it shows a significant
gain on the profile's primary objective. FAIL means significantly worse than
the non-inferiority margin; everything else is INCONCLUSIVE and never ships.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from recipe_lab.rsi.evolve.objective import in_recovery, summarize
from recipe_lab.rsi.evolve.stats import non_inferiority, paired_diff_ci
from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import (
    Candidate,
    CaseResult,
    ResolvedGoal,
    Verdict,
    VerdictResult,
    Version,
)
from recipe_lab.rsi.ports import ReplayBackendPort
from recipe_lab.rsi.validate import schema_errors

_DATA_TIERS = {
    "replay": ("dev", False),
    "shadow": ("live", True),
    "live": ("live", True),
    "canary": ("live", True),
}


def _pair(base: Sequence[CaseResult], cand: Sequence[CaseResult]):
    b = {r.case_id: r for r in base}
    return [(b[r.case_id], r) for r in cand if r.case_id in b]


class StatisticalReplayEvaluator:
    def __init__(
        self,
        backend: ReplayBackendPort,
        *,
        alpha: float = 0.05,
        min_n: int = 30,
        require_gain: bool = True,
        anchor_budget: float = 2.0,
        seed: int = 0,
        complexity_penalty: float = 0.0,
        simplify_cost_tol: float = 0.05,
    ) -> None:
        # A change must earn its size: each component it adds has to pay for itself by
        # ``complexity_penalty`` (a fraction of baseline cost); each it removes is a gain
        # on its own as long as cost stays within ``simplify_cost_tol``.
        self.complexity_penalty = complexity_penalty
        self.simplify_cost_tol = simplify_cost_tol
        self.backend = backend
        self.alpha = alpha
        self.min_n = min_n
        self.require_gain = require_gain
        self.rng = random.Random(seed)
        self.anchor_budget = anchor_budget
        self.anchor: dict | None = None  # first-seen baseline document
        self._epoch = 0
        self._last_baseline: dict[str, float] = {}

    def baseline_metrics(
        self, version: Version, goal: ResolvedGoal
    ) -> dict[str, float]:
        """Baseline summary on the same fresh live draw the last canary used."""
        return dict(self._last_baseline)

    def evaluate(
        self,
        candidate: Candidate,
        tiers: Sequence[str],
        baseline: Version,
        goal: ResolvedGoal,
    ) -> list[Verdict]:
        self._epoch += 1
        if self.anchor is None:
            self.anchor = baseline.document
        out: list[Verdict] = []
        failed_early = False
        for k, tier in enumerate(tiers):
            if tier == "validate":
                errs = schema_errors(candidate.document)
                out.append(
                    self._verdict(
                        candidate,
                        tier,
                        baseline,
                        VerdictResult.FAIL if errs else VerdictResult.PASS,
                        {},
                        "; ".join(errs),
                    )
                )
                failed_early = failed_early or bool(errs)
                continue
            if tier not in _DATA_TIERS or failed_early:
                continue
            split, fresh = _DATA_TIERS[tier]
            epoch = self._epoch * 10 + k if fresh else 0
            base = self.backend.run(baseline.document, split, epoch=epoch)
            cand = self.backend.run(candidate.document, split, epoch=epoch)
            anchor = (
                self.backend.run(self.anchor, split, epoch=epoch)
                if self.anchor_budget > 0 and self.anchor is not baseline.document
                else None
            )
            result, metrics, detail = self._judge(
                base,
                cand,
                goal,
                anchor,
                self._dsize(baseline.document, candidate.document),
            )
            if tier == "canary":
                self._last_baseline = summarize(base)
            out.append(
                self._verdict(candidate, tier, baseline, result, metrics, detail)
            )
            if result == VerdictResult.FAIL:
                failed_early = True
        return out

    @staticmethod
    def _dsize(base_doc, cand_doc) -> int:
        from recipe_lab.rsi.prune.components import size

        try:
            return size(cand_doc) - size(base_doc)
        except Exception:
            return 0

    def _judge(self, base, cand, goal: ResolvedGoal, anchor=None, dsize: int = 0):
        pairs = _pair(base, cand)
        q_d = [c.correct - b.correct for b, c in pairs]
        c_gain = [b.cost - c.cost for b, c in pairs]
        res, q_ci = non_inferiority(
            q_d,
            goal.non_inferior_delta,
            alpha=self.alpha,
            min_n=self.min_n,
            rng=self.rng,
        )
        cost_ci = paired_diff_ci(c_gain, alpha=self.alpha, rng=self.rng)
        base_sum = summarize(base)
        base_q = base_sum["quality"]
        base_cost = base_sum["cost"]
        pen = self.complexity_penalty * max(dsize, 0)
        if goal.profile == "latency_first" and not in_recovery(goal, base_q):
            lat_gain = [b.latency_ms - c.latency_ms for b, c in pairs]
            lat_ci = paired_diff_ci(lat_gain, alpha=self.alpha, rng=self.rng)
            base_lat = max(float(base_sum.get("p95_ms", 0.0)), 1.0)
            gain_ok = lat_ci.lo > pen * base_lat or (
                float(summarize(cand).get("p95_ms", 0.0)) + 1e-6
                < float(base_sum.get("p95_ms", 0.0))
                and q_ci.lo >= -goal.non_inferior_delta
            )
        else:
            cost_first = goal.profile not in {
                "quality_first",
                "agent_stable",
            } and not in_recovery(goal, base_q)
            gain_ok = (cost_ci.lo > pen * base_cost) if cost_first else (q_ci.lo > pen)
            if dsize < 0 and cost_ci.lo > -self.simplify_cost_tol * base_cost:
                gain_ok = (
                    True  # fewer components at no meaningful cost is an improvement
                )
        metrics = summarize(cand)
        metrics.update(
            {
                "base_quality": base_sum["quality"],
                "base_cost": base_sum["cost"],
                "base_p95_ms": base_sum.get("p95_ms", 0.0),
                "base_error_rate": base_sum.get("error_rate", 0.0),
                "dq": q_ci.mean,
                "dq_lo": q_ci.lo,
                "cost_gain": cost_ci.mean,
                "cost_gain_lo": cost_ci.lo,
                "improvement": 1.0 if gain_ok else 0.0,
            }
        )
        detail = f"non_inferiority={res} dq={q_ci.mean:+.4f}[{q_ci.lo:+.4f}] cost_gain={cost_ci.mean:+.5f}[{cost_ci.lo:+.5f}]"
        # Optional absolute cost / latency caps from intent.
        c_cfg = (goal.constraints or {}).get("cost") or {}
        max_c = c_cfg.get("max_cost")
        if max_c is None and c_cfg.get("max_cost_per_1k") is not None:
            max_c = float(c_cfg["max_cost_per_1k"]) / 1000.0
        if max_c is not None:
            mc = float(max_c)
            if (
                float(base_sum["cost"]) <= mc + 1e-12
                and float(metrics["cost"]) > mc + 1e-12
            ):
                return (
                    VerdictResult.FAIL,
                    metrics,
                    detail + f" above_max_cost={mc:.6f}",
                )
        l_cfg = (goal.constraints or {}).get("latency") or {}
        max_lat = l_cfg.get("max_p95_ms")
        if max_lat is not None and float(metrics.get("p95_ms", 0.0)) > 0.0:
            ml = float(max_lat)
            if (
                float(base_sum.get("p95_ms", 0.0)) <= ml + 1e-6
                and float(metrics["p95_ms"]) > ml + 1e-6
            ):
                return (
                    VerdictResult.FAIL,
                    metrics,
                    detail + f" above_max_p95_ms={ml:.1f}",
                )
        # Absolute SLO from intent (same metric space as this evaluator).
        if goal.min_quality is not None:
            mq = float(goal.min_quality)
            cq = float(metrics["quality"])
            bq = float(base_sum["quality"])
            if bq + 1e-12 >= mq and cq + 1e-12 < mq:
                return (
                    VerdictResult.FAIL,
                    metrics,
                    detail + f" below_min_quality={mq:.4f}",
                )
            if bq + 1e-12 < mq and cq + 1e-12 < bq:
                return (
                    VerdictResult.FAIL,
                    metrics,
                    detail + " recovery_quality_regression",
                )
        if res == "PASS" and anchor is not None:
            # Cumulative guard: chained "within delta" steps must not erode quality
            # below ``anchor_budget * delta`` of the first deployed recipe.
            a_d = [c.correct - a.correct for a, c in _pair(anchor, cand)]
            a_res, a_ci = non_inferiority(
                a_d,
                self.anchor_budget * goal.non_inferior_delta,
                alpha=self.alpha,
                min_n=self.min_n,
                rng=self.rng,
            )
            metrics["dq_anchor_lo"] = a_ci.lo
            if a_res != "PASS":
                return (
                    (
                        VerdictResult.FAIL
                        if a_res == "FAIL"
                        else VerdictResult.INCONCLUSIVE
                    ),
                    metrics,
                    detail + f" anchor={a_res}",
                )
        if res == "PASS" and self.require_gain and not gain_ok:
            return VerdictResult.INCONCLUSIVE, metrics, detail + " no_significant_gain"
        return VerdictResult(res), metrics, detail

    @staticmethod
    def _verdict(candidate, tier, baseline, result, metrics, detail) -> Verdict:
        return Verdict(
            id=new_id("vdt"),
            candidate_id=candidate.id,
            tier=tier,
            result=result,
            metrics=metrics,
            baseline_version=baseline.id,
            detail=detail,
        )
