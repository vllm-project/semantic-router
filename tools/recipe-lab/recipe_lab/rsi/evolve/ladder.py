"""Posterior-ranked modelRefs search.

For each decision, enumerate one-step neighbours of its candidate set (drop,
add, swap), replay each neighbour on the calib split through the replay port,
and rank them by the Bayesian-bootstrap posterior of the paired
(quality, cost) change against the current recipe. A neighbour is proposed only
if P[quality non-inferior] >= ``min_prob`` and its expected primary-objective
gain is positive. Because the draws are paired by case, noise from case mix
cancels; because they are posterior draws, small samples yield low
probabilities instead of spurious wins.

The calib split is for proposing only. Acceptance is decided by the evaluator
on disjoint data.
"""

from __future__ import annotations

import copy
import random
from typing import Sequence

from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.models import (
    Candidate,
    CaseResult,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
)
from recipe_lab.rsi.evolve.objective import in_recovery, summarize
from recipe_lab.rsi.ports import ReplayBackendPort


def posterior_deltas(
    base: Sequence[CaseResult],
    new: Sequence[CaseResult],
    rng: random.Random,
    draws: int,
) -> list[tuple[float, float]]:
    """Bayesian-bootstrap draws of (delta_quality, delta_cost), new minus base."""
    b = {r.case_id: r for r in base}
    pairs = [(b[r.case_id], r) for r in new if r.case_id in b]
    if not pairs:
        return []
    dq = [n.correct - o.correct for o, n in pairs]
    dc = [n.cost - o.cost for o, n in pairs]
    k = len(pairs)
    out = []
    for _ in range(draws):
        w = [rng.expovariate(1.0) for _ in range(k)]
        tot = sum(w)
        out.append(
            (
                sum(wi * x for wi, x in zip(w, dq)) / tot,
                sum(wi * x for wi, x in zip(w, dc)) / tot,
            )
        )
    return out


class BayesianLadderProposer:
    name = "bayes_ladder"

    def __init__(
        self,
        backend: ReplayBackendPort,
        *,
        rng: random.Random | None = None,
        draws: int = 100,
        min_prob: float = 0.7,
        top_k: int = 4,
    ) -> None:
        self.backend = backend
        self.rng = rng or random.Random(0)
        self.draws, self.min_prob, self.top_k = draws, min_prob, top_k

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        eligible = inventory.eligible(intent.redlines.never_route)
        order = {m: i for i, m in enumerate(inventory.cost_order or eligible)}
        base = self.backend.run(version.document, "calib")
        cost_first = goal.profile not in {
            "quality_first",
            "agent_stable",
        } and not in_recovery(goal, summarize(base)["quality"])

        scored: list[tuple[float, Candidate]] = []
        for dec in R.decisions(version.document):
            cur = R.model_names(dec)
            for new_set, label in self._neighbours(cur, eligible):
                new_set = sorted(new_set, key=lambda m: order.get(m, len(order)))
                doc = copy.deepcopy(version.document)
                for d in R.decisions(doc):
                    if d["name"] == dec["name"]:
                        R.set_models(d, new_set)
                draws = posterior_deltas(
                    base, self.backend.run(doc, "calib"), self.rng, self.draws
                )
                if not draws:
                    continue
                p_ok = sum(
                    1 for dq, _ in draws if dq >= -goal.non_inferior_delta
                ) / len(draws)
                e_dq = sum(q for q, _ in draws) / len(draws)
                e_dc = sum(c for _, c in draws) / len(draws)
                gain = -e_dc if cost_first else e_dq
                if p_ok < self.min_prob or gain <= 0:
                    continue
                cand = build_candidate(
                    self.name,
                    version,
                    doc,
                    f"{label} on {dec['name']}: P(non-inferior)={p_ok:.2f} "
                    f"E[dq]={e_dq:+.3f} E[dcost]={e_dc:+.3f}",
                    findings,
                )
                if cand is not None:
                    scored.append((gain * p_ok, cand))
        scored.sort(key=lambda t: -t[0])
        return [c for _, c in scored[: self.top_k]]

    @staticmethod
    def _neighbours(
        cur: Sequence[str], eligible: Sequence[str]
    ) -> list[tuple[list[str], str]]:
        out: list[tuple[list[str], str]] = []
        if len(cur) > 1:
            for m in cur:
                out.append(([x for x in cur if x != m], f"drop {m}"))
        pool = [m for m in eligible if m not in cur]
        for m in pool:
            out.append((list(cur) + [m], f"add {m}"))
        for old in cur:
            for m in pool:
                out.append(([x for x in cur if x != old] + [m], f"swap {old}->{m}"))
        return out
