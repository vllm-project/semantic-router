"""Bayesian-optimization proposer for declared numeric tunables."""

from __future__ import annotations

import random
from typing import Sequence

from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.evolve.bayesopt import BayesOpt1D
from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.models import (
    Candidate,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
)
from recipe_lab.rsi.ports import ReplayBackendPort


class ThresholdBOProposer:
    """Coordinate-wise GP/EI search of every (decision, tunable) on the calib split."""

    name = "threshold_bo"

    def __init__(
        self,
        backend: ReplayBackendPort,
        *,
        rng: random.Random | None = None,
        n_init: int = 4,
        n_iter: int = 7,
        min_gain: float = 1e-4,
    ) -> None:
        self.backend = backend
        self.rng = rng or random.Random(0)
        self.n_init, self.n_iter, self.min_gain = n_init, n_iter, min_gain

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        tuns = R.tunables(version.document)
        if not tuns:
            return []
        ref = summarize(self.backend.run(version.document, "calib"))
        objective = make_objective(goal, ref)

        def score(doc: dict) -> float:
            return objective(summarize(self.backend.run(doc, "calib")))

        doc = version.document
        base_score = score(doc)
        moved: list[str] = []
        for dec in R.decisions(version.document):
            for t in tuns:
                cur = R.get_param(doc, dec["name"], t.param, (t.lo + t.hi) / 2)
                bo = BayesOpt1D(
                    t.lo, t.hi, rng=self.rng, n_init=self.n_init, n_iter=self.n_iter
                )
                res = bo.optimize(
                    lambda x, d=dec["name"], p=t.param: score(
                        R.with_param(doc, d, p, x)
                    ),
                    seeds=[cur],
                )
                cur_score = score(doc)
                if res.best_y > cur_score + self.min_gain:
                    doc = R.with_param(doc, dec["name"], t.param, round(res.best_x, 4))
                    moved.append(f"{dec['name']}.{t.param}={res.best_x:.3f}")
        if not moved:
            return []
        cand = build_candidate(
            self.name,
            version,
            doc,
            "bayes-opt tunables: "
            + ", ".join(moved)
            + f" (calib objective {base_score:+.4f} -> {score(doc):+.4f})",
            findings,
        )
        return [cand] if cand else []
