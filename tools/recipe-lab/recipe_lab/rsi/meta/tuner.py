"""Tune the improver's policy against its own history.

``trial(policy, seed)`` runs the improver once on frozen history and returns
how good its best result was, scored on data the search never saw. A change to
the policy is kept only when it beats the current one on paired seeds with a
confidence interval above zero; otherwise the current policy stays.
"""

from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass, field
from typing import Callable

from recipe_lab.rsi.evolve.stats import paired_diff_ci
from recipe_lab.rsi.meta.policy import BOUNDS, ImproverPolicy, _INTS

Trial = Callable[[ImproverPolicy, int], float]
Batch = Callable[[ImproverPolicy, list[int]], list[float]]


@dataclass
class MetaResult:
    policy: ImproverPolicy
    adopted: bool
    tried: int = 0
    log: list[dict] = field(default_factory=list)


class MetaTuner:
    def __init__(
        self,
        trial: Trial | None = None,
        *,
        batch: Batch | None = None,
        seeds: int = 6,
        proposals: int = 6,
        alpha: float = 0.1,
        step: float = 0.25,
        rng: random.Random | None = None,
    ) -> None:
        self.batch = batch or (lambda pol, ss: [trial(pol, s) for s in ss])  # type: ignore[misc]
        self.seeds, self.proposals = seeds, proposals
        self.alpha, self.step = alpha, step
        self.rng = rng or random.Random(0)

    def _neighbor(self, p: ImproverPolicy) -> ImproverPolicy:
        """Move two or three knobs by a fraction of their range."""
        keys = self.rng.sample(list(BOUNDS), k=self.rng.choice((1, 2, 3)))
        vals = p.to_dict()
        for k in keys:
            lo, hi = BOUNDS[k]
            v = float(vals[k]) + self.rng.uniform(-self.step, self.step) * (hi - lo)
            vals[k] = int(round(v)) if k in _INTS else v
        return ImproverPolicy.from_dict(vals)

    def tune(self, current: ImproverPolicy, *, round_id: int = 0) -> MetaResult:
        seeds = [round_id * 1000 + i for i in range(self.seeds)]
        base = self.batch(current, seeds)
        best, best_scores = current, base
        out = MetaResult(policy=current, adopted=False)
        for _ in range(self.proposals):
            cand = self._neighbor(best)
            if cand == best:
                continue
            scores = self.batch(cand, seeds)
            ci = paired_diff_ci(
                [a - b for a, b in zip(scores, best_scores)], alpha=self.alpha
            )
            win = ci.lo > 0
            out.tried += 1
            out.log.append(
                {"policy": cand.to_dict(), "gain": ci.mean, "lo": ci.lo, "adopted": win}
            )
            if win:
                best, best_scores = cand, scores
        out.policy = best
        out.adopted = best != current
        return out
