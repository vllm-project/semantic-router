"""Bayesian-bootstrap utilities for paired replay comparisons.

The old ``BayesianLadderProposer`` search entry was replaced by ``d3_stage_bo``
(model-set neighbourhood is now a mutate operator). This module keeps the
posterior helper used by tests and diagnostics.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from recipe_lab.rsi.models import CaseResult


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
