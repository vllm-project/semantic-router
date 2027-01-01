"""Anytime-valid tests by betting (e-processes).

To show that dropping a component is harmless we test ``H0: mean(d) <= -delta``
for bounded paired differences ``d = (without) - (with)`` in [-1, 1]. A
mixture-of-bets capital process is a nonnegative supermartingale under H0, so
``E_t >= 1/alpha`` is a valid rejection at *any* stopping time: we can look
after every batch and stop as soon as the evidence is in, with no fixed sample
size and no peeking penalty. Several components are handled with a union bound
on the level (e-Bonferroni), or with e-BH when a false discovery rate is enough.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


class BettingTest:
    """Evidence that ``mean(d) > -tol`` for ``d`` in [-1, 1]."""

    def __init__(self, tol: float, *, grid: int = 8) -> None:
        self.tol = max(0.0, float(tol))
        cap = 0.9 / (1.0 - self.tol) if self.tol < 1 else 0.9
        self.lams = [cap * (0.5**k) for k in range(grid)]
        self.logs = [0.0] * grid
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0

    def update(self, ds: Iterable[float]) -> None:
        for d in ds:
            d = max(-1.0, min(1.0, float(d)))
            x = d + self.tol
            for i, lam in enumerate(self.lams):
                self.logs[i] += math.log1p(lam * x)
            self.n += 1
            self.sum += d
            self.sumsq += d * d

    @property
    def log_e(self) -> float:
        m = max(self.logs)
        return m + math.log(sum(math.exp(v - m) for v in self.logs) / len(self.logs))

    @property
    def mean(self) -> float:
        return self.sum / self.n if self.n else 0.0

    def se(self) -> float:
        if self.n < 2:
            return math.inf
        var = max(self.sumsq / self.n - self.mean**2, 0.0) * self.n / (self.n - 1)
        return math.sqrt(var / self.n)

    def rejects(self, alpha: float) -> bool:
        return self.log_e >= math.log(1.0 / alpha)

    def clearly_harmful(self, z: float = 2.5, min_n: int = 60) -> bool:
        """Stop-early rule only (safe: keeping a component is always the default)."""
        return self.n >= min_n and self.mean + z * self.se() < -self.tol


def e_bh(log_es: Sequence[float], alpha: float) -> list[int]:
    """Indices rejected by e-BH at FDR level ``alpha`` (valid under any dependence)."""
    m = len(log_es)
    order = sorted(range(m), key=lambda i: -log_es[i])
    k = 0
    for rank, i in enumerate(order, start=1):
        if log_es[i] >= math.log(m / (alpha * rank)):
            k = rank
    return order[:k]
