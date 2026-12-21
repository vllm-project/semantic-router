"""Small statistics toolkit (stdlib only) for acceptance gates and posteriors."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

_Z = {0.10: 1.2816, 0.05: 1.6449, 0.025: 1.9600, 0.01: 2.3263}


def z_one_sided(alpha: float) -> float:
    """Normal quantile for a one-sided level (table lookup, bisection fallback)."""
    if alpha in _Z:
        return _Z[alpha]
    lo, hi = 0.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        tail = 0.5 * math.erfc(mid / math.sqrt(2))
        if tail > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass(frozen=True)
class DiffCI:
    mean: float
    lo: float
    hi: float
    n: int


def paired_diff_ci(
    diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    method: str = "auto",
    n_boot: int = 800,
    rng: random.Random | None = None,
) -> DiffCI:
    """One-sided (1-alpha) bounds on the mean of paired differences.

    ``lo`` is the lower confidence bound and ``hi`` the upper confidence bound,
    each at one-sided level ``alpha``.
    """
    n = len(diffs)
    if n == 0:
        return DiffCI(0.0, -math.inf, math.inf, 0)
    mean = sum(diffs) / n
    if n < 2:
        return DiffCI(mean, -math.inf, math.inf, n)
    use_boot = method == "bootstrap" or (method == "auto" and n < 60)
    if use_boot:
        rng = rng or random.Random(0)
        means = []
        for _ in range(n_boot):
            s = 0.0
            for _ in range(n):
                s += diffs[rng.randrange(n)]
            means.append(s / n)
        means.sort()
        lo = means[int(alpha * n_boot)]
        hi = means[min(n_boot - 1, int((1 - alpha) * n_boot))]
        return DiffCI(mean, lo, hi, n)
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var / n)
    z = z_one_sided(alpha)
    return DiffCI(mean, mean - z * se, mean + z * se, n)


def non_inferiority(
    diffs: Sequence[float],
    delta: float,
    *,
    alpha: float = 0.05,
    min_n: int = 30,
    method: str = "auto",
    rng: random.Random | None = None,
) -> tuple[str, DiffCI]:
    """Test H0: mean(diff) <= -delta, where diff = candidate - baseline (higher better).

    PASS: lower bound > -delta (candidate is non-inferior).
    FAIL: upper bound < -delta (candidate is demonstrably worse by more than delta).
    INCONCLUSIVE: otherwise, or too few samples.
    """
    ci = paired_diff_ci(diffs, alpha=alpha, method=method, rng=rng)
    if ci.n < min_n:
        return "INCONCLUSIVE", ci
    if ci.lo > -delta:
        return "PASS", ci
    if ci.hi < -delta:
        return "FAIL", ci
    return "INCONCLUSIVE", ci
