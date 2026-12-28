"""Ordered scales read through the 255-code readout: box edges (128 position bins, ``d4.boxes``) and counts (0 .. N
with an "N or more" level, ``d4.counts``) and Score (2-10 ordered levels, ``d4.answers``): one implementation.

A scale of K levels reads the first K codes of one readout: level k is code k. Positions are in level units, 0 .. K-1
(a box edge at fraction e of the image sits at e x K - 0.5, the centre of bin k being (k + 0.5) / K)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def clamp(x: float, levels: int) -> float:
    if levels < 1:
        raise ValueError("a scale needs at least one level")
    if not math.isfinite(x):
        raise ValueError(f"position {x!r} is not finite")
    return min(levels - 1.0, max(0.0, float(x)))


def two_hot(x: float, levels: int) -> list[float]:
    x = clamp(x, levels)
    lo = int(math.floor(x))
    hi = min(lo + 1, levels - 1)
    w = x - lo
    out = [0.0] * levels
    out[lo] += 1.0 - w
    out[hi] += w
    return out


def gaussian(x: float, levels: int, sigma: float) -> list[float]:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x = clamp(x, levels)
    kernel = [math.exp(-0.5 * ((k - x) / sigma) ** 2) for k in range(levels)]
    total = sum(kernel)
    return [g / total for g in kernel]


def adjacent(x: float, levels: int) -> list[float] | None:
    """Mass split equally over the levels just outside the two-hot support of ``x`` (None when the support covers
    every level)."""
    support = [k for k, t in enumerate(two_hot(x, levels)) if t > 0]
    outside = [k for k in (support[0] - 1, support[-1] + 1) if 0 <= k < levels]
    if not outside:
        return None
    return [1.0 / len(outside) if k in outside else 0.0 for k in range(levels)]


KERNELS = ("gaussian", "adjacent")


def target(x: float, levels: int, smoothing: float, sigma: float | None = None,
           kernel: str = "gaussian") -> list[float]:
    """The soft target of position ``x`` on a scale of ``levels`` levels (sums to 1): (1 - smoothing) x two-hot +
    smoothing x the kernel: ``gaussian`` (``sigma`` levels; box edges and counts) or ``adjacent`` (the levels next to
    the two-hot support; Score)."""
    if not 0.0 <= smoothing <= 1.0:
        raise ValueError("smoothing must be in [0, 1]")
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    hot = two_hot(x, levels)
    if smoothing == 0:
        return hot
    spread = gaussian(x, levels, sigma) if kernel == "gaussian" else adjacent(x, levels)
    if spread is None:
        return hot
    return [(1 - smoothing) * t + smoothing * g for t, g in zip(hot, spread)]


def normalised(probs: Sequence[float]) -> list[float]:
    total = float(sum(probs))
    if not probs or not total > 0:
        raise ValueError("a distribution needs positive mass")
    return [float(p) / total for p in probs]


def expected(probs: Sequence[float]) -> float:
    """The mean level (0 .. K-1)."""
    return sum(k * p for k, p in enumerate(normalised(probs)))


def quantile(probs: Sequence[float], q: float) -> int:
    """The first level whose cumulative mass reaches ``q`` (0 < q <= 1)."""
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    acc = 0.0
    p = normalised(probs)
    for k, mass in enumerate(p):
        acc += mass
        if acc >= q - 1e-12:
            return k
    return len(p) - 1


def median(probs: Sequence[float]) -> int:
    return quantile(probs, 0.5)
