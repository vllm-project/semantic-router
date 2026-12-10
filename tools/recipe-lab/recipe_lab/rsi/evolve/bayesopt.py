"""One-dimensional Bayesian optimization (GP + expected improvement), stdlib only.

Used to tune a single bounded scalar of a recipe (a gate or margin) against an
expensive, noisy replay objective. Higher objective is better.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence


def _cholesky(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                low[i][j] = math.sqrt(max(s, 1e-12))
            else:
                low[i][j] = s / low[j][j]
    return low


def _solve_lower(low: list[list[float]], b: Sequence[float]) -> list[float]:
    n = len(b)
    out = [0.0] * n
    for i in range(n):
        out[i] = (b[i] - sum(low[i][k] * out[k] for k in range(i))) / low[i][i]
    return out


def _solve_upper_t(low: list[list[float]], b: Sequence[float]) -> list[float]:
    n = len(b)
    out = [0.0] * n
    for i in reversed(range(n)):
        out[i] = (b[i] - sum(low[k][i] * out[k] for k in range(i + 1, n))) / low[i][i]
    return out


def _rbf(a: float, b: float, length: float) -> float:
    d = (a - b) / length
    return math.exp(-0.5 * d * d)


@dataclass
class GP1D:
    length: float = 0.2
    noise: float = 0.05
    xs: list[float] = field(default_factory=list)
    _low: list[list[float]] = field(default_factory=list)
    _alpha: list[float] = field(default_factory=list)
    _loglik: float = 0.0

    def fit(self, xs: Sequence[float], ys: Sequence[float]) -> "GP1D":
        self.xs = list(xs)
        n = len(xs)
        k = [
            [
                _rbf(xs[i], xs[j], self.length) + (self.noise if i == j else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        self._low = _cholesky(k)
        z = _solve_lower(self._low, ys)
        self._alpha = _solve_upper_t(self._low, z)
        self._loglik = -0.5 * sum(y * a for y, a in zip(ys, self._alpha)) - sum(
            math.log(self._low[i][i]) for i in range(n)
        )
        return self

    @property
    def loglik(self) -> float:
        return self._loglik

    def predict(self, x: float) -> tuple[float, float]:
        ks = [_rbf(x, xi, self.length) for xi in self.xs]
        mu = sum(k * a for k, a in zip(ks, self._alpha))
        v = _solve_lower(self._low, ks)
        var = max(1.0 - sum(t * t for t in v), 1e-12)
        return mu, math.sqrt(var)


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def expected_improvement(
    mu: float, sigma: float, best: float, xi: float = 0.01
) -> float:
    if sigma <= 0:
        return 0.0
    z = (mu - best - xi) / sigma
    return (mu - best - xi) * _norm_cdf(z) + sigma * _norm_pdf(z)


@dataclass
class BOResult:
    best_x: float
    best_y: float
    history: list[tuple[float, float]]


class BayesOpt1D:
    def __init__(
        self,
        lo: float,
        hi: float,
        *,
        rng: random.Random,
        n_init: int = 4,
        n_iter: int = 8,
        grid: int = 81,
    ) -> None:
        if hi <= lo:
            raise ValueError("hi must exceed lo")
        self.lo, self.hi = lo, hi
        self.rng = rng
        self.n_init, self.n_iter, self.grid = n_init, n_iter, grid

    def _unit(self, x: float) -> float:
        return (x - self.lo) / (self.hi - self.lo)

    def _real(self, u: float) -> float:
        return self.lo + u * (self.hi - self.lo)

    def optimize(
        self,
        objective: Callable[[float], float],
        *,
        seeds: Sequence[float] = (),
    ) -> BOResult:
        xs: list[float] = [self._unit(min(max(s, self.lo), self.hi)) for s in seeds]
        # Stratified init so early GP fits cover the range.
        remaining = max(self.n_init - len(xs), 0)
        for i in range(remaining):
            xs.append((i + self.rng.random()) / remaining)
        ys = [objective(self._real(u)) for u in xs]

        for _ in range(self.n_iter):
            mean = sum(ys) / len(ys)
            sd = (
                math.sqrt(sum((y - mean) ** 2 for y in ys) / max(len(ys) - 1, 1)) or 1.0
            )
            zs = [(y - mean) / sd for y in ys]
            gp = max(
                (GP1D(length=ls).fit(xs, zs) for ls in (0.1, 0.2, 0.4)),
                key=lambda g: g.loglik,
            )
            best = max(zs)
            cand = [i / (self.grid - 1) for i in range(self.grid)]
            scored = [
                (expected_improvement(*gp.predict(u), best), u)
                for u in cand
                if all(abs(u - x) > 1e-3 for x in xs)
            ]
            if not scored:
                break
            _, u_next = max(scored)
            xs.append(u_next)
            ys.append(objective(self._real(u_next)))

        i_best = max(range(len(ys)), key=lambda i: ys[i])
        return BOResult(
            best_x=self._real(xs[i_best]),
            best_y=ys[i_best],
            history=[(self._real(u), y) for u, y in zip(xs, ys)],
        )
