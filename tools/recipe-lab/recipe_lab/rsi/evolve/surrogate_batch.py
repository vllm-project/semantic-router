"""Surrogate-assisted batch search with multi-acquisition evolutionary selection.

Loop: fit surrogate on observed knob vectors → evolve a population under several
acquisition scores (NSGA-II) → pick a diverse batch → true evaluate → observe.

Structural edits (model sets / rules / prune) stay outside the knob vector and
are mixed into the same batch as occasional neighbours.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from recipe_lab.rsi.configspace.params import Param
from recipe_lab.rsi.docpath import set_path

try:
    from sklearn.ensemble import ExtraTreesRegressor
except ImportError:  # pragma: no cover
    ExtraTreesRegressor = None  # type: ignore[misc, assignment]

try:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize as pymoo_minimize
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
except ImportError:  # pragma: no cover
    NSGA2 = None  # type: ignore[misc, assignment]


@dataclass
class EncodedSpace:
    params: list[Param]
    kinds: list[str]
    lo: np.ndarray
    hi: np.ndarray
    choices: list[tuple[Any, ...]]

    @property
    def dim(self) -> int:
        return len(self.params)


def select_params(params: Sequence[Param], *, max_dims: int = 48) -> list[Param]:
    """Prefer high-impact domains; cap dimensionality for sample efficiency."""
    prefer = (
        "model_scores",
        "signal_thresholds",
        "algorithm",
        "generic_knobs",
        "plugins",
    )
    ranked = sorted(
        params,
        key=lambda p: (
            0 if p.domain in prefer else 1,
            0 if p.risk == "high" else 1 if p.risk == "medium" else 2,
            p.path,
        ),
    )
    # Keep unique paths.
    out: list[Param] = []
    seen: set[str] = set()
    for p in ranked:
        if p.path in seen:
            continue
        if p.kind in ("float", "int") and (p.lo is None or p.hi is None):
            continue
        if p.kind in ("enum", "bool") and not p.choices and p.kind == "enum":
            continue
        seen.add(p.path)
        out.append(p)
        if len(out) >= max_dims:
            break
    return out


def build_encoded_space(params: Sequence[Param], max_dims: int = 48) -> EncodedSpace | None:
    chosen = select_params(params, max_dims=max_dims)
    if not chosen:
        return None
    kinds: list[str] = []
    lo: list[float] = []
    hi: list[float] = []
    choices: list[tuple[Any, ...]] = []
    for p in chosen:
        if p.kind in ("float", "int"):
            kinds.append(p.kind)
            lo.append(float(p.lo))  # type: ignore[arg-type]
            hi.append(float(p.hi))  # type: ignore[arg-type]
            choices.append(())
        elif p.kind == "bool":
            kinds.append("cat")
            lo.append(0.0)
            hi.append(1.0)
            choices.append((False, True))
        else:
            ch = tuple(p.choices) if p.choices else (p.default,)
            kinds.append("cat")
            lo.append(0.0)
            hi.append(float(max(len(ch) - 1, 0)))
            choices.append(ch)
    return EncodedSpace(
        params=chosen,
        kinds=kinds,
        lo=np.asarray(lo, dtype=float),
        hi=np.asarray(hi, dtype=float),
        choices=choices,
    )


def encode_doc(doc: dict[str, Any], space: EncodedSpace) -> np.ndarray:
    x = np.zeros(space.dim, dtype=float)
    for i, p in enumerate(space.params):
        v = p.read(doc)
        if space.kinds[i] in ("float", "int"):
            try:
                x[i] = float(v)
            except Exception:
                x[i] = float(space.lo[i])
        else:
            ch = space.choices[i]
            try:
                x[i] = float(ch.index(v)) if v in ch else 0.0
            except Exception:
                x[i] = 0.0
        x[i] = float(np.clip(x[i], space.lo[i], space.hi[i]))
    return x


def decode_to_doc(base: dict[str, Any], space: EncodedSpace, x: np.ndarray) -> dict[str, Any]:
    import copy

    out = copy.deepcopy(base)
    for i, p in enumerate(space.params):
        xi = float(np.clip(x[i], space.lo[i], space.hi[i]))
        if space.kinds[i] == "float":
            val: Any = round(xi, 6)
        elif space.kinds[i] == "int":
            val = int(round(xi))
        else:
            ch = space.choices[i]
            idx = int(round(xi))
            idx = max(0, min(len(ch) - 1, idx))
            val = ch[idx]
        set_path(out, p.path, val)
    return out


class ForestSurrogate:
    """Probabilistic forest surrogate (μ, σ) over unit-scaled inputs."""

    def __init__(self, rng: random.Random, n_estimators: int = 64) -> None:
        self.rng = rng
        self.n_estimators = n_estimators
        self._model: Any = None
        self._xs: list[np.ndarray] = []
        self._ys: list[float] = []

    @property
    def ready(self) -> bool:
        return self._model is not None and len(self._ys) >= 8

    def fit(self, xs: Sequence[np.ndarray], ys: Sequence[float]) -> None:
        self._xs = [np.asarray(x, dtype=float) for x in xs]
        self._ys = [float(y) for y in ys]
        if ExtraTreesRegressor is None or len(self._ys) < 8:
            self._model = None
            return
        X = np.vstack(self._xs)
        self._model = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            random_state=self.rng.randint(0, 10**9),
            min_samples_leaf=2,
            n_jobs=1,
        )
        self._model.fit(X, np.asarray(self._ys, dtype=float))

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        xv = np.asarray(x, dtype=float).reshape(1, -1)
        if self._model is None:
            if not self._ys:
                return 0.0, 1.0
            # distance-weighted fallback
            num = den = 0.0
            for sx, sy in zip(self._xs, self._ys):
                d = float(np.linalg.norm(xv.ravel() - sx) + 1e-9)
                w = 1.0 / d
                num += w * sy
                den += w
            return num / den, 1.0
        preds = np.asarray([t.predict(xv)[0] for t in self._model.estimators_], dtype=float)
        mu = float(preds.mean())
        sigma = float(preds.std(ddof=1) + 1e-6)
        return mu, sigma


def _ei(mu: float, sigma: float, best: float) -> float:
    """Expected improvement for minimization."""
    if sigma <= 1e-12:
        return float(max(0.0, best - mu))
    z = (best - mu) / sigma
    # Φ(z), φ(z) via erf
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return float((best - mu) * cdf + sigma * pdf)


def suggest_batch(
    space: EncodedSpace,
    xs: Sequence[np.ndarray],
    ys: Sequence[float],
    *,
    n_suggest: int,
    rng: random.Random,
    pop: int = 64,
    generations: int = 40,
) -> list[np.ndarray]:
    """Multi-acquisition evolutionary batch suggestion (minimization)."""
    dim = space.dim
    if dim == 0:
        return []
    n_obs = len(ys)
    # Warm-start / scarce data: quasi-random + jitter around best.
    if n_obs < max(8, dim // 2) or NSGA2 is None:
        out: list[np.ndarray] = []
        best = xs[int(np.argmin(ys))] if ys else (space.lo + space.hi) * 0.5
        for _ in range(n_suggest):
            if rng.random() < 0.5 and ys:
                noise = np.array(
                    [rng.gauss(0.0, 0.08 * (space.hi[i] - space.lo[i] + 1e-9)) for i in range(dim)]
                )
                x = np.clip(best + noise, space.lo, space.hi)
            else:
                x = np.array(
                    [rng.uniform(space.lo[i], space.hi[i]) for i in range(dim)],
                    dtype=float,
                )
            out.append(x)
        return out

    sur = ForestSurrogate(rng)
    sur.fit(xs, ys)
    best_y = float(min(ys))
    # UCB/LCB schedule grows slowly with iterations.
    kappa = math.sqrt(0.5 * 2.0 * ((2.0 + dim / 2.0) * math.log(max(n_obs, 2)) + math.log(100.0)))

    class _AcqProblem(Problem):
        def __init__(self) -> None:
            super().__init__(
                n_var=dim,
                n_obj=3,
                xl=space.lo,
                xu=space.hi,
            )

        def _evaluate(self, X, out, *args, **kwargs):  # noqa: N803
            f = np.zeros((X.shape[0], 3), dtype=float)
            for i in range(X.shape[0]):
                mu, sigma = sur.predict(X[i])
                # Minimize all three: mean, -uncertainty, LCB, via EI as third.
                f[i, 0] = mu
                f[i, 1] = -sigma
                f[i, 2] = mu - kappa * sigma  # LCB
                # Blend EI into LCB slot when useful (still minimization of -EI).
                f[i, 2] = 0.5 * f[i, 2] - 0.5 * _ei(mu, sigma, best_y)
            out["F"] = f

    algo = NSGA2(
        pop_size=max(pop, n_suggest * 8),
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )
    res = pymoo_minimize(
        _AcqProblem(),
        algo,
        ("n_gen", generations),
        seed=rng.randint(0, 10**9),
        verbose=False,
    )
    front = np.asarray(res.X, dtype=float)
    if front.ndim == 1:
        front = front.reshape(1, -1)
    if front.size == 0:
        return suggest_batch(space, xs, ys, n_suggest=n_suggest, rng=rng, pop=pop, generations=0)

    # Diversity pick: nearest to ideal on normalized F, plus high-σ and low-μ.
    F = np.asarray(res.F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    pick: list[int] = []
    mu_id = int(np.argmin(F[:, 0]))
    sig_id = int(np.argmin(F[:, 1]))  # most negative = highest σ
    pick.extend([mu_id, sig_id])
    # Fill remaining by crowding on X.
    remain = [i for i in range(front.shape[0]) if i not in pick]
    rng.shuffle(remain)
    for i in remain:
        if len(pick) >= n_suggest:
            break
        # reject near-duplicates
        if any(np.linalg.norm(front[i] - front[j]) < 1e-6 for j in pick):
            continue
        pick.append(i)
    while len(pick) < n_suggest:
        pick.append(rng.randrange(front.shape[0]))
    return [np.clip(front[i], space.lo, space.hi) for i in pick[:n_suggest]]


def pareto_front_min(points: Sequence[tuple[float, ...]]) -> list[int]:
    """Indices of non-dominated points for minimization objectives."""
    n = len(points)
    keep = [True] * n
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            pi, pj = points[i], points[j]
            if all(a <= b for a, b in zip(pj, pi)) and any(a < b for a, b in zip(pj, pi)):
                keep[i] = False
                break
    return [i for i, k in enumerate(keep) if k]


def scalar_cost_objective(
    quality: float,
    cost: float,
    *,
    q_ref: float,
    c_ref: float,
    delta: float,
    penalty: float = 60.0,
) -> float:
    """Minimization scalar used only inside the surrogate loop."""
    thr = q_ref - delta
    shortfall = max(0.0, thr - quality)
    return float(cost / max(c_ref, 1e-12) + penalty * shortfall)
