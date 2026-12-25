"""RouterBench loader, domain/complexity signal models, fixed fold split.

``Universe`` is the immutable real-data substrate: per-prompt correctness and
cost for every model, plus *learned* signal outputs (domain probabilities,
complexity probabilities, per-model success probabilities) produced by models
fit on the TRAIN fold only. Streams and the frozen test come from other folds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recipe_lab.rsi.realdata.labels import DOMAINS, domain_of

COMPLEXITY = ("easy", "medium", "hard")


@dataclass
class Universe:
    models: list[str]
    correct: np.ndarray  # [N, M] 0/1
    cost: np.ndarray  # [N, M] dollars
    domain: np.ndarray  # [N] index into DOMAINS
    p_domain: np.ndarray  # [N, D]
    p_complexity: np.ndarray  # [N, 3]
    p_success: np.ndarray  # [N, M] answer-check proxy
    fold: np.ndarray  # [N] 0 train, 1 calib pool, 2 dev pool, 3 live pool, 4 frozen
    domains: tuple[str, ...] = DOMAINS
    latency_ms: np.ndarray | None = None  # optional [N, M] latency in ms
    error: np.ndarray | None = None  # optional [N, M] chance the request fails

    @property
    def n(self) -> int:
        return len(self.fold)

    def rows(self, fold: int) -> np.ndarray:
        return np.flatnonzero(self.fold == fold)

    def priors(self) -> dict[str, dict[str, tuple[float, float]]]:
        """Per-domain (quality, price) priors per model from the train fold."""
        tr = self.rows(0)
        out: dict[str, dict[str, tuple[float, float]]] = {"*": {}}
        for j, m in enumerate(self.models):
            out["*"][m] = (
                float(self.correct[tr, j].mean()),
                float(self.cost[tr, j].mean()),
            )
        for di, d in enumerate(self.domains):
            sel = tr[self.domain[tr] == di]
            if len(sel) == 0:
                out[d] = dict(out["*"])
                continue
            out[d] = {
                m: (float(self.correct[sel, j].mean()), float(self.cost[sel, j].mean()))
                for j, m in enumerate(self.models)
            }
        return out


def _folds(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    # train 35%, calib 15%, dev 20%, live 15%, frozen 15%
    edges = np.cumsum([0.35, 0.15, 0.20, 0.15, 0.15])
    return np.searchsorted(edges, u, side="right").clip(0, 4)


def load_routerbench(
    path: str | Path, *, seed: int = 0, cache_dir: str | Path | None = None
) -> Universe:
    import pandas as pd

    path = Path(path)
    cache = Path(cache_dir or path.parent) / f"universe_seed{seed}.npz"
    z = None
    if cache.exists():
        try:
            z = np.load(cache, allow_pickle=True)
        except Exception:  # a partial file from an interrupted writer: rebuild
            z = None
    if z is not None and "cost" in z.files:
        return Universe(
            [str(m) for m in z["models"]],
            z["correct"],
            z["cost"],
            z["domain"],
            z["p_domain"],
            z["p_complexity"],
            z["p_success"],
            z["fold"],
        )
    df = pd.read_pickle(path)
    models = [c for c in df.columns if f"{c}|total_cost" in df.columns]
    correct = df[models].to_numpy(dtype=np.float32)
    cost = df[[f"{m}|total_cost" for m in models]].to_numpy(dtype=np.float64)
    dom = np.array([DOMAINS.index(domain_of(e)) for e in df["eval_name"]])
    fold = _folds(len(df), seed)
    texts = [str(p) for p in df["prompt"]]
    p_dom, p_cx, p_ok = _fit_signals(texts, dom, correct, fold, seed)
    tmp = cache.with_name(
        f"{cache.stem}.{os.getpid()}.tmp.npz"
    )  # atomic: parallel workers share the cache
    np.savez_compressed(
        tmp,
        models=np.array(models),
        correct=correct,
        cost=cost,
        domain=dom,
        fold=fold,
        p_domain=p_dom,
        p_complexity=p_cx,
        p_success=p_ok,
    )
    os.replace(tmp, cache)
    return Universe(models, correct, cost, dom, p_dom, p_cx, p_ok, fold)


def build_universe(
    models: list[str],
    correct: np.ndarray,
    cost: np.ndarray,
    dom: np.ndarray,
    texts: list[str],
    *,
    seed: int = 0,
) -> Universe:
    """Assemble a Universe from a generic multi-model response matrix."""
    fold = _folds(len(texts), seed)
    p_dom, p_cx, p_ok = _fit_signals(texts, dom, correct, fold, seed)
    return Universe(models, correct, cost, dom, p_dom, p_cx, p_ok, fold)


def _fit_signals(texts, dom, correct, fold, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    tr = np.flatnonzero(fold == 0)
    vec = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=2
    )
    X = vec.fit_transform([texts[i] for i in tr])
    Xall = vec.transform(texts)

    def fit(y, classes):
        clf = LogisticRegression(C=4.0, max_iter=300, solver="lbfgs")
        clf.fit(X, y[tr])
        proba = np.zeros((Xall.shape[0], classes))
        proba[:, clf.classes_] = clf.predict_proba(Xall)
        return proba

    p_dom = fit(dom, len(DOMAINS))
    solved = correct.mean(axis=1)
    q = np.quantile(solved[tr], [1 / 3, 2 / 3])
    cx = np.digitize(solved, q, right=False)  # 0 hardest.. 2 easiest
    cx = 2 - cx  # 0 easy, 1 medium, 2 hard
    p_cx = fit(cx, 3)
    p_ok = np.zeros(correct.shape, dtype=np.float32)
    for j in range(correct.shape[1]):
        y = (correct[:, j] >= 0.5).astype(int)
        if len(set(y[tr])) < 2:
            p_ok[:, j] = float(y[tr].mean())
            continue
        clf = LogisticRegression(C=2.0, max_iter=300, solver="lbfgs").fit(X, y[tr])
        p_ok[:, j] = clf.predict_proba(Xall)[:, 1]
    return p_dom, p_cx, p_ok
