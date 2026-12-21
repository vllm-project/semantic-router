"""ReplayBackendPort / EvidencePort / InventoryPort over a RouterBench Universe.

World knobs (``set_world``) model real operational drift on top of real
outcomes: traffic mix, provider price changes, model availability, and
provider degradation. The frozen test fold is for the harness only.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

import numpy as np

from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.models import (
    CaseResult,
    EvidenceBundle,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
)
from recipe_lab.rsi.realdata.interp import Router
from recipe_lab.rsi.realdata.universe import Universe

_POOL = {"calib": 1, "dev": 2, "live": 3}


def _doc_key(doc: dict[str, Any]) -> str:
    rec = (doc.get("recipes") or [{}])[0]
    return hashlib.md5(
        json.dumps(rec, sort_keys=True, default=str).encode()
    ).hexdigest()


class RouterBenchBackend:
    capabilities = frozenset({"single_turn"})

    def __init__(
        self,
        uni: Universe,
        *,
        seed: int = 0,
        n_calib: int = 1500,
        n_dev: int = 3000,
        n_live: int = 2000,
        cache_size: int = 96,
        visibility: str = "full",
        explore: float = 0.1,
        history: int = 3,
        ops_folds: Iterable[int] | None = None,
        ops_split: tuple[float, float, float] | None = None,
        bank_cap: int = 12000,
        bank_absorb: tuple[str, ...] = ("calib", "dev"),
        stream: bool = False,
    ) -> None:
        # visibility "full": evidence holds every model's result for each case
        # (matrix replay). "served": like production, only the answering model
        # is observed, plus an ``explore`` share of cases where one other model
        # was also run (shadow dispatch), over the last ``history`` windows.
        self.visibility, self.explore, self.history = visibility, explore, history
        self.cache_size = cache_size
        self.uni, self.seed = uni, seed
        self.n = {"calib": int(n_calib), "dev": int(n_dev), "live": int(n_live)}
        # Merge train/calib/dev/live folds into one ops pool (frozen fold 4 stays
        # out). Split once into non-overlapping calib/dev/live streams.
        self.ops_folds = (
            tuple(int(x) for x in ops_folds) if ops_folds is not None else None
        )
        self.ops_split = ops_split  # (calib, dev, live) fractions; None => legacy
        self.priors = uni.priors()
        self.window = 0
        self.mix = np.ones(len(uni.domains))
        self.price = np.ones(len(uni.models))
        self.available: set[str] = set(uni.models)
        self.degraded: dict[str, float] = {}
        self._version = 0
        self._u = np.random.default_rng(seed + 12345).random(uni.correct.shape)
        self._rows: dict[tuple, np.ndarray] = {}
        self._cache: OrderedDict[tuple, list[CaseResult]] = OrderedDict()
        # Without-replacement streams (enabled when ops_folds or stream=True).
        self.stream = bool(stream or self.ops_folds is not None)
        self._cursor = {"calib": 0, "dev": 0, "live": 0}
        self._order: dict[str, np.ndarray] = {}
        # Growing evidence bank: past stream rows stay available for re-eval.
        self.bank_cap = int(max(0, bank_cap))
        self.bank_absorb = tuple(bank_absorb)
        self._bank_chunks: list[np.ndarray] = []
        self._init_streams()
        self._rebuild()

    # ---- world --------------------------------------------------------
    def set_world(
        self,
        *,
        mix: dict[str, float] | None = None,
        price: dict[str, float] | None = None,
        available: Iterable[str] | None = None,
        degraded: dict[str, float] | None = None,
    ) -> None:
        if mix is not None:
            self.mix = np.array(
                [mix.get(d, 1.0) for d in self.uni.domains], dtype=float
            )
        if price is not None:
            self.price = np.array(
                [price.get(m, 1.0) for m in self.uni.models], dtype=float
            )
        if available is not None:
            self.available = set(available)
        if degraded is not None:
            self.degraded = dict(degraded)
        self._version += 1
        self._cache.clear()
        self._rows.clear()
        self._rebuild()

    def _rebuild(self) -> None:
        u = self.uni
        eff = u.correct.copy()
        for m, rate in self.degraded.items():
            j = u.models.index(m)
            eff[:, j] = eff[:, j] * (self._u[:, j] >= rate)
        self.eff = eff
        self.cost_mat = u.cost * self.price[None, :]

    def advance_window(self) -> None:
        self.window += 1

    def _shuffle_pool(self, pool: np.ndarray, *, salt: int) -> np.ndarray:
        """Domain-weighted permutation via exponential-clocks (Efraimidis)."""
        if len(pool) == 0:
            return np.asarray([], dtype=int)
        rng = np.random.default_rng([self.seed, int(salt), 17])
        w = self.mix[self.uni.domain[pool]]
        w = np.maximum(w, 1e-12)
        keys = rng.random(len(pool)) ** (1.0 / w)
        return pool[np.argsort(-keys)]

    def _init_streams(self) -> None:
        """Shuffle each split pool once; later windows consume without replacement."""
        self._order = {}
        self._cursor = {"calib": 0, "dev": 0, "live": 0}
        if self.ops_folds is not None:
            parts = [self.uni.rows(f) for f in self.ops_folds]
            merged = np.concatenate(parts) if parts else np.asarray([], dtype=int)
            order = self._shuffle_pool(merged, salt=101)
            frac = self.ops_split or (0.25, 0.25, 0.50)
            c_frac, d_frac, _ = frac
            n = len(order)
            n_c = round(n * float(c_frac))
            n_d = round(n * float(d_frac))
            # Keep at least one row in live when possible.
            if n >= 3:
                n_c = min(max(1, n_c), n - 2)
                n_d = min(max(1, n_d), n - n_c - 1)
            n_l = n - n_c - n_d
            self._order["calib"] = order[:n_c]
            self._order["dev"] = order[n_c : n_c + n_d]
            self._order["live"] = order[n_c + n_d : n_c + n_d + n_l]
            self.pool_sizes = {
                "ops_total": int(n),
                "calib": int(n_c),
                "dev": int(n_d),
                "live": int(n_l),
                "holdout": len(self.uni.rows(4)),
            }
            return
        for split, fold in _POOL.items():
            self._order[split] = self._shuffle_pool(self.uni.rows(fold), salt=fold)
        self.pool_sizes = {
            "ops_total": int(sum(len(self._order[s]) for s in _POOL)),
            "calib": len(self._order["calib"]),
            "dev": len(self._order["dev"]),
            "live": len(self._order["live"]),
            "holdout": len(self.uni.rows(4)),
        }

    def remaining(self, split: str) -> int:
        order = self._order.get(split)
        if order is None:
            return 0
        return int(max(0, len(order) - self._cursor[split]))

    def set_window_sizes(
        self,
        *,
        live: int | None = None,
        calib: int | None = None,
        dev: int | None = None,
    ) -> dict[str, int]:
        """Set next-window sizes; clipped to remaining stream capacity."""
        if live is not None:
            self.n["live"] = int(max(0, min(int(live), self.remaining("live"))))
        if calib is not None:
            self.n["calib"] = int(max(0, min(int(calib), self.remaining("calib"))))
        if dev is not None:
            self.n["dev"] = int(max(0, min(int(dev), self.remaining("dev"))))
        # Invalidate cached row draws for this window sizing.
        self._rows.clear()
        return dict(self.n)

    # ---- sampling -----------------------------------------------------
    def _sample(self, split: str, tag: int) -> np.ndarray:
        """Without-replacement slice for this window tag."""
        k = (split, tag)
        if k in self._rows:
            return self._rows[k]
        if not self.stream:
            pool = self.uni.rows(_POOL[split])
            w = self.mix[self.uni.domain[pool]]
            rng = np.random.default_rng([self.seed, _POOL[split], tag])
            n = min(self.n[split], len(pool))
            self._rows[k] = rng.choice(pool, size=n, replace=False, p=w / w.sum())
            return self._rows[k]
        order = self._order[split]
        n = int(self.n[split])
        start = self._cursor[split]
        if n <= 0 or start >= len(order):
            self._rows[k] = np.asarray([], dtype=int)
            return self._rows[k]
        end = min(len(order), start + n)
        rows = order[start:end]
        self._cursor[split] = end
        self._rows[k] = rows
        if split in self.bank_absorb:
            self._absorb_rows(rows)
        return rows

    def _absorb_rows(self, rows: np.ndarray) -> None:
        """Append window rows into the reusable evidence bank (capped)."""
        if self.bank_cap <= 0 or rows is None or len(rows) == 0:
            return
        self._bank_chunks.append(np.asarray(rows, dtype=int).copy())
        total = int(sum(len(c) for c in self._bank_chunks))
        while total > self.bank_cap and len(self._bank_chunks) > 1:
            total -= len(self._bank_chunks.pop(0))

    def bank_size(self) -> int:
        return int(sum(len(c) for c in self._bank_chunks))

    def bank_rows(self) -> np.ndarray:
        if not self._bank_chunks:
            return np.asarray([], dtype=int)
        # Preserve chronological order; drop exact duplicate row ids.
        cat = np.concatenate(self._bank_chunks)
        _, idx = np.unique(cat, return_index=True)
        return cat[np.sort(idx)]

    def run_on_rows(
        self, document: dict[str, Any], rows: np.ndarray
    ) -> list[CaseResult]:
        rows = np.asarray(rows, dtype=int)
        if len(rows) == 0:
            return []
        served, spend, corr, lat = self._eval_rows_full(document, rows)
        dom = self.uni.domain[rows]
        names = self.uni.models
        doms = self.uni.domains
        return [
            CaseResult(
                f"bank-{k}-{int(r)}",
                float(c),
                float(s),
                float(lt),
                names[int(j)],
                doms[int(d)],
            )
            for k, (r, j, s, c, d, lt) in enumerate(
                zip(rows, served, spend, corr, dom, lat)
            )
        ]

    def run_bank(self, document: dict[str, Any]) -> list[CaseResult]:
        """Evaluate ``document`` on the accumulated evidence bank."""
        rows = self.bank_rows()
        if len(rows) == 0:
            return self.run(document, "calib")
        return self.run_on_rows(document, rows)

    def _router(self, doc: dict[str, Any]) -> Router:
        return Router(
            doc,
            self.uni,
            available=self.available,
            price_mult=self.price,
            priors=self.priors,
        )

    def _eval_rows_full(self, doc: dict[str, Any], rows: np.ndarray):
        router = self._router(doc)
        served, spend, dec, lat = router.route_full(
            rows, self.cost_mat, getattr(self.uni, "latency_ms", None)
        )
        self._last_names = [d.get("name", "?") for d in router.decisions]
        self._last_dec = dec
        return served, spend, self.eff[rows, served], lat

    def _eval_rows(self, doc: dict[str, Any], rows: np.ndarray):
        served, spend, corr, _ = self._eval_rows_full(doc, rows)
        return served, spend, corr

    # ---- ReplayBackendPort -------------------------------------------
    def run(
        self, document: dict[str, Any], split: str, *, epoch: int = 0
    ) -> list[CaseResult]:
        # Stream mode: one without-replacement slice per window for every split.
        # (Fresh live epochs would otherwise re-consume the stream.)
        tag = (
            self.window if self.stream else (epoch if split == "live" else self.window)
        )
        ck = (self._version, split, tag, _doc_key(document))
        if ck in self._cache:
            self._cache.move_to_end(ck)
        else:
            rows = self._sample(split, tag)
            if len(rows) == 0:
                self._cache[ck] = []
                return self._cache[ck]
            served, spend, corr, lat = self._eval_rows_full(document, rows)
            dom = self.uni.domain[rows]
            names = self.uni.models
            doms = self.uni.domains
            err_mat = getattr(self.uni, "error", None)
            err = err_mat[rows, served] if err_mat is not None else np.zeros(len(rows))
            self._cache[ck] = [
                CaseResult(
                    f"{split}{tag}-{k}-{int(r)}",
                    float(c),
                    float(s),
                    float(lt),
                    names[int(j)],
                    doms[int(d)],
                    float(e),
                )
                for k, (r, j, s, c, d, lt, e) in enumerate(
                    zip(rows, served, spend, corr, dom, lat, err)
                )
            ]
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return self._cache[ck]

    # ---- harness only -------------------------------------------------
    def truth(self, document: dict[str, Any]) -> dict[str, float]:
        # Fixed frozen holdout (fold 4): evaluation benchmark, not a resampled train stream.
        rows = self.uni.rows(4)
        w = self.mix[self.uni.domain[rows]]
        served, spend, corr, lat = self._eval_rows_full(document, rows)
        w = w / w.sum()
        p95 = float(np.percentile(lat, 95)) if len(lat) else 0.0
        return {
            "quality": float((w * corr).sum()),
            "cost": float((w * spend).sum()),
            "p95_ms": p95,
            "error_rate": 0.0,
            "n": float(len(rows)),
        }

    def truth_oracle(self) -> dict[str, float]:
        rows = self.uni.rows(4)
        w = self.mix[self.uni.domain[rows]]
        w = w / w.sum()
        idx = [self.uni.models.index(m) for m in self.available]
        ok = self.eff[np.ix_(rows, idx)] >= 0.5
        cost = np.where(ok, self.cost_mat[np.ix_(rows, idx)], np.inf)
        best = cost.argmin(axis=1)
        any_ok = ok.any(axis=1)
        pick = np.array(idx)[best]
        q = np.where(
            any_ok, self.eff[rows, pick], self.eff[np.ix_(rows, idx)].max(axis=1)
        )
        c = np.where(
            any_ok,
            self.cost_mat[rows, pick],
            self.cost_mat[np.ix_(rows, idx)].min(axis=1),
        )
        return {
            "quality": float((w * q).sum()),
            "cost": float((w * c).sum()),
            "p95_ms": 0.0,
            "error_rate": 0.0,
            "n": float(len(rows)),
        }

    def evidence_items(
        self, document: dict[str, Any], split: str = "calib"
    ) -> list[dict[str, Any]]:
        if self.visibility == "served":
            tags = range(max(1, self.window - self.history + 1), self.window + 1)
        else:
            tags = [self.window]
        items: list[dict[str, Any]] = []
        for tag in tags:
            items.extend(self._items_for(document, split, tag))
        return items

    def _items_for(
        self, document: dict[str, Any], split: str, tag: int
    ) -> list[dict[str, Any]]:
        rows = self._sample(split, tag)
        served, spend, _ = self._eval_rows(document, rows)
        items: list[dict[str, Any]] = []
        names, doms = self.uni.models, self.uni.domains
        avail = [j for j, m in enumerate(names) if m in self.available]
        rng = np.random.default_rng([self.seed, 777, tag])
        for k, r in enumerate(rows):
            d = doms[int(self.uni.domain[r])]
            cid = f"{split}{tag}-{k}-{int(r)}"
            di = int(self._last_dec[k])
            dname = self._last_names[di] if di >= 0 else "fallback"
            seen = avail
            if self.visibility == "served":
                seen = [int(served[k])]
                if rng.random() < self.explore and len(avail) > 1:
                    seen.append(int(rng.choice([j for j in avail if j != seen[0]])))
            rec = []
            for j in seen:
                rec.append(
                    {
                        "case_id": cid,
                        "decision": dname,
                        "domain": d,
                        "model": names[j],
                        "correct": bool(self.eff[r, j] >= 0.5),
                        "cost": float(self.cost_mat[r, j]),
                        "served": j == int(served[k]),
                    }
                )
            sv = next((x for x in rec if x["served"]), None)
            if sv is not None:
                full = [
                    {
                        "correct": bool(self.eff[r, j] >= 0.5),
                        "cost": float(self.cost_mat[r, j]),
                    }
                    for j in avail
                    if j != int(served[k])
                ]
                cheaper_ok = any(x["correct"] and x["cost"] < sv["cost"] for x in full)
                any_ok = any(x["correct"] for x in full)
                sv["outcome"] = (
                    ("overprovisioned" if cheaper_ok else "good_fit")
                    if sv["correct"]
                    else ("underpowered" if any_ok else "unwinnable")
                )
            items.extend(rec)
        return items


class RouterBenchEvidence:
    def __init__(self, backend: RouterBenchBackend, active_doc) -> None:
        self.backend, self.active_doc = backend, active_doc

    def query(self, window: str, goal: ResolvedGoal) -> EvidenceBundle:
        doc = self.active_doc()
        return EvidenceBundle(
            window=window,
            items=self.backend.evidence_items(doc, "calib") if doc else [],
        )


class RouterBenchInventory:
    def __init__(self, backend: RouterBenchBackend) -> None:
        self.backend = backend

    def snapshot(self, intent: IntentSpec) -> InventorySnapshot:
        b = self.backend
        names = sorted(
            (m for m in b.uni.models if m in b.available),
            key=lambda m: b.priors["*"][m][1] * b.price[b.uni.models.index(m)],
        )
        return InventorySnapshot(models=names, cost_order=names)


def v0_document(backend: RouterBenchBackend) -> dict[str, Any]:
    """Bootstrap recipe: one flat multi_factor decision over the current inventory."""
    names = RouterBenchInventory(backend).snapshot(None).models  # type: ignore[arg-type]
    return {
        "recipes": [
            {
                "name": "rsi_bootstrap",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": m} for m in names],
                        "algorithm": {
                            "type": "multi_factor",
                            "multi_factor": {"weights": {"quality": 0.5, "cost": 0.5}},
                        },
                    }
                ],
            }
        ]
    }


def static_document(model: str) -> dict[str, Any]:
    return {
        "recipes": [
            {
                "name": "static",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": model}],
                        "algorithm": {"type": "static"},
                    }
                ],
            }
        ]
    }


__all__ = [
    "RouterBenchBackend",
    "RouterBenchEvidence",
    "RouterBenchInventory",
    "static_document",
    "summarize",
    "v0_document",
]
