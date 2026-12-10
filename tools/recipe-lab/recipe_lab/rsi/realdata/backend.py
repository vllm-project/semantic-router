"""ReplayBackendPort / EvidencePort / InventoryPort over a RouterBench Universe.

World knobs (``set_world``) model real operational drift on top of real
outcomes: traffic mix, provider price changes, model availability, and
provider degradation. The frozen test fold is for the harness only.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any, Iterable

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
    ) -> None:
        # visibility "full": evidence holds every model's result for each case
        # (matrix replay). "served": like production, only the answering model
        # is observed, plus an ``explore`` share of cases where one other model
        # was also run (shadow dispatch), over the last ``history`` windows.
        self.visibility, self.explore, self.history = visibility, explore, history
        self.cache_size = cache_size
        self.uni, self.seed = uni, seed
        self.n = {"calib": n_calib, "dev": n_dev, "live": n_live}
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

    # ---- sampling -----------------------------------------------------
    def _sample(self, split: str, tag: int) -> np.ndarray:
        k = (split, tag)
        if k not in self._rows:
            pool = self.uni.rows(_POOL[split])
            w = self.mix[self.uni.domain[pool]]
            rng = np.random.default_rng([self.seed, _POOL[split], tag])
            self._rows[k] = rng.choice(pool, size=self.n[split], p=w / w.sum())
        return self._rows[k]

    def _router(self, doc: dict[str, Any]) -> Router:
        return Router(
            doc,
            self.uni,
            available=self.available,
            price_mult=self.price,
            priors=self.priors,
        )

    def _eval_rows(self, doc: dict[str, Any], rows: np.ndarray):
        router = self._router(doc)
        served, spend, dec = router.route(rows, self.cost_mat)
        self._last_names = [d.get("name", "?") for d in router.decisions]
        self._last_dec = dec
        return served, spend, self.eff[rows, served]

    # ---- ReplayBackendPort -------------------------------------------
    def run(
        self, document: dict[str, Any], split: str, *, epoch: int = 0
    ) -> list[CaseResult]:
        tag = epoch if split == "live" else self.window
        ck = (self._version, split, tag, _doc_key(document))
        if ck in self._cache:
            self._cache.move_to_end(ck)
        else:
            rows = self._sample(split, tag)
            served, spend, corr = self._eval_rows(document, rows)
            dom = self.uni.domain[rows]
            names = self.uni.models
            doms = self.uni.domains
            self._cache[ck] = [
                CaseResult(
                    f"{split}{tag}-{k}-{int(r)}",
                    float(c),
                    float(s),
                    0.0,
                    names[int(j)],
                    doms[int(d)],
                )
                for k, (r, j, s, c, d) in enumerate(zip(rows, served, spend, corr, dom))
            ]
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return self._cache[ck]

    # ---- harness only -------------------------------------------------
    def truth(self, document: dict[str, Any]) -> dict[str, float]:
        rows = self.uni.rows(4)
        w = self.mix[self.uni.domain[rows]]
        served, spend, corr = self._eval_rows(document, rows)
        w = w / w.sum()
        return {
            "quality": float((w * corr).sum()),
            "cost": float((w * spend).sum()),
            "p95_ms": 0.0,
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
                    {"correct": bool(self.eff[r, j] >= 0.5), "cost": float(self.cost_mat[r, j])}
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
