"""Vectorised interpreter of the real recipe schema over a Universe.

Supported subset (everything else is treated as non-matching / static):
  * signals.domains (labels, predicate.gte, model_scores), signals.complexity
  * decisions: priority, rules (AND/OR/NOT, nested), modelRefs
  * algorithms: static, multi_factor (quality/cost proxy from priors), escalate
    (cascade gated by a learned answer-check probability)
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from recipe_lab.rsi.realdata.universe import COMPLEXITY, Universe


class Router:
    def __init__(
        self,
        doc: dict[str, Any],
        uni: Universe,
        *,
        available: Iterable[str],
        price_mult: np.ndarray,
        priors: dict[str, dict[str, tuple[float, float]]],
    ) -> None:
        self.uni = uni
        self.idx = {m: i for i, m in enumerate(uni.models)}
        self.avail = [m for m in uni.models if m in set(available)]
        self.price = price_mult
        self.priors = priors
        recs = doc.get("recipes") or [{}]
        r = recs[0] if recs and isinstance(recs[0], dict) else {}
        sig = r.get("signals") or {}
        self.dom_sig = {s["name"]: s for s in sig.get("domains") or [] if s.get("name")}
        decs = [d for d in r.get("decisions") or [] if isinstance(d, dict)]
        order = sorted(
            range(len(decs)), key=lambda i: (-int(decs[i].get("priority", 0)), i)
        )
        self.decisions = [decs[i] for i in order]

    # ---- signals ------------------------------------------------------
    def _domain_value(self, name: str, rows: np.ndarray) -> np.ndarray:
        s = self.dom_sig.get(name, {})
        labels = s.get("labels") or [name]
        cols = [self.uni.domains.index(x) for x in labels if x in self.uni.domains]
        if not cols:
            return np.zeros(len(rows))
        return self.uni.p_domain[rows][:, cols].sum(axis=1)

    def _leaf(self, c: dict[str, Any], rows: np.ndarray) -> np.ndarray:
        t = c.get("type")
        gte = (c.get("predicate") or {}).get("gte")
        if t == "domain":
            name = str(c.get("name"))
            if gte is None:
                gte = (self.dom_sig.get(name, {}).get("predicate") or {}).get(
                    "gte", 0.5
                )
            return self._domain_value(name, rows) >= float(gte)
        if t == "complexity":
            label = c.get("label")
            if label not in COMPLEXITY:
                return np.zeros(len(rows), dtype=bool)
            p = self.uni.p_complexity[rows]
            k = COMPLEXITY.index(label)
            if gte is None:
                return p.argmax(axis=1) == k
            return p[:, k] >= float(gte)
        return np.zeros(len(rows), dtype=bool)

    def _eval(self, node: dict[str, Any], rows: np.ndarray) -> np.ndarray:
        if not node:
            return np.ones(len(rows), dtype=bool)
        if "operator" not in node:
            return self._leaf(node, rows)
        conds = [c for c in node.get("conditions") or [] if isinstance(c, dict)]
        if not conds:
            return np.ones(len(rows), dtype=bool)
        parts = [self._eval(c, rows) for c in conds]
        op = str(node["operator"]).upper()
        if op == "OR":
            return np.logical_or.reduce(parts)
        if op == "NOT":
            return ~np.logical_or.reduce(parts)
        return np.logical_and.reduce(parts)

    # ---- serving ------------------------------------------------------
    def _dom_name(self, d: dict[str, Any]) -> str | None:
        def walk(n):
            if "operator" in n:
                for c in n.get("conditions") or []:
                    if isinstance(c, dict):
                        r = walk(c)
                        if r:
                            return r
            elif n.get("type") == "domain":
                return str(n.get("name"))
            return None

        return walk(d.get("rules") or {})

    def _candidates(self, d: dict[str, Any]) -> list[int]:
        out = []
        for ref in d.get("modelRefs") or []:
            m = ref.get("model") if isinstance(ref, dict) else None
            if m in self.idx and m in self.avail:
                out.append(self.idx[m])
        return out

    def _prior(self, dom: str | None, j: int) -> tuple[float, float]:
        key = dom if dom in self.priors else "*"
        q, c = self.priors[key][self.uni.models[j]]
        return q, c * float(self.price[j])

    def route(
        self, rows: np.ndarray, cost_mat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (served model, total spend, decision index) per row."""
        served, spend, dec, _ = self.route_full(rows, cost_mat, None)
        return served, spend, dec

    def route_full(
        self,
        rows: np.ndarray,
        cost_mat: np.ndarray,
        lat_mat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (served model, total spend, decision index, total latency_ms) per row."""
        n = len(rows)
        served = np.full(n, -1, dtype=int)
        dec = np.full(n, -1, dtype=int)
        spend = np.zeros(n)
        lat = np.zeros(n)
        left = np.ones(n, dtype=bool)
        fallback = min(
            (self.idx[m] for m in self.avail), key=lambda j: self._prior(None, j)[1]
        )
        for di, d in enumerate(self.decisions):
            hit = left & self._eval(d.get("rules") or {}, rows)
            if not hit.any():
                continue
            sel = np.flatnonzero(hit)
            self._serve(
                d, rows[sel], sel, served, spend, lat, cost_mat, lat_mat, fallback
            )
            left[sel] = False
            dec[sel] = di
        if left.any():
            sel = np.flatnonzero(left)
            served[sel] = fallback
            spend[sel] = cost_mat[rows[sel], fallback]
            if lat_mat is not None:
                lat[sel] = lat_mat[rows[sel], fallback]
        return served, spend, dec, lat

    def _serve(
        self, d, rows, sel, served, spend, lat, cost_mat, lat_mat, fallback
    ) -> None:
        cands = self._candidates(d) or [fallback]
        algo = d.get("algorithm") or {}
        kind = str(algo.get("type") or "static")
        dom = self._dom_name(d)
        if kind == "escalate":
            self._escalate(
                algo.get("escalate") or {},
                cands,
                dom,
                rows,
                sel,
                served,
                spend,
                lat,
                cost_mat,
                lat_mat,
            )
            return
        if kind == "multi_factor":
            w = ((algo.get("multi_factor") or {}).get("weights")) or {}
            wq, wc = float(w.get("quality", 0.5)), float(w.get("cost", 0.5))
            tot = (wq + wc) or 1.0
            pri = [self._prior(dom, j) for j in cands]
            cmax = max(c for _, c in pri) or 1.0
            sc = [(wq * q + wc * (1.0 - c / cmax)) / tot for q, c in pri]
            j = cands[int(np.argmax(sc))]
        else:
            scores = {
                e.get("model"): e.get("score", 1.0)
                for e in (self.dom_sig.get(dom or "", {}).get("model_scores")) or []
                if isinstance(e, dict)
            }
            sc = [float(scores.get(self.uni.models[j], 1.0)) for j in cands]
            j = cands[int(np.argmax(sc))]
        served[sel] = j
        spend[sel] = cost_mat[rows, j]
        if lat_mat is not None:
            lat[sel] = lat_mat[rows, j]

    def _escalate(
        self, cfg, cands, dom, rows, sel, served, spend, lat, cost_mat, lat_mat
    ) -> None:
        if str(cfg.get("order", "cost")) == "cost":
            cands = sorted(cands, key=lambda j: self._prior(dom, j)[1])
        acc = cfg.get("accept") or {}
        gte = float(
            (acc.get("systemone") or acc.get("confidence") or {}).get("gte", 0.7)
        )
        n = len(rows)
        open_ = np.ones(n, dtype=bool)
        for k, j in enumerate(cands):
            last = k == len(cands) - 1
            spend[sel[open_]] += cost_mat[rows[open_], j]
            if lat_mat is not None:
                lat[sel[open_]] += lat_mat[rows[open_], j]
            ok = self.uni.p_success[rows, j] >= gte
            done = open_ & (ok | last)
            served[sel[done]] = j
            open_ &= ~done
            if not open_.any():
                break
