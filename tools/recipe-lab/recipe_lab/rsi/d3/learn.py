"""A local judge that learns from replay: the trainable stand-in for d3.

Every question the proposer asks has structured context (``meta``). A
conditional-logit model scores each option from a few numeric features of that
context. It is trained on records whose label is the option that replay on the
dev split showed to be best (``D3ItemProposer(oracle=True)``), optionally mixed
with the hosted d3's own answer. The client speaks the same interface as d3,
so the proposer does not change.

``TeacherStudentClient`` moves the work from the hosted d3 to the local judge
only once the local judge has earned it on held-out records.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from recipe_lab.rsi.d3.client import D3Error

KINDS = ("pick", "casc", "fb", "gate")


def _lc(c: float, ref: float) -> float:
    return math.log((c + 1e-9) / (ref + 1e-9))


def option_features(meta: Mapping[str, Any]) -> tuple[list[str], np.ndarray]:
    """Option keys and a feature matrix (options x features) for one question."""
    kind = meta["kind"]
    floor, now_q, share = (
        float(meta["floor"]),
        float(meta["now_q"]),
        float(meta["share"]),
    )
    below = 1.0 if now_q < floor else 0.0
    bq, bc = float(meta["best_q"]), float(meta["best_c"])
    if kind in ("pick", "fb"):
        rows = meta["rows"]
        cmin = min(r[2] for r in rows)
        keys, feats = [], []
        for i, (m, q, c) in enumerate(rows):
            lc = _lc(c, cmin)
            f = [
                q,
                bq - q,
                q - floor,
                lc,
                _lc(c, bc),
                1.0 if m == meta["best"] else 0.0,
                1.0 if m == meta["cheapest"] else 0.0,
                1.0 if m == meta.get("cur") else 0.0,
                i / max(len(rows) - 1, 1),
                (bq - q) * below,
                lc * below,
                (bq - q) * share,
                lc * share,
                max(0.0, floor - q),
                max(0.0, q - floor) * lc,
            ]
            keys.append(str(m))
            feats.append(f)
        return keys, np.array(feats, dtype=float)
    q1, c1 = float(meta.get("q1", 0.0)), float(meta.get("c1", 0.0))
    gap, cr = bq - q1, _lc(bc, c1)
    ctx = [1.0, gap, cr, q1, q1 - floor, share, gap * below, cr * below, gap * share]
    if kind == "casc":
        return ["True", "False"], np.array([ctx, [0.0] * len(ctx)], dtype=float)
    gates = meta["gates"]
    out = []
    for i in range(len(gates)):
        row = [0.0] * (len(ctx) * len(gates))
        row[i * len(ctx) : (i + 1) * len(ctx)] = ctx
        out.append(row)
    return [str(g) for g in gates], np.array(out, dtype=float)


class LocalJudge:
    """Conditional logit over options, one weight vector per question kind."""

    def __init__(self) -> None:
        self.w: dict[str, np.ndarray] = {}
        self.mu: dict[str, np.ndarray] = {}
        self.sd: dict[str, np.ndarray] = {}
        self.n: dict[str, int] = {}

    # ---------------------------------------------------------- training
    def fit(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        l2: float = 1.0,
        teacher: float = 0.0,
    ) -> LocalJudge:
        by_kind: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in KINDS}
        for rec in rows:
            labels = rec.get("labels") or {}
            for name, meta in (rec.get("meta") or {}).items():
                lab = labels.get(name)
                if lab is None:
                    continue
                keys, X = option_features(meta)
                if lab not in keys:
                    continue
                y = np.zeros(len(keys))
                y[keys.index(lab)] = 1.0 - teacher
                reply = (rec.get("answers") or {}).get(name)
                if teacher and reply:
                    if reply.get("type") == "noul":
                        p = float(reply["noul"])
                        pr = {"True": p, "False": 1 - p}
                    else:
                        pr = {
                            str(k): float(v) for k, v in reply["probabilities"].items()
                        }
                    y += teacher * np.array([pr.get(k, 0.0) for k in keys])
                by_kind[meta["kind"]].append((X, y))
        for kind, data in by_kind.items():
            if len(data) < 5:
                continue
            allx = np.vstack([x for x, _ in data])
            mu, sd = allx.mean(0), allx.std(0) + 1e-6
            self.mu[kind], self.sd[kind], self.n[kind] = mu, sd, len(data)
            Z = [((x - mu) / sd, y) for x, y in data]

            def loss(
                w: np.ndarray, samples: list[tuple[np.ndarray, np.ndarray]] = Z
            ) -> tuple[float, np.ndarray]:
                tot, g = 0.0, np.zeros_like(w)
                for x, y in samples:
                    s = x @ w
                    s = s - s.max()
                    p = np.exp(s)
                    p /= p.sum()
                    tot -= float((y * np.log(p + 1e-12)).sum())
                    g += x.T @ (p - y)
                return tot / len(samples) + l2 * 0.5 * float(w @ w) / len(
                    samples
                ), g / len(samples) + l2 * w / len(samples)

            w0 = np.zeros(allx.shape[1])
            self.w[kind] = minimize(loss, w0, jac=True, method="L-BFGS-B").x
        return self

    # --------------------------------------------------------- inference
    def trained(self, kind: str) -> bool:
        return kind in self.w

    def proba(self, meta: Mapping[str, Any]) -> dict[str, float]:
        kind = meta["kind"]
        if kind not in self.w:
            raise D3Error(f"local judge has no model for {kind}")
        keys, X = option_features(meta)
        s = ((X - self.mu[kind]) / self.sd[kind]) @ self.w[kind]
        s = s - s.max()
        p = np.exp(s)
        p /= p.sum()
        return {k: float(v) for k, v in zip(keys, p)}

    # -------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        d = {
            k: {
                "w": self.w[k].tolist(),
                "mu": self.mu[k].tolist(),
                "sd": self.sd[k].tolist(),
                "n": self.n[k],
            }
            for k in self.w
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(d), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LocalJudge:
        j = cls()
        p = Path(path)
        if p.exists():
            for k, v in json.loads(p.read_text(encoding="utf-8")).items():
                j.w[k], j.mu[k], j.sd[k], j.n[k] = (
                    np.array(v["w"]),
                    np.array(v["mu"]),
                    np.array(v["sd"]),
                    v["n"],
                )
        return j


def _answer(q: Mapping[str, Any], p: Mapping[str, float]) -> dict[str, Any]:
    if q["type"] == "noul":
        return {"type": "noul", "noul": float(p["True"])}
    keys = [c["key"] for c in q["choices"]]
    pr = {k: float(p.get(k, 0.0)) for k in keys}
    z = sum(pr.values()) or 1.0
    pr = {k: v / z for k, v in pr.items()}
    top = max(pr, key=pr.get)  # type: ignore[arg-type]
    return {"type": "choice", "choice": top, "probabilities": pr, "confidence": pr[top]}


class LocalClient:
    """d3-compatible client backed by a ``LocalJudge``."""

    wants_meta = True
    model = "local-judge"

    def __init__(self, judge: LocalJudge) -> None:
        self.judge = judge
        self.calls = 0
        self.cache_hits = 0

    def available(self) -> bool:
        return True

    def ask(
        self,
        state: str,
        questions: Mapping[str, Any],
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        out: dict[str, Any] = {}
        for name, q in questions.items():
            m = (meta or {}).get(name)
            if m is None or not self.judge.trained(m["kind"]):
                raise D3Error(f"local judge cannot answer {name}")
            out[name] = _answer(q, self.judge.proba(m))
        return out


class TeacherStudentClient:
    """Hosted d3 teaches; the local judge answers once it is sure enough.

    ``tau`` is the confidence above which the local answer is used. Below it
    (or when the local judge is untrained for the kind) the hosted d3 is asked.
    ``tau=None`` is shadow mode: the hosted answer is always returned and
    agreement is counted for the takeover decision.
    """

    wants_meta = True

    def __init__(
        self, local: LocalClient, hosted: Any, *, tau: float | None = 0.8
    ) -> None:
        self.local, self.hosted, self.tau = local, hosted, tau
        self.model = f"student+{getattr(hosted, 'model', 'd3')}"
        self.calls = self.cache_hits = 0
        self.local_answers = self.hosted_answers = 0
        self.agree = self.compared = 0

    def available(self) -> bool:
        return True

    def ask(
        self,
        state: str,
        questions: Mapping[str, Any],
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        mine: dict[str, Any] = {}
        for name, q in questions.items():
            with contextlib.suppress(D3Error):
                mine.update(
                    self.local.ask(state, {name: q}, {name: (meta or {}).get(name)})
                )
        need = {
            n: q for n, q in questions.items() if n not in mine or self._unsure(mine[n])
        }
        if self.tau is None:
            need = dict(questions)
        got = self.hosted.ask(state, need) if need else {}
        self.hosted_answers += len(got)
        if self.tau is None:
            for n, a in got.items():
                if n in mine:
                    self.compared += 1
                    self.agree += int(self._top(a) == self._top(mine[n]))
            return got
        out = {n: a for n, a in mine.items() if n not in need}
        self.local_answers += len(out)
        out.update(got)
        return out

    @staticmethod
    def _top(a: Mapping[str, Any]) -> str:
        if a.get("type") == "noul":
            return str(float(a["noul"]) >= 0.5)
        return str(a["choice"])

    def _unsure(self, a: Mapping[str, Any]) -> bool:
        conf = (
            max(float(a["noul"]), 1 - float(a["noul"]))
            if a.get("type") == "noul"
            else float(a["confidence"])
        )
        return conf < (self.tau or 0.0)
