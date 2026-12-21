"""Find the smallest configuration that is still as good, with error control.

1. Screen: for each measurable component, test on replay that the document
   *without* it is non-inferior in quality and no meaningfully costlier. Each
   test is an anytime-valid betting e-process, run on a growing pool of fresh
   replay draws and dropped from the pool as soon as it is decided (successive
   elimination, so samples go to the ambiguous components). The level is split
   across components, so the chance of marking any harmful component removable
   is at most ``alpha``.
2. Combine: components that are harmless one by one can be harmful together.
   Group testing finds a large jointly removable set: try everything at once,
   and on failure split in halves, each try on fresh draws.
3. Dead code that needs no test (signals no decision reads) goes for free, and
   components replay cannot measure (plugins) go only on explicit usage
   evidence.

Replay is the measuring stick, so the claim is "non-inferior on replay of the
traffic seen so far"; the gate and the live canary still decide what ships.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from recipe_lab.rsi.prune.components import (
    Component,
    Protection,
    dead_signals,
    extract,
    remove,
    size,
)
from recipe_lab.rsi.prune.eprocess import BettingTest, e_bh


@dataclass
class PruneConfig:
    alpha: float = 0.05
    delta: float | None = (
        None  # quality tolerance; default: the goal's non_inferior_delta
    )
    cost_tol: float = 0.05  # removal may cost up to this fraction more per request
    max_epochs: int = 8  # fresh replay draws per test
    control: str = "fwer"  # or "fdr" (e-BH) for the screening stage
    min_usage_n: int = 300  # requests of evidence before a zero-usage plugin is dropped
    group_test: bool = True


@dataclass
class PruneResult:
    document: dict[str, Any]
    removed: list[Component] = field(default_factory=list)
    free: list[Component] = field(default_factory=list)  # dead signals, unused plugins
    screened: int = 0
    tests: int = 0
    epochs: int = 0
    evidence: dict[str, dict[str, float]] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    @property
    def n_removed(self) -> int:
        return len(self.removed) + len(self.free)


def _pair(base, cand):
    b = {r.case_id: r for r in base}
    return [(b[r.case_id], r) for r in cand if r.case_id in b]


class _Compare:
    """Sequential comparison of ``doc_without`` against ``doc`` on shared draws."""

    def __init__(
        self, delta: float, cost_tol: float, scale: float, mean_cost: float
    ) -> None:
        self.q = BettingTest(delta)
        eps = cost_tol * mean_cost / scale if scale > 0 else 0.0
        self.c = BettingTest(eps)
        self.scale = scale

    def update(self, base, cand) -> None:
        pairs = _pair(base, cand)
        self.q.update(c.correct - b.correct for b, c in pairs)
        self.c.update((b.cost - c.cost) / self.scale for b, c in pairs)

    def passes(self, alpha: float) -> bool:  # intersection-union: both must hold
        return self.q.rejects(alpha) and self.c.rejects(alpha)

    def log_e(self) -> float:
        return min(self.q.log_e, self.c.log_e)

    def harmful(self) -> bool:
        return self.q.clearly_harmful()


class Pruner:
    def __init__(
        self,
        backend: Any,
        goal: Any,
        cfg: PruneConfig | None = None,
        *,
        protected: Callable[[Component], bool] | Protection | None = None,
        usage: Callable[[Component], tuple[int, int]] | None = None,
        epoch_base: int = 50_000,
    ) -> None:
        self.backend, self.goal = backend, goal
        self.cfg = cfg or PruneConfig()
        self.delta = (
            self.cfg.delta
            if self.cfg.delta is not None
            else float(goal.non_inferior_delta)
        )
        self.protected = protected or (lambda c: False)
        self.usage = usage
        self._epoch = epoch_base

    # ---- draws ---------------------------------------------------------
    def _draw(self, k: int, offset: int) -> tuple[str, int]:
        return (
            ("dev", 0)
            if (k == 0 and offset == 0)
            else ("live", self._epoch_id(offset, k))
        )

    def _epoch_id(self, offset: int, k: int) -> int:
        return self._epoch + offset * 1000 + k

    def _run(self, doc: dict[str, Any], k: int, offset: int):
        split, ep = self._draw(k, offset)
        return self.backend.run(doc, split, epoch=ep)

    def _scale(self, base) -> tuple[float, float]:
        costs = [r.cost for r in base] or [1.0]
        return max(max(costs) * 1.5, 1e-12), sum(costs) / len(costs)

    # ---- stage 1: screen ------------------------------------------------
    def _screen(self, doc: dict[str, Any], comps: list[Component], res: PruneResult):
        base0 = self._run(doc, 0, 0)
        scale, mean_cost = self._scale(base0)
        cmp: dict[Component, _Compare] = {}
        docs: dict[Component, dict[str, Any]] = {}
        for c in comps:
            d = remove(doc, [c])
            if d == doc:
                continue
            docs[c] = d
            cmp[c] = _Compare(self.delta, self.cfg.cost_tol, scale, mean_cost)
        m = max(len(cmp), 1)
        a_each = self.cfg.alpha / m if self.cfg.control == "fwer" else self.cfg.alpha
        active = set(cmp)
        done: dict[Component, str] = {}
        for k in range(self.cfg.max_epochs + 1):
            if not active:
                break
            base = base0 if k == 0 else self._run(doc, k, 0)
            res.epochs = max(res.epochs, k + 1)
            for c in list(active):
                cmp[c].update(base, self._run(docs[c], k, 0))
                if self.cfg.control == "fwer" and cmp[c].passes(a_each):
                    done[c] = "removable"
                    active.discard(c)
                elif cmp[c].harmful():
                    done[c] = "harmful"
                    active.discard(c)
        for c, t in cmp.items():
            res.evidence[str(c)] = {
                "log_e_q": t.q.log_e,
                "log_e_c": t.c.log_e,
                "n": float(t.q.n),
                "dq": t.q.mean,
                "dcost": t.c.mean * t.scale,
            }
        if self.cfg.control == "fdr":
            order = list(cmp)
            hit = e_bh([cmp[c].log_e() for c in order], self.cfg.alpha)
            removable = [order[i] for i in hit]
        else:
            removable = [c for c, s in done.items() if s == "removable"]
        res.screened = len(cmp)
        removable.sort(key=lambda c: -cmp[c].log_e())
        return removable

    # ---- stage 2: joint confirmation -----------------------------------
    def _confirm(
        self, doc: dict[str, Any], removable: list[Component], res: PruneResult
    ):
        if not removable:
            return []
        n_tests = 2 * len(removable)
        a_j = self.cfg.alpha / n_tests
        accepted: list[Component] = []
        queue: list[list[Component]] = [removable]
        offset = 1
        while queue:
            chunk = queue.pop(0)
            trial = accepted + chunk
            d = remove(doc, trial)
            ok = self._sequential(doc, d, a_j, offset, res)
            offset += 1
            res.tests += 1
            if ok:
                accepted = trial
            elif len(chunk) > 1:
                h = len(chunk) // 2
                queue = [chunk[:h], chunk[h:], *queue]
        return accepted

    def _sequential(self, doc, doc_wo, alpha, offset, res) -> bool:
        base0 = self._run(doc, 1, offset)
        scale, mean_cost = self._scale(base0)
        t = _Compare(self.delta, self.cfg.cost_tol, scale, mean_cost)
        for k in range(1, self.cfg.max_epochs + 1):
            base = base0 if k == 1 else self._run(doc, k, offset)
            t.update(base, self._run(doc_wo, k, offset))
            res.epochs = max(res.epochs, k)
            if t.passes(alpha):
                return True
            if t.harmful():
                return False
        return False

    # ---- entry ---------------------------------------------------------
    def run(self, doc: dict[str, Any]) -> PruneResult:
        res = PruneResult(document=doc)
        comps = extract(doc)
        n_dec = sum(1 for c in comps if c.kind == "decision")
        measurable = [c for c in comps if c.measurable and not self.protected(c)]
        if n_dec <= 1:
            measurable = [c for c in measurable if c.kind != "decision"]
        removable = self._screen(doc, measurable, res)
        if n_dec - sum(1 for c in removable if c.kind == "decision") < 1:
            removable = [c for c in removable if c.kind != "decision"]
        res.log.append(
            f"screen: {len(removable)}/{res.screened} individually removable"
        )
        accepted = (
            self._confirm(doc, removable, res) if self.cfg.group_test else removable
        )
        res.removed = accepted
        new = remove(doc, accepted, keep_signals=self.protected)
        free = [c for c in dead_signals(new) if not self.protected(c)]
        if self.usage:
            for c in extract(new):
                if c.kind == "plugin" and not self.protected(c):
                    hits, total = self.usage(c)
                    if total >= self.cfg.min_usage_n and hits == 0:
                        free.append(c)
        new = remove(new, free, gc_signals=False, keep_signals=self.protected)
        res.free = free
        res.document = new
        res.log.append(
            f"confirm: kept {len(accepted)} removals in {res.tests} joint tests; free {len(free)}; size {size(doc)} -> {size(new)}"
        )
        return res
