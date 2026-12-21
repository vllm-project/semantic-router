"""Learning from the gate: how far to trust d3 on each kind of item.

The statistical gate writes a verdict for every candidate into the RSI ledger.
Each candidate this proposer emitted is traced back to the d3 items it changed.
A candidate that passes counts for its items, one that fails counts against
them (shared equally). From that, trust is kept per (domain, item kind) and
per kind, as a Beta posterior that shrinks toward the kind level.

Trust changes how the proposer works, not what d3 sees:
  - an item d3 is sure about but that keeps failing the gate drops back to
    "unsure" and is settled by the A/B step;
  - an item that fails persistently is no longer taken from d3 at all and is
    left to Bayesian optimization and evolution, which also get more budget.

No new store is needed: verdicts come from the existing ledger, and the small
state file only lets the learning survive a restart.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

Item = tuple[str, str]  # (domain, kind)


class TrustBook:
    def __init__(
        self,
        *,
        shrink: float = 2.0,
        distrust_below: float = 0.25,
        min_obs: float = 3.0,
        state_path: str | Path | None = None,
    ) -> None:
        self.shrink, self.distrust_below, self.min_obs = shrink, distrust_below, min_obs
        self.state_path = Path(state_path) if state_path else None
        self.ok: dict[str, float] = {}
        self.bad: dict[str, float] = {}
        self.prov: dict[str, list[list[str]]] = {}  # candidate id -> items
        self.settled: set[str] = set()
        self._load()

    # ------------------------------------------------------------ bookkeeping
    @staticmethod
    def _k(dom: str | None, kind: str) -> str:
        return f"{dom}|{kind}" if dom is not None else f"*|{kind}"

    def record(self, candidate_id: str, items: Iterable[Item]) -> None:
        its = [[d, k] for d, k in items]
        if its:
            self.prov[candidate_id] = its
            self._save()

    def observe(self, items: Iterable[Item], passed: bool) -> None:
        its = list(items)
        if not its:
            return
        w = 1.0 / len(its)
        for d, k in its:
            for key in (self._k(d, k), self._k(None, k), "*|*"):
                tgt = self.ok if passed else self.bad
                tgt[key] = tgt.get(key, 0.0) + w

    def ingest(self, verdicts: Iterable[Mapping[str, Any]]) -> int:
        """Settle recorded candidates from ledger verdict events."""
        by: dict[str, list[str]] = {}
        for row in verdicts:
            p = row.get("payload", row)
            cid = p.get("candidate_id")
            if cid in self.prov and cid not in self.settled:
                by.setdefault(cid, []).append(str(p.get("result")))
        n = 0
        for cid, res in by.items():
            if any(r == "FAIL" for r in res):
                self.observe([tuple(i) for i in self.prov[cid]], False)
            elif all(r == "PASS" for r in res):
                self.observe([tuple(i) for i in self.prov[cid]], True)
            else:
                continue
            self.settled.add(cid)
            n += 1
        if n:
            self._save()
        return n

    # ----------------------------------------------------------------- reading
    def _rate(self, key: str, prior: float) -> tuple[float, float]:
        a, b = self.ok.get(key, 0.0), self.bad.get(key, 0.0)
        n = a + b
        return (a + self.shrink * prior) / (n + self.shrink), n

    def global_rate(self) -> float:
        r, _ = self._rate("*|*", 0.5)
        return r

    def trust(self, dom: str, kind: str) -> float:
        kr, _ = self._rate(self._k(None, kind), self.global_rate())
        r, _ = self._rate(self._k(dom, kind), kr)
        return r

    def observations(self, dom: str, kind: str) -> float:
        return self._rate(self._k(dom, kind), 0.5)[1]

    def factor(self, dom: str, kind: str) -> float:
        """Multiplier for d3's confidence; 1.0 unless this item fails more than usual."""
        g = max(self.global_rate(), 0.5)
        return min(1.0, self.trust(dom, kind) / g)

    def distrusted(self, dom: str, kind: str) -> bool:
        return (
            self.observations(dom, kind) >= self.min_obs
            and self.trust(dom, kind) < self.distrust_below
        )

    def summary(self) -> dict[str, Any]:
        kinds = {}
        for k in ("pick", "casc", "fb", "gate"):
            kinds[k] = {
                "ok": round(self.ok.get(self._k(None, k), 0.0), 2),
                "bad": round(self.bad.get(self._k(None, k), 0.0), 2),
            }
        return {
            "global_rate": round(self.global_rate(), 3),
            "settled": len(self.settled),
            "kinds": kinds,
        }

    # ------------------------------------------------------------ persistence
    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(
                {
                    "ok": self.ok,
                    "bad": self.bad,
                    "prov": self.prov,
                    "settled": sorted(self.settled),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def _load(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.ok, self.bad = dict(d.get("ok", {})), dict(d.get("bad", {}))
        self.prov = dict(d.get("prov", {}))
        self.settled = set(d.get("settled", []))
