"""External memory for the proposer: what past proposals did, and retrieval.

No weights change. Each entry says: in a situation like this, an item of this
kind with these features was (not) worth it. Retrieval turns similar entries
into a few plain sentences that are added to the state d3 reads.

Credit assignment: an A/B step on the calibration split labels one item
(objective gain or not). A whole candidate is labelled by its verdicts after the
gate ran (all PASS = accepted); its items share that label.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

GAP_BUCKETS = ((0.01, "within 1 point of the best"), (0.04, "1-4 points below the best"),
               (0.10, "4-10 points below the best"), (9.0, "more than 10 points below the best"))
COST_BUCKETS = ((0.1, "under 10% of the best model's cost"), (0.35, "10-35% of the best model's cost"),
                (0.7, "35-70% of the best model's cost"), (99.0, "70% or more of the best model's cost"))


def _bucket(x: float, table) -> int:
    for i, (hi, _) in enumerate(table):
        if x <= hi:
            return i
    return len(table) - 1


def pick_features(gap: float, cost_ratio: float) -> dict[str, int]:
    return {"gap": _bucket(gap, GAP_BUCKETS), "cost": _bucket(cost_ratio, COST_BUCKETS)}


class Memory:
    """Append-only JSONL memory with read-only warm start from other runs."""

    def __init__(
        self,
        write_path: str | Path | None = None,
        *,
        read_dir: str | Path | None = None,
        dataset: str = "",
        exclude_dataset: bool = True,
        run_id: str = "",
    ) -> None:
        self.write_path = Path(write_path) if write_path else None
        if self.write_path:
            self.write_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset = dataset
        self.run_id = run_id or f"run-{int(time.time())}"
        self.entries: list[dict[str, Any]] = []
        self.pending: dict[str, list[dict[str, Any]]] = {}
        if read_dir and Path(read_dir).is_dir():
            for f in sorted(Path(read_dir).glob("*.jsonl")):
                for line in f.read_text().splitlines():
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if exclude_dataset and e.get("dataset") == dataset:
                        continue
                    self.entries.append(e)
        self.warm = len(self.entries)

    # ---- writing --------------------------------------------------------
    def add(
        self,
        kind: str,
        feat: Mapping[str, Any],
        accepted: bool,
        d_obj: float,
        shares: Mapping[str, float],
        src: str,
    ) -> None:
        e = {
            "run": self.run_id,
            "dataset": self.dataset,
            "kind": kind,
            "feat": dict(feat),
            "accepted": bool(accepted),
            "d_obj": float(d_obj),
            "shares": {k: round(float(v), 4) for k, v in shares.items()},
            "src": src,
        }
        self.entries.append(e)
        if self.write_path:
            with self.write_path.open("a") as f:
                f.write(json.dumps(e) + "\n")

    def hold(self, cand_id: str, items: Iterable[dict[str, Any]]) -> None:
        self.pending[cand_id] = list(items)

    # observer protocol: called by the orchestrator after each round
    def observe(self, candidates: Sequence[Any], verdicts: Sequence[Any], picked: Any) -> None:
        by: dict[str, list[Any]] = defaultdict(list)
        for v in verdicts:
            by[v.candidate_id].append(v)
        for c in candidates:
            items = self.pending.pop(c.id, None)
            if not items:
                continue
            vs = by.get(c.id, [])
            ok = bool(vs) and all(getattr(v.result, "value", v.result) == "PASS" for v in vs)
            for it in items:
                self.add(
                    it["kind"], it["feat"], ok, it.get("d_obj", 0.0), it["shares"], "verdict"
                )

    # ---- retrieval ------------------------------------------------------
    @staticmethod
    def _sim(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        keys = set(a) | set(b)
        dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def lessons(self, shares: Mapping[str, float], *, top: int = 150, min_n: float = 4.0) -> dict[str, list[str]]:
        """Sentences per item kind, from the entries most similar to ``shares``."""
        if not self.entries:
            return {}
        scored = sorted(
            self.entries, key=lambda e: -self._sim(shares, e.get("shares", {}))
        )[:top]
        agg: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for e in scored:
            w = 1.0
            f = e["feat"]
            key = (e["kind"], f.get("gap"), f.get("cost"), f.get("gate"))
            a = agg[key]
            a[0] += w * (1.0 if e["accepted"] else 0.0)
            a[1] += w
        out: dict[str, list[str]] = defaultdict(list)
        for (kind, gap, cost, gate), (acc, n) in sorted(
            agg.items(), key=lambda kv: (kv[0][0], str(kv[0][1:]))
        ):
            if n < min_n:
                continue
            if kind == "pick" and gap is not None and cost is not None:
                desc = (
                    f"choosing a model {GAP_BUCKETS[gap][1]} that costs "
                    f"{COST_BUCKETS[cost][1]}"
                )
            elif kind == "casc" and gap is not None:
                desc = f"a cascade whose cheap first model is {GAP_BUCKETS[gap][1]}"
            elif kind == "gate" and gate is not None:
                desc = f"an escalation threshold of {gate}"
            else:
                continue
            out[kind].append(f"{desc}: kept {int(round(acc))} of {int(round(n))} times")
        return dict(out)
