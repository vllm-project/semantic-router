"""Turn Router Replay evidence items into a replayable case matrix.

Replay only records what actually ran: the answering model and, with shadow
dispatch, a few more. To score a *candidate* config we need every case under
every model it might route to. We use the recorded result where there is one.
Where there is none we draw from the observed rate of the same (domain, model)
pair, and only when that pair has at least ``min_obs`` observations. A pair with
less evidence is scored as always wrong. This is deliberately pessimistic: a
config that leans on models nobody has measured cannot pass the gate, so the
loop needs exploration traffic before it may use a new model.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable, Sequence

import numpy as np

from recipe_lab.rsi.realdata.universe import Universe

FOLD_SPLIT = ((0, 10), (1, 45), (2, 75), (3, 100))  # train/calib/dev/live by hash %100


def _fold(case_id: str, seed: int) -> int:
    h = int(hashlib.md5(f"{seed}:{case_id}".encode()).hexdigest()[:8], 16) % 100
    for fold, upper in FOLD_SPLIT:
        if h < upper:
            return fold
    return 3


def build_records_universe(
    items: Iterable[dict[str, Any]],
    models: Sequence[str],
    *,
    min_obs: int = 8,
    seed: int = 0,
) -> Universe:
    by_case: dict[str, dict[str, Any]] = {}
    for it in items:
        if "model" not in it or "correct" not in it:
            continue
        c = by_case.setdefault(
            str(it["case_id"]), {"domain": str(it.get("domain") or "unknown"), "obs": {}}
        )
        if it.get("domain"):
            c["domain"] = str(it["domain"])
        c["obs"][str(it["model"])] = (
            float(bool(it["correct"])),
            float(it.get("cost", 0.0)),
        )
    names = sorted({m for c in by_case.values() for m in c["obs"]} | set(models))
    doms = tuple(sorted({c["domain"] for c in by_case.values()}))
    di = {d: i for i, d in enumerate(doms)}
    mi = {m: j for j, m in enumerate(names)}
    cases = sorted(by_case)
    n, m = len(cases), len(names)

    cnt: dict[tuple[str, str], list[float]] = {}
    mcost: dict[str, list[float]] = {}
    for cid in cases:
        c = by_case[cid]
        for mod, (ok, cost) in c["obs"].items():
            a = cnt.setdefault((c["domain"], mod), [0.0, 0.0, 0.0])
            a[0] += ok
            a[1] += cost
            a[2] += 1.0
            mcost.setdefault(mod, []).append(cost)
    all_costs = [x for v in mcost.values() for x in v] or [0.0]
    worst = float(max(all_costs))

    def rate(dom: str, mod: str) -> float | None:
        a = cnt.get((dom, mod))
        return None if a is None or a[2] < min_obs else a[0] / a[2]

    def cost_of(dom: str, mod: str) -> float:
        a = cnt.get((dom, mod))
        if a is not None and a[2] > 0:
            return a[1] / a[2]
        if mod in mcost:
            return float(np.mean(mcost[mod]))
        return worst

    rng = np.random.default_rng(seed + 991)
    correct = np.zeros((n, m), dtype=np.float32)
    cost = np.zeros((n, m), dtype=np.float32)
    p_ok = np.zeros((n, m), dtype=np.float32)
    dom_idx = np.zeros(n, dtype=int)
    fold = np.zeros(n, dtype=int)
    p_dom = np.zeros((n, max(len(doms), 1)), dtype=np.float32)
    for k, cid in enumerate(cases):
        c = by_case[cid]
        d = c["domain"]
        dom_idx[k] = di[d]
        p_dom[k, di[d]] = 1.0
        fold[k] = _fold(cid, seed)
        for mod, j in mi.items():
            r = rate(d, mod)
            p_ok[k, j] = 0.0 if r is None else r
            if mod in c["obs"]:
                correct[k, j], cost[k, j] = c["obs"][mod]
            else:
                correct[k, j] = float(rng.random() < r) if r is not None else 0.0
                cost[k, j] = cost_of(d, mod)
    p_cx = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
    return Universe(names, correct, cost, dom_idx, p_dom, p_cx, p_ok, fold, domains=doms)
