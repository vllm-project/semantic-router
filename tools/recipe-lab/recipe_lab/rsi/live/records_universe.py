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
from collections.abc import Iterable, Sequence
from typing import Any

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
    estimator: str = "legacy",
    propensity: float | None = None,
    prior_strength: float = 4.0,
) -> Universe:
    """``items`` are graded answers, and served records' errors (``served_error``),
    which carry no ``correct`` and make no case.

    ``estimator``: how outcomes a case never saw are filled in.

    legacy  draw from the (domain, model) rate once it has ``min_obs`` samples,
            else count as wrong (pessimistic, noisy)
    shrink  expected value of a rate shrunk toward the model's overall rate;
            thin cells are pulled to the model prior instead of to zero
    dr      shrink, plus an inverse-propensity correction on the cells that
            exploration did observe (``propensity`` = chance a non-served model
            is run on a case); robust when the rate model is biased
    """
    by_case: dict[str, dict[str, Any]] = {}
    # the answering model's latency on a case, and by (domain, model) whether each
    # request it served failed
    lat_seen: dict[tuple[str, str], float] = {}
    err_cells: dict[tuple[str, str], list[float]] = {}
    for it in items:
        if "model" not in it:
            continue
        if "correct" not in it:
            if it.get("error") is not None:
                cell = (str(it.get("domain") or "unknown"), str(it["model"]))
                err_cells.setdefault(cell, []).append(float(it["error"]))
            continue
        c = by_case.setdefault(
            str(it["case_id"]),
            {"domain": str(it.get("domain") or "unknown"), "obs": {}},
        )
        if it.get("domain"):
            c["domain"] = str(it["domain"])
        if it.get("served"):
            c["served"] = str(it["model"])
        c["obs"][str(it["model"])] = (
            float(bool(it["correct"])),
            float(it.get("cost", 0.0)),
        )
        if it.get("latency_ms") is not None:
            lat_seen[(str(it["case_id"]), str(it["model"]))] = float(it["latency_ms"])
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

    glob: dict[str, float] = {}
    for (_, mod), a in cnt.items():
        g = glob.setdefault(mod, [0.0, 0.0])  # type: ignore[assignment]
        g[0] += a[0]
        g[1] += a[2]
    mprior = {m: (g[0] / g[1] if g[1] else 0.0) for m, g in glob.items()}  # type: ignore[index]

    def shrunk(dom: str, mod: str) -> float:
        a = cnt.get((dom, mod), [0.0, 0.0, 0.0])
        pr = mprior.get(mod, 0.0)
        return (a[0] + prior_strength * pr) / (a[2] + prior_strength)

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
            r = rate(d, mod) if estimator == "legacy" else shrunk(d, mod)
            p_ok[k, j] = 0.0 if r is None else r
            if mod in c["obs"]:
                y, cost[k, j] = c["obs"][mod]
                correct[k, j] = y
                if estimator == "dr" and propensity and mod != c.get("served"):
                    w = min(1.0 / propensity, 10.0)
                    correct[k, j] = float(np.clip(r + w * (y - r), 0.0, 1.0))
            else:
                if estimator == "legacy":
                    correct[k, j] = float(rng.random() < r) if r is not None else 0.0
                else:
                    correct[k, j] = r
                cost[k, j] = cost_of(d, mod)
    p_cx = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
    lat_cells: dict[tuple[str, str], list[float]] = {}
    for (cid, mod), v in lat_seen.items():
        lat_cells.setdefault((by_case[cid]["domain"], mod), []).append(v)
    return Universe(
        names,
        correct,
        cost,
        dom_idx,
        p_dom,
        p_cx,
        p_ok,
        fold,
        domains=doms,
        latency_ms=_measured(lat_cells, cases, by_case, mi, own=lat_seen, worst=True),
        error=_measured(err_cells, cases, by_case, mi),
    )


def _measured(
    cells: dict[tuple[str, str], list[float]],
    cases: list[str],
    by_case: dict[str, dict[str, Any]],
    mi: dict[str, int],
    *,
    own: dict[tuple[str, str], float] | None = None,
    worst: bool = False,
) -> np.ndarray | None:
    """A case-by-model matrix from what records measured per (domain, model), or
    None when no record did. A case takes its ``own`` value where given, else the
    model's mean in its domain, else the model's overall mean, else (a model with
    no measurement at all) the worst value measured when ``worst``, or the overall
    mean."""
    if not cells:
        return None
    by_model: dict[str, list[float]] = {}
    for (_, mod), seen in cells.items():
        by_model.setdefault(mod, []).extend(seen)
    values = [v for seen in by_model.values() for v in seen]
    fallback = max(values) if worst else float(np.mean(values))
    cell_mean = {key: float(np.mean(seen)) for key, seen in cells.items()}
    model_mean = {mod: float(np.mean(seen)) for mod, seen in by_model.items()}
    out = np.zeros((len(cases), len(mi)), dtype=np.float32)
    for k, cid in enumerate(cases):
        dom = by_case[cid]["domain"]
        for mod, j in mi.items():
            mean = cell_mean.get((dom, mod), model_mean.get(mod, fallback))
            out[k, j] = (own or {}).get((cid, mod), mean)
    return out
