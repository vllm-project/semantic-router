"""Dataset adapters: any multi-model response matrix becomes a ``Universe``.

A response matrix is "prompt x model -> (score, cost)". RouterBench, SPROUT and
LLMRouterBench all fit. ``DatasetSpec`` also derives the drift scenario knobs
(who is strongest, who gets a price cut, who degrades, which domains surge)
from the data itself, so no dataset-specific constants are needed.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from recipe_lab.rsi.realdata.labels import DOMAINS, domain_of_item
from recipe_lab.rsi.realdata.universe import Universe, build_universe, load_routerbench

# Approximate public list prices, USD per 1M (input, output) tokens. SPROUT ships
# token counts but not prices; these only set the cost scale and ordering.
SPROUT_PRICES: dict[str, tuple[float, float]] = {
    "aws-claude-3-5-sonnet-v1": (3.0, 15.0),
    "aws-titan-text-premier-v1": (0.5, 1.5),
    "openai-gpt-4o": (2.5, 10.0),
    "openai-gpt-4o-mini": (0.15, 0.6),
    "wxai-granite-3-2b-instruct-8k-max-tokens": (0.1, 0.1),
    "wxai-granite-3-8b-instruct-8k-max-tokens": (0.2, 0.2),
    "wxai-llama-3-1-70b-instruct": (0.9, 0.9),
    "wxai-llama-3-1-8b-instruct": (0.2, 0.2),
    "wxai-llama-3-2-1b-instruct": (0.1, 0.1),
    "wxai-llama-3-2-3b-instruct": (0.06, 0.06),
    "wxai-llama-3-3-70b-instruct": (0.71, 0.71),
    "wxai-llama-3-405b-instruct": (5.0, 16.0),
    "wxai-mixtral-8x7b-instruct-v01": (0.6, 0.6),
}

LRB_BIG = (
    "gpt-5",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "deepseek-v3.1-terminus",
    "qwen3-235b-a22b-2507",
    "claude-sonnet-4",
)
LRB_SMALL = (
    "Qwen3-8B",
    "Llama-3.1-8B-Instruct",
    "glm-4-9b-chat",
    "gemma-2-9b-it",
    "granite-3.3-8b-instruct",
    "internlm3-8b-instruct",
)
LRB_DATASETS = ("mmlupro", "gpqa", "livecodebench", "livemathbench", "aime")


@dataclass
class World:
    """Scenario knobs derived from a Universe (see ``derive_world``)."""

    strongest: str
    second: str
    holdout: tuple[str, str]
    price_cut: dict[str, float]
    degrade: dict[str, float]
    surge: tuple[str, ...]
    min_quality: float


@dataclass
class DatasetSpec:
    name: str
    load: Callable[[int], Universe]
    world: Callable[[Universe], World] = field(default=None)  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# SPROUT
# ---------------------------------------------------------------------------


def load_sprout(
    path: str | Path, *, seed: int = 0, cache_dir: str | Path | None = None
) -> Universe:
    path = Path(path)
    cache = Path(cache_dir or path) / f"universe_sprout_seed{seed}.npz"
    if cache.exists():
        return _read_cache(cache)
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(path / "data" / "*.parquet")))
    models = list(SPROUT_PRICES)
    cols = ["dataset", "prompt", *models]
    texts: list[str] = []
    groups: list[str] = []
    correct: list[list[float]] = []
    cost: list[list[float]] = []
    for f in files:
        tb = pq.read_table(f, columns=cols)
        ds = tb["dataset"].to_pylist()
        pr = tb["prompt"].to_pylist()
        per = {m: tb[m].to_pylist() for m in models}
        for i in range(len(ds)):
            texts.append(str(pr[i]))
            groups.append(str(ds[i]))
            correct.append([float(per[m][i]["score"]) for m in models])
            cost.append(
                [
                    (
                        per[m][i]["num_input_tokens"] * SPROUT_PRICES[m][0]
                        + per[m][i]["num_output_tokens"] * SPROUT_PRICES[m][1]
                    )
                    / 1e6
                    for m in models
                ]
            )
    return _finish(cache, models, correct, cost, groups, texts, seed)


# ---------------------------------------------------------------------------
# LLMRouterBench
# ---------------------------------------------------------------------------


def load_llmrouterbench(
    path: str | Path,
    *,
    seed: int = 0,
    cache_dir: str | Path | None = None,
    models: tuple[str, ...] = LRB_BIG + LRB_SMALL,
    datasets: tuple[str, ...] = LRB_DATASETS,
) -> Universe:
    path = Path(path)
    cache = Path(cache_dir or path) / f"universe_lrb_seed{seed}.npz"
    if cache.exists():
        return _read_cache(cache)
    per_ds: dict[str, dict[str, dict[str, dict]]] = {}
    for ds in datasets:
        # rows are keyed by query text so different splits of one dataset merge
        rows: dict[str, dict[str, dict]] = {}
        for m in models:
            for fp in sorted(glob.glob(str(path / ds / "*" / m / "*.json"))):
                with open(fp) as fh:
                    records = json.load(fh)["records"]
                for r in records:
                    key = str(r.get("origin_query") or r.get("prompt"))
                    rows.setdefault(key, {}).setdefault(m, r)
        full = {k: v for k, v in rows.items() if len(v) == len(models)}
        if full:
            per_ds[ds] = full
    texts: list[str] = []
    groups: list[str] = []
    correct: list[list[float]] = []
    cost: list[list[float]] = []
    for ds, rows in per_ds.items():
        for _, recs in sorted(rows.items()):
            first = recs[models[0]]
            texts.append(str(first.get("prompt") or first.get("origin_query") or ""))
            groups.append(ds)
            correct.append([float(recs[m]["score"]) for m in models])
            cost.append([float(recs[m]["cost"]) for m in models])
    if not texts:
        raise FileNotFoundError(f"no complete rows under {path}")
    return _finish(cache, list(models), correct, cost, groups, texts, seed)


# ---------------------------------------------------------------------------


def _finish(cache, models, correct, cost, groups, texts, seed) -> Universe:
    dom = np.array([DOMAINS.index(domain_of_item(g, t)) for g, t in zip(groups, texts)])
    c = np.asarray(correct, dtype=np.float32)
    k = np.asarray(cost, dtype=np.float64)
    uni = build_universe(models, c, k, dom, texts, seed=seed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        models=np.array(models),
        correct=uni.correct,
        cost=uni.cost,
        domain=uni.domain,
        fold=uni.fold,
        p_domain=uni.p_domain,
        p_complexity=uni.p_complexity,
        p_success=uni.p_success,
    )
    return uni


def _read_cache(cache: Path) -> Universe:
    z = np.load(cache, allow_pickle=True)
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


# ---------------------------------------------------------------------------
# derived world
# ---------------------------------------------------------------------------


def derive_world(uni: Universe) -> World:
    """Scenario knobs from the data, without any hand-picked model names."""
    tr = uni.rows(0)
    q = uni.correct[tr].mean(axis=0)
    c = uni.cost[tr].mean(axis=0)
    order = np.argsort(-q)
    strongest, second = uni.models[order[0]], uni.models[order[1]]
    # price cut: the two best models get cheaper (as in a provider price war)
    price_cut = {strongest: 0.12, second: 0.3}
    # degrade: two cost-efficient mid models lose quality
    ok = q >= 0.5 * q[order[0]]
    eff = [
        j for j in np.argsort(-(q / (c + 1e-9))) if uni.models[j] != strongest and ok[j]
    ]
    rest = [j for j in order if uni.models[j] != strongest and j not in eff]
    eff = (eff + rest)[:2]
    deg = {uni.models[j]: r for j, r in zip(eff, (0.6, 0.5))}
    share = np.bincount(uni.domain[tr], minlength=len(uni.domains)) / max(len(tr), 1)
    other = uni.domains.index("other")
    top = [uni.domains[i] for i in np.argsort(-share) if i != other and share[i] > 0]
    surge = tuple(top[:4])
    return World(
        strongest=strongest,
        second=second,
        holdout=(strongest, second),
        price_cut=price_cut,
        degrade=deg,
        surge=surge,
        min_quality=round(float(q[order[0]]) - 0.06, 2),
    )


def routerbench_world(uni: Universe) -> World:
    """Hand-set knobs of the original RouterBench study (kept for comparability)."""
    return World(
        strongest="gpt-4-1106-preview",
        second="claude-v2",
        holdout=("gpt-4-1106-preview", "claude-v2"),
        price_cut={"gpt-4-1106-preview": 0.12, "claude-v2": 0.3},
        degrade={"zero-one-ai/Yi-34B-Chat": 0.6, "claude-instant-v1": 0.5},
        surge=("math", "computer science", "law", "health"),
        min_quality=0.72,
    )


def get_dataset(name: str, root: str | Path | None = None) -> DatasetSpec:
    root = root or os.environ.get("RSI_DATA_ROOT")
    if not root:
        raise RuntimeError(
            "set RSI_DATA_ROOT to the directory holding routerbench/, SPROUT/ "
            "and LLMRouterBench/bench-release/"
        )
    base = Path(root)
    if name == "routerbench":
        p = base / "routerbench" / "routerbench_0shot.pkl"
        return DatasetSpec(
            name,
            lambda seed: load_routerbench(p, seed=seed, cache_dir=p.parent),
            routerbench_world,
        )
    if name == "sprout":
        p = base / "SPROUT"
        return DatasetSpec(
            name,
            lambda seed: load_sprout(p, seed=seed, cache_dir=base / "_rsi_cache"),
            derive_world,
        )
    if name == "llmrouterbench":
        p = base / "LLMRouterBench" / "bench-release"
        return DatasetSpec(
            name,
            lambda seed: load_llmrouterbench(
                p, seed=seed, cache_dir=base / "_rsi_cache"
            ),
            derive_world,
        )
    raise ValueError(f"unknown dataset {name!r}")


DATASETS = ("routerbench", "sprout", "llmrouterbench")
