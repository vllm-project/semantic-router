"""Paired estimates for a fixed set of seeds, with items as sampling units."""

import math
import random
from collections import defaultdict
from statistics import mean

MIN_CI_ITEMS = 2


def percentile(ordered, probability):
    """Linearly interpolate at (n - 1) * probability in a sorted sample."""
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    start = float(ordered[lower])
    return start + (position - lower) * (float(ordered[math.ceil(position)]) - start)


def _interval(clusters, seed, resamples):
    # Keep every observed seed for a drawn item. Missing pairs can give items
    # different weights, so the denominator must also be resampled.
    if len(clusters) < MIN_CI_ITEMS:
        return None
    first = next(iter(clusters.values()))[0]
    if all(x == first for values in clusters.values() for x in values):
        return [float(first), float(first)]
    units = [(sum(values), len(values)) for values in clusters.values()]
    rng = random.Random(seed)
    estimates = []
    for _ in range(resamples):
        draw = rng.choices(units, k=len(units))
        estimates.append(float(sum(x for x, _ in draw) / sum(n for _, n in draw)))
    estimates.sort()
    return [percentile(estimates, p) for p in (0.025, 0.975)]


def _quality_bounds(pairs):
    # Each unknown score can independently take any value in [0, 1].
    return [
        float(
            mean(
                (arm if arm is not None else endpoint)
                - (base if base is not None else 1 - endpoint)
                for _, base, arm in pairs
            )
        )
        for endpoint in (0, 1)
    ]


def compare(baseline, arm, seed, resamples):
    """Compare complete validated matrices keyed by (item_id, seed)."""
    keys = sorted(baseline)
    metrics = {}
    for name in baseline[keys[0]]:
        pairs = [(k[0], baseline[k][name], arm[k][name]) for k in keys]
        metrics[name] = _paired_metric(pairs, seed, resamples)
        if name == "quality":
            metrics[name]["planned_delta_bounds"] = _quality_bounds(pairs)
    return metrics


def _paired_metric(pairs, seed, resamples):
    matched = [
        (item, base, arm)
        for item, base, arm in pairs
        if base is not None and arm is not None
    ]
    clusters = defaultdict(list)
    for item, base, arm in matched:
        clusters[item].append(arm - base)
    return {
        "pairs": len(matched),
        "items": len(clusters),
        "baseline_only": sum(b is not None and a is None for _, b, a in pairs),
        "arm_only": sum(b is None and a is not None for _, b, a in pairs),
        "neither": sum(b is None and a is None for _, b, a in pairs),
        "baseline_mean": float(mean(b for _, b, _ in matched)) if matched else None,
        "arm_mean": float(mean(a for _, _, a in matched)) if matched else None,
        "mean_delta": float(mean(a - b for _, b, a in matched)) if matched else None,
        "delta_ci95": _interval(clusters, seed, resamples),
    }
