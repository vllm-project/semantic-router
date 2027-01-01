"""Sample shared projection boundaries by the traffic each edit can reroute."""

from collections import Counter
from itertools import pairwise

from recipe_lab.core.loop_evidence import is_number
from recipe_lab.search import rule_replay

_EXPOSURE_FRACTIONS = (0.05, 0.10, 0.20, 0.40, 0.60)


def _band_matches(output, score):
    bounds = (
        ("gt", lambda a, b: a > b),
        ("gte", lambda a, b: a >= b),
        ("lt", lambda a, b: a < b),
        ("lte", lambda a, b: a <= b),
    )
    return all(
        check(score, output[name])
        for name, check in bounds
        if isinstance(output.get(name), (int, float))
        and not isinstance(output.get(name), bool)
    )


def _mapping(recipe, name):
    projections = recipe.get("projections")
    mappings = projections.get("mappings") if isinstance(projections, dict) else None
    for mapping in mappings or []:
        if isinstance(mapping, dict) and mapping.get("name") == name:
            return mapping
    return None


def _with_band(row, outputs, matched):
    names = {item.get("name") for item in outputs}
    kept = [name for name in row.get("projections") or [] if name not in names]
    if matched is not None:
        kept.append(matched)
    return {**row, "projections": sorted(set(kept))}


def projection_row(recipe, entry, row):
    """Re-derive one row's projection names under the edited boundary."""
    mapping = _mapping(recipe, entry["mapping"])
    if mapping is None:
        return None
    score = (row.get("projection_scores") or {}).get(mapping.get("source"))
    if not is_number(score):
        return None
    outputs = [item for item in mapping.get("outputs") or [] if isinstance(item, dict)]
    matched = next(
        (item.get("name") for item in outputs if _band_matches(item, score)), None
    )
    return _with_band(row, outputs, matched)


def _raw_inputs(recipe, mapping):
    scores = recipe["projections"].get("scores") or []
    for score in scores:
        if score.get("name") == mapping.get("source"):
            return [
                f"systemone:{source['name']}"
                for source in score.get("inputs", [])
                if source.get("type") == "systemone"
                and source.get("value_source") == "raw"
            ]
    return []


def _traffic(recipe, mapping, target, parent_routes):
    """Replay each row once in the opposite band, independent of cutoff count."""
    upper, lower = target["upper_band"], target["lower_band"]
    outputs = mapping["outputs"]
    counts = Counter()
    partial = False
    raw_inputs = _raw_inputs(recipe, mapping)
    missing = 0
    for row, before in parent_routes:
        score = (row.get("projection_scores") or {}).get(mapping.get("source"))
        if not is_number(score):
            partial = True
            continue
        # A missing SystemOne input can produce a numeric zero in the router.
        # Replay still uses the delivered score, but never fit a cutoff to that default.
        values = row.get("signal_values") or {}
        if score == 0 and any(not is_number(values.get(key)) for key in raw_inputs):
            missing += 1
            partial = True
            continue
        band = next(
            (item["name"] for item in outputs if _band_matches(item, score)), None
        )
        if band not in (upper, lower):
            continue
        opposite = lower if band == upper else upper
        probe = _with_band(row, outputs, opposite)
        try:
            after = rule_replay.select(recipe, probe, require_decidable=True)
            counts[score] += int(rule_replay.route(after) != before)
        except rule_replay.UndecidableRouteError:
            # Keep potentially distinct splits when replay cannot prove equivalence.
            counts[score] += 1
            partial = True
    if raw_inputs:
        target["unconfirmed_zero_scores"] = missing
    return counts, partial


def _splits(counts, current):
    # On each side of the parent, changed request sets are nested. Equal
    # signed counts therefore identify the same set, even with tied scores.
    parent_left = sum(n for score, n in counts.items() if score < current)
    left = 0
    splits = {}
    for low, high in pairwise(sorted(counts)):
        left += counts[low]
        delta = left - parent_left
        if not delta:
            continue
        middle = low / 2 + high / 2
        cutoff = round(middle, 6)
        if not low < cutoff < high:
            cutoff = middle if low < middle else high
        if cutoff == current:
            continue
        if delta not in splits or abs(cutoff - current) < abs(splits[delta] - current):
            splits[delta] = cutoff
    return splits


def _sample(splits, total):
    """Cover both directions before spending more slots on one side."""
    remaining = dict(splits)
    chosen = []
    for index, fraction in enumerate(_EXPOSURE_FRACTIONS):
        if not remaining:
            break
        prefer_lower = index % 2 == 0
        preferred = [n for n in remaining if (n < 0) == prefer_lower]
        desired = fraction * total
        delta = min(preferred or remaining, key=lambda n: (abs(abs(n) - desired), n))
        chosen.append(remaining.pop(delta))
    return chosen


def refine(recipe, targets, parent_routes, *, mismatches=0):
    """Update the shared inventory before enumerating edits and their exposure."""
    for target in targets:
        mapping = _mapping(recipe, target["mapping"])
        if mapping is None:
            continue
        counts, partial = _traffic(recipe, mapping, target, parent_routes)
        splits = _splits(counts, target["current"])
        if not splits:
            continue
        values = _sample(splits, sum(counts.values()))
        if partial or mismatches:
            values.extend(target["classes"])
        target.update(
            classes=sorted(set(values)),
            editable=True,
            reason=None,
            candidate_source="observed_routes",
        )
