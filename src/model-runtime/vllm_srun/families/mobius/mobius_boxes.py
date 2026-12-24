"""."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .mobius_ordinal import __name__ as _mobius_ordinal_module  # fetched with the remote code
from . import mobius_ordinal as ordinal

BINS = 128
EDGES = ("top", "bottom", "left", "right")
SMOOTHING = 0.1
SIGMA_BINS = 2.0
IOU_HIT = 0.5
CONFIDENCE_SAMPLES = 512
SUFFIX = "\n".join(f"{edge}:" for edge in EDGES)
REPLY = "Reply with the edge codes."


# ---------------------------------------------------------------------------------------------------------------------
# Rendering and readout positions
# ---------------------------------------------------------------------------------------------------------------------


def question_lines(question: dict[str, Any], codes: Sequence[str]) -> list[str]:
    """."""
    if len(codes) < BINS:
        raise ValueError(f"a box needs {BINS} answer codes")
    return ["", "Box:",
            f"Find the target. Give its top, bottom, left and right edges, each as a code on a {BINS}-step scale "
            f"across the image: {codes[0]} is the top or left side, {codes[BINS - 1]} the bottom or right side.",
            "", REPLY]


def readout_offsets(tokenizer, text: str) -> list[int]:
    """Offsets from the prompt's last token of the tokens ending at each edge marker's colon, in ``EDGES`` order (the
    last is 0). A tokenizer that merges the colon with the newline after it (MG15's ``:\\n``) is read at that token.
    Every media placeholder precedes the markers, so the offsets do not change when media expand."""
    if not text.endswith(SUFFIX):
        raise ValueError("a box prompt must end with its edge markers")
    base = len(text) - len(SUFFIX)
    ends, at = [], 0
    for edge in EDGES:
        at = SUFFIX.index(f"{edge}:", at) + len(edge) + 1
        ends.append(base + at)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    stops = [stop for _, stop in enc["offset_mapping"]]
    from_end = stops[::-1]
    out = []
    for end in ends:
        if end in from_end:
            out.append(from_end.index(end))
            continue
        k = next((i for i, stop in enumerate(stops) if stop > end), None)
        if k is None or text[end:stops[k]].strip():
            raise ValueError("an edge marker's colon is not the end of a token")
        out.append(len(stops) - 1 - k)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------------------------------------------------


def validate(box: Mapping[str, float]) -> dict[str, float]:
    """The four edges as floats; refuses a box outside the image, non-finite, or empty."""
    if not isinstance(box, Mapping) or set(EDGES) - set(box):
        raise ValueError(f"a box needs the edges {EDGES}")
    values = {edge: float(box[edge]) for edge in EDGES}
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values.values()):
        raise ValueError(f"box edges must be fractions of the image in [0, 1]: {values}")
    if not (values["top"] < values["bottom"] and values["left"] < values["right"]):
        raise ValueError(f"a box needs top < bottom and left < right: {values}")
    return values


def position(edge: float) -> float:
    """An edge fraction in bin units (bin k's centre is (k + 0.5) / BINS)."""
    return float(edge) * BINS - 0.5


def edge_target(edge: float, smoothing: float = SMOOTHING, sigma: float = SIGMA_BINS) -> list[float]:
    return ordinal.target(position(edge), BINS, smoothing, sigma)


def targets(box: Mapping[str, float]) -> list[list[float]]:
    """Soft targets over the ``BINS`` codes of the four readouts, in ``EDGES`` order."""
    values = validate(box)
    return [edge_target(values[edge]) for edge in EDGES]


# ---------------------------------------------------------------------------------------------------------------------
# Answer and confidence
# ---------------------------------------------------------------------------------------------------------------------


def edge_value(probs: Sequence[float], point: str = "mean") -> float:
    if len(probs) != BINS:
        raise ValueError(f"an edge distribution has {BINS} bins, got {len(probs)}")
    if point == "mean":
        return (ordinal.expected(probs) + 0.5) / BINS
    if point == "median":
        return (ordinal.median(probs) + 0.5) / BINS
    raise ValueError("point must be 'mean' or 'median'")


def order_edges(a: float, b: float) -> tuple[float, float]:
    """``a < b`` enforced: a crossed or empty pair becomes one bin wide around its midpoint."""
    if a < b:
        return a, b
    mid, half = (a + b) / 2, 0.5 / BINS
    lo, hi = max(0.0, mid - half), min(1.0, mid + half)
    if lo >= hi:
        lo, hi = (max(0.0, hi - 2 * half), hi) if hi >= 1.0 else (lo, lo + 2 * half)
    return lo, hi


def decode(edges: Sequence[Sequence[float]], point: str = "mean") -> dict[str, float]:
    """The reported box from the four edge distributions (``EDGES`` order)."""
    if len(edges) != len(EDGES):
        raise ValueError("a box needs four edge distributions")
    top, bottom, left, right = (edge_value(p, point) for p in edges)
    top, bottom = order_edges(top, bottom)
    left, right = order_edges(left, right)
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def iou(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    inter = (max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
             * max(0.0, min(a["right"], b["right"]) - max(a["left"], b["left"])))
    area = lambda x: max(0.0, x["bottom"] - x["top"]) * max(0.0, x["right"] - x["left"])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _r4_points(n: int) -> list[tuple[float, ...]]:
    """."""
    phi = 1.0
    for _ in range(64):
        phi = (1 + phi) ** (1 / 5)
    alphas = [(1 / phi) ** (d + 1) % 1 for d in range(4)]
    return [tuple((0.5 + alphas[d] * (i + 1)) % 1.0 for d in range(4)) for i in range(n)]


_POINTS = _r4_points(CONFIDENCE_SAMPLES)


def confidence(edges: Sequence[Sequence[float]], box: Mapping[str, float] | None = None) -> float:
    """Raw confidence: P(IoU >= 0.5) between a box drawn from the four edge distributions and the reported box.
    Deterministic: each draw is the first bin whose cumulative probability reaches a fixed low-discrepancy point."""
    import numpy as np

    box = box or decode(edges)
    p = np.asarray(edges, dtype=np.float64)
    cdf = np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1)
    points = np.asarray(_POINTS, dtype=np.float64)
    draws = np.empty_like(points)
    for d in range(4):
        draws[:, d] = (np.minimum(np.searchsorted(cdf[d], points[:, d], side="left"), BINS - 1) + 0.5) / BINS
    top, bottom, left, right = draws.T
    valid = (top < bottom) & (left < right)
    inter = (np.clip(np.minimum(bottom, box["bottom"]) - np.maximum(top, box["top"]), 0.0, None)
             * np.clip(np.minimum(right, box["right"]) - np.maximum(left, box["left"]), 0.0, None))
    area = np.clip(bottom - top, 0.0, None) * np.clip(right - left, 0.0, None)
    union = area + (box["bottom"] - box["top"]) * (box["right"] - box["left"]) - inter
    values = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
    return float(np.count_nonzero(valid & (values >= IOU_HIT))) / len(points)


def fit_calibration(points: Sequence[tuple[float, int]]) -> list[list[float]]:
    """Isotonic (pool-adjacent-violators) knots ``[[raw, hit rate], ...]`` of hit (IoU >= 0.5) on the raw confidence;
    fitted on a dev set, never a test set."""
    blocks: list[list[float]] = []  # [hits, count, first raw, last raw]
    for raw, hit in sorted(points):
        blocks.append([float(hit), 1.0, raw, raw])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            hits, count, first, _ = blocks[-2]
            last = blocks.pop()
            blocks[-1] = [hits + last[0], count + last[1], first, last[3]]
    knots = []
    for hits, count, first, last in blocks:
        knots.append([first, hits / count])
        if last != first:
            knots.append([last, hits / count])
    return knots


def calibrate(raw: float, knots: Sequence[Sequence[float]] | None) -> float:
    """The raw confidence through the knots, linearly interpolated (flat outside them); unchanged without knots."""
    if not knots:
        return raw
    if raw <= knots[0][0]:
        return knots[0][1]
    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:]):
        if raw <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (raw - x0) / (x1 - x0)
    return knots[-1][1]


def answer(edges: Sequence[Sequence[float]], knots: Sequence[Sequence[float]] | None = None,
           point: str = "mean") -> dict[str, Any]:
    """The reported answer of one box question: the box, its raw and calibrated confidence, the edge distributions."""
    box = decode(edges, point)
    raw = confidence(edges, box)
    return {"box": box, "confidence_raw": raw, "confidence": calibrate(raw, knots),
            "edges": {edge: list(p) for edge, p in zip(EDGES, edges)}}


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Mann-Whitney AUROC (ties count half); None without both classes."""
    pos = sum(1 for y in labels if y)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    ranked = sorted(zip(scores, labels))
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def ece(scores: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    if not scores:
        return float("nan")
    groups: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for s, y in zip(scores, labels):
        groups[min(bins - 1, int(s * bins))].append((s, y))
    return sum(len(g) / len(scores) * abs(sum(s for s, _ in g) / len(g) - sum(y for _, y in g) / len(g))
               for g in groups.values())


def result(item_id: str, family: str, answer_: Mapping[str, Any] | None, truth: Mapping[str, float]) -> dict[str, Any]:
    """One scored item. A missing answer (not read, over the cap) scores IoU 0, confidence 0, edge error 1."""
    if answer_ is None:
        return {"id": item_id, "family": family, "status": "missing", "iou": 0.0, "confidence": 0.0,
                "edge_error": 1.0}
    box = answer_["box"]
    return {"id": item_id, "family": family, "status": "ok", "box": box, "truth": dict(truth),
            "iou": iou(box, truth), "confidence": answer_["confidence"],
            "edge_error": sum(abs(box[e] - truth[e]) for e in EDGES) / 4}


def metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """."""
    ious = [r["iou"] for r in results]
    hits = [1 if v >= IOU_HIT else 0 for v in ious]
    conf = [r["confidence"] for r in results]
    n = max(1, len(results))
    by_family: dict[str, list[int]] = defaultdict(list)
    for r, h in zip(results, hits):
        by_family[r["family"]].append(h)
    return {"n": len(results), "acc_iou50": sum(hits) / n, "acc_iou75": sum(v >= 0.75 for v in ious) / n,
            "mean_iou": sum(ious) / n, "mean_edge_error": sum(r["edge_error"] for r in results) / n,
            "confidence_auroc": auroc(conf, hits), "confidence_ece": ece(conf, hits),
            "missing": sum(r["status"] != "ok" for r in results),
            "by_family_acc_iou50": {f: sum(v) / len(v) for f, v in sorted(by_family.items())}}
