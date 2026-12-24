"""MOBIUS core answers in System One's standard shapes (spec ``mobius/1.0`` section 5).

A question's probabilities are the softmax of its codes' readout logits (codes
past its option count masked), tempered by the package's temperature for its
type (``p ** (1 / t)`` renormalised, the identity at 1). Confidence follows
System One's published statistics: Choice ``(p_max - 1/n) / (1 - 1/n)`` (1 for
one option), Score ``max(0, 1 - sum_i p_i |i - m| / MAD_unif)`` with ``m`` the
most likely level and ``MAD_unif = sum_i |i - (n - 1) / 2| / n``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def tempered(probabilities: Sequence[float], temperature: float) -> list[float]:
    """``softmax(log p / t)``: the probabilities at temperature ``t``; exact at 1."""
    if temperature == 1.0:
        return [float(p) for p in probabilities]
    logs = [math.log(p) / temperature if p > 0 else -math.inf for p in probabilities]
    top = max(logs)
    weights = [math.exp(x - top) if x != -math.inf else 0.0 for x in logs]
    total = math.fsum(weights)
    return [w / total for w in weights]


def most_likely(probabilities: Sequence[float]) -> int:
    """The index of the largest probability, the first on a tie."""
    return max(range(len(probabilities)), key=lambda i: (probabilities[i], -i))


def choice_confidence(probabilities: Sequence[float]) -> float:
    n = len(probabilities)
    if n == 1:
        return 1.0
    return min(1.0, max(0.0, (max(probabilities) - 1.0 / n) / (1.0 - 1.0 / n)))


def score_confidence(probabilities: Sequence[float]) -> float:
    n = len(probabilities)
    if n == 1:
        return 1.0
    m = most_likely(probabilities)
    spread = math.fsum(abs(i - (n - 1) / 2) for i in range(n)) / n
    deviation = math.fsum(p * abs(i - m) for i, p in enumerate(probabilities))
    return min(1.0, max(0.0, 1.0 - deviation / spread))


def answer(
    kind: str,
    keys: Sequence[str],
    legend: Sequence[Any],
    probabilities: Sequence[float],
) -> dict[str, Any]:
    """The standard answer of one core question from its option probabilities (in key order)."""
    p = [float(x) for x in probabilities]
    if kind == "noul":
        return {"type": "noul", "noul": p[1]}
    if kind == "choice":
        return {
            "type": "choice",
            "choice": keys[most_likely(p)],
            "confidence": choice_confidence(p),
            "probabilities": dict(zip(keys, p, strict=False)),
        }
    if kind == "score":
        return {
            "type": "score",
            "score": math.fsum(i * x for i, x in enumerate(p)),
            "confidence": score_confidence(p),
            "legend": {str(i): level for i, level in enumerate(legend)},
            "probabilities": {str(i): x for i, x in enumerate(p)},
        }
    raise ValueError(f"no core answer for a {kind} question")
