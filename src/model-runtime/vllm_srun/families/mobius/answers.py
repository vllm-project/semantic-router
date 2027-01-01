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
from collections.abc import Mapping, Sequence
from typing import Any

from ...errors import PackageError

# The question types the core answers.
CORE_TYPES = ("noul", "choice", "score")

# Option-count buckets of a calibrated temperature, as the release's engines name them.
BUCKETS = (("2", 2, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10+", 10, None))
Temperature = float | dict[str, float]


def _positive(name: str, value: Any) -> float:
    try:
        temperature = float(value)
    except (TypeError, ValueError):
        temperature = math.nan
    if not math.isfinite(temperature) or temperature <= 0:
        raise PackageError(f"decision_config.json's {name} must be a positive number")
    return temperature


def read_temperatures(configured: Any) -> dict[str, Temperature]:
    """``decision_config.json``'s ``temperature`` as the release's engines read it: absent (1), one
    number for every type, or ``{"default": t, "choice": x, "noul": x, "score": x}``, where a type
    left out takes ``default`` and each ``x`` is a number or option-count buckets
    ``{"2": t, "3-4": t, "5-9": t, "10+": t}`` (a bucket left out takes the buckets' own
    ``default``, else 1). Other keys, such as ``fitted_on``, are ignored."""
    if configured is None:
        return dict.fromkeys(CORE_TYPES, 1.0)
    if not isinstance(configured, Mapping):
        return dict.fromkeys(CORE_TYPES, _positive("temperature", configured))
    default = _positive("temperature.default", configured.get("default", 1.0))
    temperatures: dict[str, Temperature] = {}
    for kind in CORE_TYPES:
        value = configured.get(kind, default)
        if not isinstance(value, Mapping):
            temperatures[kind] = _positive(f"temperature.{kind}", value)
            continue
        unknown = sorted(set(value) - {name for name, _, _ in BUCKETS} - {"default"})
        if unknown:
            raise PackageError(
                f"decision_config.json's temperature.{kind} has unknown option-count buckets {unknown}"
            )
        temperatures[kind] = {
            name: _positive(f"temperature.{kind}.{name}", t)
            for name, t in value.items()
        }
    return temperatures


def option_bucket(options: int) -> str:
    """A question's option-count bucket; one option falls in the first (its probability is 1 at any temperature)."""
    for name, low, high in BUCKETS:
        if options >= low and (high is None or options <= high):
            return name
    return BUCKETS[0][0]


def temperature_of(
    temperatures: Mapping[str, Temperature], kind: str, options: int
) -> float:
    """The temperature for a question's type, or for its option-count bucket where the type has them."""
    value = temperatures[kind]
    if not isinstance(value, dict):
        return value
    return value.get(option_bucket(options), value.get("default", 1.0))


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
