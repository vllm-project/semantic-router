"""Runtime state and the golden check that gates readiness."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

STATES = ("starting", "loading", "warming", "ready", "degraded", "failed")
GPU_TOLERANCE = 0.02
# CPU kernels round differently across instruction sets (AVX2, AVX-512, NEON).
CPU_TOLERANCE = 1e-3


@dataclass
class GoldenResult:
    status: str = "pending"
    checked: int = 0
    matched: int = 0
    reference: str | None = None
    detail: str | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checked": self.checked,
            "matched": self.matched,
            "reference": self.reference,
        }


@dataclass
class Health:
    state: str = "starting"
    reason: str | None = None
    golden: GoldenResult = field(default_factory=GoldenResult)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set(self, state: str, reason: str | None = None) -> None:
        self.exchange(state, reason)

    def exchange(self, state: str, reason: str | None = None) -> tuple[str, str | None]:
        """Set the state; the state and reason it replaced."""
        if state not in STATES:
            raise ValueError(f"unknown runtime state {state!r}")
        with self._lock:
            replaced = self.state, self.reason
            self.state = state
            self.reason = reason
        return replaced

    def set_if(
        self, expected: tuple[str, str | None], state: str, reason: str | None = None
    ) -> bool:
        """Set the state only while it is still ``expected`` (state, reason); whether it did."""
        if state not in STATES:
            raise ValueError(f"unknown runtime state {state!r}")
        with self._lock:
            if (self.state, self.reason) != expected:
                return False
            self.state = state
            self.reason = reason
        return True

    @property
    def ready(self) -> bool:
        return self.state == "ready"


def flatten(surface: str, response: dict[str, Any]) -> dict[str, float]:
    """Comparable numbers of a classify, embeddings or rerank response, by stable key."""
    values: dict[str, float] = {}
    if surface == "classify":
        for result in response.get("results", []):
            index = result.get("index")
            for name in ("probabilities", "scores"):
                for position, value in enumerate(result.get(name) or []):
                    values[f"{index}.{name}.{position}"] = float(value)
            for position, span in enumerate(result.get("spans") or []):
                key = f"{index}.span.{position}.{span['label']}.{span['start']}.{span['end']}"
                values[key] = float(span["probability"])
    elif surface == "embeddings":
        for item in response.get("data", []):
            for position, value in enumerate(item.get("embedding") or []):
                values[f"{item['index']}.{position}"] = float(value)
    elif surface == "rerank":
        for result in response.get("results", []):
            values[f"{result['index']}.logit"] = float(result["logit"])
    return values


def compare_numbers(
    values: dict[str, Any], reference: dict[str, Any], tolerance: float
) -> tuple[int, int] | None:
    """(checked, matched) of golden numbers against a reference; None when there are none or one is not finite.

    Every reference value is checked; a key set that differs from the
    reference's fails at least one.
    """
    if not values or not all(math.isfinite(value) for value in values.values()):
        return None
    if not reference:
        return 0, 0
    checked = len(reference)
    matched = sum(
        key in values and abs(values[key] - float(value)) <= tolerance
        for key, value in reference.items()
    )
    if set(values) != set(reference):
        matched = min(matched, checked - 1)
    return checked, matched


def drift(a: Any, b: Any) -> float | None:
    """Largest abs diff between matching float leaves of two golden values, or None when their shapes differ or a value is not finite.

    The run-to-run stability check for the npu device class: golden values of a
    decisions response nest answers per question, so the comparison walks the
    structure instead of assuming a flat number map. A non-finite leaf (a NaN
    or infinite probability) fails the check instead of slipping through the
    comparison.
    """
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return None
        diffs = [drift(a[key], b[key]) for key in a]
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return None
        diffs = [drift(x, y) for x, y in zip(a, b, strict=True)]
    elif isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a is b else None
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        diff = abs(float(a) - float(b))
        return diff if math.isfinite(diff) else None
    else:
        return 0.0 if a == b else None
    numbers: list[float] = []
    for leaf in diffs:
        if leaf is None:
            return None
        numbers.append(leaf)
    return max(numbers, default=0.0)


def qualified(key: str, dtype: str = "auto") -> str:
    """The key of a device-class or hardware reference recorded at ``--dtype dtype``.

    References recorded at ``auto`` keep the plain key; those recorded at
    another dtype carry it (``cpu@bfloat16``), and only a model served at
    that dtype is checked against them.
    """
    return key if dtype == "auto" else f"{key}@{dtype}"


def recorded_at(goldens: list[dict[str, Any]], dtype: str) -> frozenset[str]:
    """The hardware keys every golden request has a reference for at ``--dtype dtype`` (not ``auto``).

    Device-class keys (``cpu@bfloat16``) don't count: they are fallbacks, not
    a record on one class of hardware. Empty without golden requests.
    """
    suffix = qualified("", dtype)
    keys: frozenset[str] | None = None
    for golden in goldens:
        recorded = frozenset(
            key.removesuffix(suffix)
            for key in golden.get("expected") or {}
            if key.endswith(suffix) and ":" in key
        )
        keys = recorded if keys is None else keys & recorded
    return keys or frozenset()


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Every leaf of a golden value under its dotted path."""
    if isinstance(value, dict):
        entries: Iterable[tuple[Any, Any]] = value.items()
    elif isinstance(value, list):
        entries = enumerate(value)
    else:
        yield path, value
        return
    for key, entry in entries:
        yield from _leaves(entry, f"{path}.{key}" if path else str(key))


def moved(first: Any, second: Any) -> str:
    """How two runs of one golden request differ: how many values moved, and the one that moved most."""
    a, b = dict(_leaves(first)), dict(_leaves(second))
    differ = [key for key in a if key in b and a[key] != b[key]]
    if a.keys() != b.keys() or not differ:
        return "the two runs answer with different fields"

    def distance(key: str) -> float:
        gap = drift(a[key], b[key])
        return math.inf if gap is None else gap

    most = max(differ, key=distance)
    return f"{len(differ)} of {len(a)} values moved, the most at {most}, {a[most]!r} then {b[most]!r}"


def golden_check(
    run: Callable[[str, dict[str, Any]], dict[str, Any]],
    compare: Callable[
        [str, dict[str, Any], dict[str, Any], float], tuple[int, int] | None
    ],
    goldens: list[dict[str, Any]],
    device_class: str,
    reference_key: str | Sequence[str] | None = None,
    dtype: str = "auto",
) -> GoldenResult:
    """Run each golden request twice; require determinism, well-formed answers and the reference when known.

    A golden is ``{surface, body, expected}``. ``run(surface, body)`` returns
    the response's comparable values (``LoadedModel.golden_values``) and
    ``compare(surface, values, reference, tolerance)`` checks them against the
    reference recorded for this device class (``LoadedModel.golden_compare``).
    Prefer the first of ``reference_key`` (one key, or several, most
    specific first) recorded, otherwise the device-class reference, all as
    recorded at the ``dtype`` the model runs (``qualified``).
    The device class still selects the tolerance: ``CPU_TOLERANCE`` on CPUs
    and ``GPU_TOLERANCE`` on GPUs. Never try another reference after a mismatch.
    Both runs are validated against the reference; on classes other than NPU,
    the second equals the first bitwise so checking once avoids double counts.
    """
    result = GoldenResult(status="unverified")
    keys = (reference_key,) if isinstance(reference_key, str) else reference_key or ()
    tolerance = CPU_TOLERANCE if device_class == "cpu" else GPU_TOLERANCE
    for golden in goldens:
        surface, body = golden["surface"], golden["body"]
        first = run(surface, body)
        second = run(surface, body)
        if device_class == "npu":
            # NPU GDN decoders drift across runs when the host carries
            # third-party NPU traffic (record: npu-parity-ascend910b1); the
            # run-to-run check compares within the tolerance instead of bitwise.
            unstable = drift(first, second)
            if unstable is None or unstable > tolerance:
                return GoldenResult(
                    status="failed",
                    detail=f"golden answers are not deterministic within tolerance: {moved(first, second)}",
                )
        elif first != second:
            where = f" ({keys[0]})" if keys else ""
            return GoldenResult(
                status="failed",
                detail=f"golden answers are not deterministic{where}: {moved(first, second)}",
            )
        expected = golden.get("expected") or {}
        selected = next(
            (
                qualified(key, dtype)
                for key in keys
                if qualified(key, dtype) in expected
            ),
            qualified(device_class, dtype),
        )
        reference = expected.get(selected)
        # The npu class's two runs drift independently, so both are checked
        # against the reference; on the other classes the second run equals
        # the first bitwise and checking it again would only double the
        # counts.
        runs = (first, second) if device_class == "npu" else (first,)
        for values in runs:
            counts = compare(surface, values, reference or {}, tolerance)
            if counts is None:
                return GoldenResult(
                    status="failed", detail="golden answers are malformed"
                )
            if not reference:
                continue
            checked, matched = counts
            result.checked += checked
            result.matched += matched
            result.reference = selected
            if matched != checked:
                return GoldenResult(
                    status="failed",
                    checked=result.checked,
                    matched=result.matched,
                    reference=selected,
                    detail="golden answers differ from the reference",
                )
    if result.reference is not None:
        result.status = "matched"
    return result
