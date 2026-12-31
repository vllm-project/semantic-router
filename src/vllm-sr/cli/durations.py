"""Router config durations: Go syntax in, Envoy's protobuf syntax out."""

import re
from decimal import Decimal

_UNIT_NANOSECONDS = {
    "ns": 1,
    "us": 1_000,
    "µs": 1_000,
    "μs": 1_000,
    "ms": 1_000_000,
    "s": 1_000_000_000,
    "m": 60_000_000_000,
    "h": 3_600_000_000_000,
}
_PART = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(ns|us|µs|μs|ms|s|m|h)")
# A duration is held in an int64 number of nanoseconds, as Go does.
_MAX_NANOSECONDS = 2**63 - 1


def _fraction_nanoseconds(digits: str, unit: int) -> int:
    """Match Go's bounded fractional scanner and float64 conversion."""
    fraction, scale = 0, 1.0
    for digit in digits:
        if fraction > _MAX_NANOSECONDS // 10:
            break
        next_fraction = fraction * 10 + int(digit)
        if next_fraction > 2**63:
            break
        fraction = next_fraction
        scale *= 10
    return int(float(fraction) * (float(unit) / scale))


def parse_duration(value: str) -> Decimal:
    """Parse a Go duration such as ``30s``, ``250ms`` or ``1m30s`` into seconds.

    Like Go's time.ParseDuration, accept a bare ``0`` and a single leading
    ``+`` on the whole duration. Router timeouts cannot be negative.
    """

    text = value.strip().removeprefix("+")
    if text == "0":
        return Decimal(0)
    position, total = 0, 0
    while position < len(text):
        match = _PART.match(text, position)
        if match is None:
            raise ValueError(
                f"invalid duration {value!r}; use a value such as 30s or 250ms"
            )
        unit = _UNIT_NANOSECONDS[match.group(2)]
        whole, _, fraction = match.group(1).partition(".")
        whole = whole.lstrip("0")
        if len(whole) > len(str(_MAX_NANOSECONDS)):
            raise ValueError(
                f"invalid duration {value!r}; longer than a time.Duration can hold"
            )
        total += int(whole or "0") * unit + _fraction_nanoseconds(fraction, unit)
        if total > _MAX_NANOSECONDS:
            raise ValueError(
                f"invalid duration {value!r}; longer than a time.Duration can hold"
            )
        position = match.end()
    if position == 0:
        raise ValueError(
            f"invalid duration {value!r}; use a value such as 30s or 250ms"
        )
    return Decimal(total).scaleb(-9)


def envoy_duration(value: str) -> str:
    """Render a Go duration in the seconds form Envoy's config requires."""

    seconds = parse_duration(value)
    rendered = format(seconds.normalize(), "f")
    return f"{rendered}s"
