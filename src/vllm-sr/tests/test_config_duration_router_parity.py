"""Cover Go-compatible int64 duration limits and microsecond units in the CLI.

`cli.durations.parse_duration` documents itself as Go's `time.ParseDuration`,
and every duration field it validates is read by the Router through that
function (src/semantic-router/pkg/config/provider_reliability.go,
validator_native_algorithm.go). These tests cover ASCII syntax, fractional
nanosecond conversion, the int64 range, and both microsecond spellings.
"""

import pytest
from cli.durations import parse_duration
from cli.parser import ConfigParseError, parse_user_config
from cli.validator import validate_user_config

# time.ParseDuration computes in int64 nanoseconds: the last valid value is
# 9223372036.854775807s (about 292 years). "10000000000s" is past it, and Go
# answers `time: invalid duration "10000000000s"`.
GO_MAX_DURATION_NANOSECONDS = 2**63 - 1


def test_duration_past_go_int64_range_is_rejected():
    with pytest.raises(ValueError):
        parse_duration("10000000000s")


@pytest.mark.parametrize("unit", ["\u00b5s", "\u03bcs"])
def test_microsecond_spellings_are_accepted(unit):
    # Go accepts both U+00B5 MICRO SIGN and U+03BC GREEK SMALL LETTER MU
    # before "s"; the Router therefore loads "1μs".
    assert parse_duration(f"1{unit}") * 10**9 == 1000


def test_boundary_values_agree_with_go():
    assert (
        parse_duration("9223372036.854775807s") * 10**9 == GO_MAX_DURATION_NANOSECONDS
    )
    with pytest.raises(ValueError, match=r"longer than a time\.Duration"):
        parse_duration("9223372036.854775808s")


CONFIG = """\
version: v0.5
listeners: []
providers:
  defaults:
    model: a
  models:
    - name: a
      reliability:
        retry_back_off_base: "{value}"
        retry_back_off_max: "{value}"
      backend_refs:
        - name: a-backend
          provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
    decisions:
      - name: panel
        priority: 10
        rules:
          operator: AND
          conditions: []
"""


def _verdict(tmp_path, value: str) -> list[str]:
    """What `vllm-sr serve` makes of a config whose only variable is a duration."""
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG.format(value=value))
    try:
        config = parse_user_config(str(path))
    except ConfigParseError as exc:
        return [str(exc)]
    return [error.message for error in validate_user_config(config, log_summary=False)]


@pytest.mark.parametrize(
    "value",
    ["10000000000s", "9223372036.854775808s", "\uff11ms", "0.5ns", "0.6ns0.6ns"],
)
def test_validate_rejects_a_duration_go_cannot_load(tmp_path, value):
    # The Router refuses this value at load; the CLI must not call it valid.
    errors = _verdict(tmp_path, value)
    assert any(
        "reliability" in message and "duration" in message for message in errors
    ), errors


@pytest.mark.parametrize(
    "value",
    [
        "1\u00b5s",
        "1\u03bcs",
        "9223372036.854775807s",
        "9223372036.8547758079s",
        "1.5ns",
        "1ms",
        "1.25ms",
        "+1us",
    ],
)
def test_validate_accepts_a_duration_go_loads(tmp_path, value):
    assert _verdict(tmp_path, value) == []


@pytest.mark.parametrize(
    ("value", "nanoseconds"),
    [
        ("0.5ns", 0),
        ("0.6ns0.6ns", 0),
        ("1.5ns", 1),
        ("1.9ns1.9ns", 2),
        ("0.3333333333h", 1199999999880),
        ("0.9999999999999999999ns", 1),
        ("0.12345678901234567890123456789s", 123456789),
        ("0.0000000019999999999s", 1),
        ("000000000000000000000000000001ns", 1),
        ("9223372036.8547758079s", GO_MAX_DURATION_NANOSECONDS),
    ],
)
def test_each_duration_part_is_truncated_to_nanoseconds(value, nanoseconds):
    assert parse_duration(value) * 10**9 == nanoseconds
