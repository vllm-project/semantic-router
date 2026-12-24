"""The CLI's duration check must accept exactly the strings the Router loads.

`cli.durations.parse_duration` documents itself as Go's `time.ParseDuration`,
and every duration field it validates is read by the Router through that
function (src/semantic-router/pkg/config/provider_reliability.go,
validator_native_algorithm.go). The two disagree today: the CLI accepts
durations past `time.Duration`'s int64 nanosecond range, and refuses Go's
`μs` spelling of a microsecond.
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


def test_microsecond_spelled_with_greek_mu_is_accepted():
    # Go accepts both U+00B5 MICRO SIGN and U+03BC GREEK SMALL LETTER MU
    # before "s"; the Router therefore loads "1μs".
    assert parse_duration("1\u03bcs") * 10**9 == 1000


def test_boundary_values_agree_with_go():
    assert (
        parse_duration("9223372036.854775807s") * 10**9 == GO_MAX_DURATION_NANOSECONDS
    )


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


def test_validate_rejects_a_duration_go_cannot_load(tmp_path):
    # The Router refuses this value at load; the CLI must not call it valid.
    errors = _verdict(tmp_path, "10000000000s")
    assert any(
        "reliability" in message and "duration" in message for message in errors
    ), errors


def test_validate_accepts_a_duration_go_loads(tmp_path):
    # Go loads "1μs", so `vllm-sr serve` must not refuse the config.
    assert _verdict(tmp_path, "1\u03bcs") == []
