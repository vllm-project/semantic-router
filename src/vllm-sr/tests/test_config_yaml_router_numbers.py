"""The CLI reads plain numbers in typed fields as the Router's yaml.v2 does."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cli.config_yaml import safe_load_router_config  # noqa: E402
from cli.parser import ConfigParseError, parse_user_config  # noqa: E402


def _keyword_rule_config(rule_lines: str) -> str:
    return (
        "version: v0.5\n"
        "providers:\n"
        "  models:\n"
        "    - name: m\n"
        "      backend_refs:\n"
        "        - endpoint: 127.0.0.1:8000\n"
        "          provider: vllm\n"
        "recipes:\n"
        "  - name: default\n"
        "    signals:\n"
        "      keywords:\n"
        "        - name: rule\n"
        "          operator: OR\n" + rule_lines
    )


def _write(tmp_path: Path, text: str) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _rule(text: str) -> dict:
    return safe_load_router_config(text)["recipes"][0]["signals"]["keywords"][0]


def test_exponent_without_sign_is_a_number_like_router(tmp_path):
    # PyYAML reads 1e-1 as a string; yaml.v2 reads 0.1, and the Router loads it.
    text = _keyword_rule_config(
        "          method: bm25\n"
        '          keywords: ["code"]\n'
        "          bm25_threshold: 1e-1\n"
    )

    assert _rule(text)["bm25_threshold"] == 0.1
    parse_user_config(_write(tmp_path, text), log_summary=False)


def test_base60_integer_is_rejected_like_router(tmp_path):
    # PyYAML reads 1:22 as 82; yaml.v2 has no base 60, so the Router fails
    # with "cannot unmarshal !!str `1:22` into int".
    text = _keyword_rule_config(
        '          keywords: ["password"]\n'
        "          fuzzy_match: true\n"
        "          fuzzy_threshold: 1:22\n"
    )

    assert _rule(text)["fuzzy_threshold"] == "1:22"
    with pytest.raises(ConfigParseError):
        parse_user_config(_write(tmp_path, text), log_summary=False)


def test_boolean_field_reads_y_like_router():
    text = _keyword_rule_config(
        '          keywords: ["urgent"]\n          case_sensitive: y\n'
    )

    assert _rule(text)["case_sensitive"] is True


def test_string_fields_keep_pyyaml_reading():
    # Only number, integer and boolean fields are retyped here.
    text = _keyword_rule_config("          keywords: [y, n]\n")

    assert _rule(text)["keywords"] == ["y", "n"]


def test_field_that_also_accepts_a_string_is_left_alone():
    # The context plugin budget accepts an integer or "auto".
    data = safe_load_router_config(
        "recipes:\n"
        "  - name: default\n"
        "    decisions:\n"
        "      - name: d\n"
        "        plugins:\n"
        "          - type: context\n"
        "            configuration:\n"
        "              budget: {max_tokens: 1e3}\n"
    )

    plugin = data["recipes"][0]["decisions"][0]["plugins"][0]
    assert plugin["configuration"]["budget"]["max_tokens"] == "1e3"


def test_alias_shared_with_a_string_field_keeps_its_text():
    text = _keyword_rule_config(
        "          method: bm25\n"
        "          bm25_threshold: &t 1e-1\n"
        "          keywords: [*t]\n"
    )

    rule = _rule(text)
    assert rule["bm25_threshold"] == 0.1
    assert rule["keywords"] == ["1e-1"]
