"""The CLI warns about plain scalars in string fields that the Router retypes."""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
import yaml  # noqa: E402
from cli.config_yaml import (  # noqa: E402
    RetypedStringScalar,
    _collect_retyped_strings,
    safe_load_router_config,
)
from cli.parser import ConfigParseError, parse_user_config  # noqa: E402

KEYWORDS = "recipes.0.signals.keywords.0.keywords"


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


def _retyped(text: str) -> list[RetypedStringScalar]:
    found: list[RetypedStringScalar] = []
    safe_load_router_config(text, found)
    return found


def _parse(tmp_path: Path, text: str, caplog):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="cli.parser"):
        return parse_user_config(str(path), log_summary=False)


def test_plain_y_and_n_keywords_warn_with_path_and_router_value(tmp_path, caplog):
    config = _parse(
        tmp_path, _keyword_rule_config("          keywords: [y, n]\n"), caplog
    )

    # The config stays valid and the CLI keeps the written text.
    assert config.default_recipe.signals.keywords[0].keywords == ["y", "n"]
    assert (
        f'{KEYWORDS}.0: the Router reads plain y as "true"; quote it ("y") to keep the text'
        in caplog.text
    )
    assert (
        f'{KEYWORDS}.1: the Router reads plain n as "false"; quote it ("n") to keep the text'
        in caplog.text
    )


def test_quoted_y_and_n_keywords_do_not_warn(tmp_path, caplog):
    _parse(tmp_path, _keyword_rule_config("          keywords: [\"y\", 'n']\n"), caplog)

    assert "the Router reads plain" not in caplog.text


def test_other_retyped_spellings_report_the_router_text():
    found = _retyped(_keyword_rule_config("          keywords: [1e3, 0o17, -.5, N]\n"))

    assert found == [
        RetypedStringScalar(f"{KEYWORDS}.0", "1e3", "1000"),
        RetypedStringScalar(f"{KEYWORDS}.1", "0o17", "15"),
        RetypedStringScalar(f"{KEYWORDS}.2", "-.5", "-0.5"),
        RetypedStringScalar(f"{KEYWORDS}.3", "N", "false"),
    ]


def test_ordinary_words_and_non_string_fields_are_not_reported():
    found = _retyped(
        _keyword_rule_config(
            "          keywords: [urgent, yesterday, n2, 1:22]\n"
            "          case_sensitive: y\n"
        )
    )

    assert found == []


def test_values_the_cli_already_rejects_are_left_to_schema_validation():
    # PyYAML reads these as a bool, a float and an int, so schema validation
    # already rejects them in a string field; no warning is added.
    found = _retyped(_keyword_rule_config("          keywords: [yes, 1.10, 0x1F]\n"))

    assert found == []


def test_explicit_str_tag_on_a_word_yaml_v2_keeps_is_not_reported():
    # PyYAML reads plain yes as a bool, so a !!str tag on it must be written,
    # and yaml.v2 keeps an explicitly tagged string as text.
    found = _retyped(_keyword_rule_config("          keywords: [!!str yes]\n"))

    assert found == []


def test_untyped_field_is_not_reported():
    schema = {"type": "object", "properties": {"free": {}, "text": {"type": "string"}}}
    loader = yaml.SafeLoader("free: y\ntext: y\n")
    try:
        found: list[RetypedStringScalar] = []
        _collect_retyped_strings(
            loader.get_single_node(), (schema,), {}, loader, "", set(), found
        )
    finally:
        loader.dispose()

    assert [scalar.path for scalar in found] == ["text"]


def test_field_that_also_accepts_a_number_is_not_reported():
    # The context plugin budget takes an integer or "auto".
    found = _retyped(
        "recipes:\n"
        "  - name: default\n"
        "    decisions:\n"
        "      - name: d\n"
        "        plugins:\n"
        "          - type: context\n"
        "            configuration:\n"
        "              budget: {max_tokens: 1e3}\n"
    )

    assert found == []


def test_each_alias_path_into_a_string_field_is_reported():
    text = (
        _keyword_rule_config("          keywords: [&answer y]\n")
        + "        - name: second\n"
        "          operator: OR\n"
        "          keywords: [*answer]\n"
    )

    assert [scalar.path for scalar in _retyped(text)] == [
        f"{KEYWORDS}.0",
        "recipes.0.signals.keywords.1.keywords.0",
    ]


def test_token_count_alias_behavior_is_unchanged():
    # The anchored token count still reaches its string alias as yaml.v2's
    # rendering, and that alias is not reported: PyYAML reads 0123 as a number.
    text = (
        "version: v0.5\nrecipes:\n  - name: default\n    signals:\n      context:\n"
        "        - name: probe\n          min_tokens: &count 0123\n"
        "          max_tokens: 100M\n          description: *count\n"
    )
    found: list[RetypedStringScalar] = []
    data = safe_load_router_config(text, found)

    rule = data["recipes"][0]["signals"]["context"][0]
    assert (rule["min_tokens"], rule["description"]) == ("83", "83")
    assert found == []


def test_plain_token_counts_are_not_reported(tmp_path, caplog):
    # Context band token counts take yaml.v2's rendering on purpose: the Router
    # reads min_tokens: 0o17 as 15, a valid count, while a quoted "0o17" is not
    # a valid count. Suggesting quotes here would break a working config.
    text = (
        "version: v0.5\n"
        "listeners:\n"
        "  - {name: http-8899, address: 0.0.0.0, port: 8899}\n"
        "providers:\n"
        "  defaults: {model: demo-model}\n"
        "  models:\n"
        "    - name: demo-model\n"
        "      backend_refs: [{endpoint: 127.0.0.1:8000}]\n"
        "recipes:\n"
        "  - name: default\n"
        "    signals:\n"
        "      context:\n"
        "        - name: probe\n"
        "          min_tokens: 0o17\n"
        "          max_tokens: 1e3\n"
        "    decisions:\n"
        "      - name: default-route\n"
        "        description: fallback\n"
        "        priority: 100\n"
        "        rules: {operator: AND, conditions: []}\n"
        "        modelRefs: [{model: demo-model}]\n"
    )
    config = _parse(tmp_path, text, caplog)

    band = config.default_recipe.signals.context[0]
    assert (band.min_tokens, band.max_tokens) == ("15", "1000")
    assert "the Router reads plain" not in caplog.text


def test_removed_listener_key_is_rejected_without_the_value(tmp_path, caplog):
    text = (
        "version: v0.5\n"
        "listeners:\n"
        "  - name: http\n"
        "    address: 0.0.0.0\n"
        "    port: 8888\n"
        "    api_keys: [1e3]\n"
    )
    with pytest.raises(
        ConfigParseError, match=r"listeners\[0\].api_keys is removed"
    ) as exc:
        _parse(tmp_path, text, caplog)
    for secret in ("1e3", "1000"):
        assert secret not in str(exc.value) and secret not in caplog.text


def test_credential_fields_warn_without_the_value(tmp_path, caplog):
    text = (
        "version: v0.5\n"
        "providers:\n"
        "  models:\n"
        "    - name: m\n"
        "      backend_refs:\n"
        "        - endpoint: 127.0.0.1:8000\n"
        "          provider: vllm\n"
        "          api_key: 12e5\n"
        "          headers: {X-Auth: 0o17}\n"
        "recipes:\n"
        "  - name: default\n"
        "    signals:\n"
        "      keywords:\n"
        "        - name: rule\n"
        "          operator: OR\n"
        "          keywords: [y]\n"
    )
    _parse(tmp_path, text, caplog)

    backend = "providers.models.0.backend_refs.0"
    for path in (
        f"{backend}.api_key",
        f"{backend}.headers.X-Auth",
    ):
        assert (
            f"{path}: the Router reads this plain value as a different text; "
            "quote it to keep the text" in caplog.text
        )
    for secret in ("12e5", "1.2e+06", "0o17", "15"):
        assert secret not in caplog.text
    # A field that is not a credential still shows its value.
    assert f'{KEYWORDS}.0: the Router reads plain y as "true"' in caplog.text
