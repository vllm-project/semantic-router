"""Regression coverage for the shared validate/Envoy backend seam."""

import re
import sys
from pathlib import Path

import pytest
import yaml

CLI_ROOT = Path(__file__).resolve().parents[1]
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from cli.config_generator import generate_envoy_config_from_user_config  # noqa: E402
from cli.parser import parse_user_config  # noqa: E402


@pytest.mark.parametrize(
    ("backend_refs", "expected_error"),
    (
        (
            """
        - provider: vllm
          endpoint: http://query.example.test/v1?region=west
""",
            "query parameters are not supported by Envoy routing",
        ),
        (
            """
        - provider: vllm
          endpoint: local.example:65536/v1
""",
            "expected 1..65535",
        ),
        (
            """
        - name: replica
          provider: vllm
          endpoint: local-a.example:8000/v1
        - name: replica
          provider: vllm
          endpoint: local-b.example:8000/v1
""",
            "name 'replica' is duplicated",
        ),
    ),
)
def test_envoy_generation_rejects_invalid_backend_group_at_shared_seam(
    tmp_path, backend_refs, expected_error
):
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "envoy.yaml"
    config_path.write_text(
        f"""
version: v0.5
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      api_format: openai
      backend_refs:
{backend_refs}
recipes:
  - name: default
"""
    )

    config = parse_user_config(str(config_path), log_summary=False)
    with pytest.raises(ValueError, match=re.escape(expected_error)):
        generate_envoy_config_from_user_config(
            config,
            str(output_path),
            log_summary=False,
        )


def _render_default_route(tmp_path, backend_refs):
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "envoy.yaml"
    config_path.write_text(
        f"""
version: v0.5
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      api_format: openai
      backend_refs:
{backend_refs}
recipes:
  - name: default
"""
    )
    config = parse_user_config(str(config_path), log_summary=False)
    generate_envoy_config_from_user_config(
        config,
        str(output_path),
        log_summary=False,
    )
    rendered = yaml.safe_load(output_path.read_text())
    for listener in rendered["static_resources"]["listeners"]:
        for chain in listener["filter_chains"]:
            for http_filter in chain["filters"]:
                manager = http_filter["typed_config"]
                for virtual_host in manager["route_config"]["virtual_hosts"]:
                    for route in virtual_host["routes"]:
                        if route["match"] == {"prefix": "/"}:
                            return route["route"]
    raise AssertionError("default route not rendered")


@pytest.mark.parametrize(
    ("endpoint", "expected_substitution"),
    (
        ("local.example:8000/v1/", "/v1\\1"),
        ("local.example:8000/compatible-mode/v1/", "/compatible-mode/v1\\1"),
        ("local.example:8000/", None),
    ),
)
def test_host_port_endpoint_trailing_slash_matches_url_form(
    tmp_path, endpoint, expected_substitution
):
    route = _render_default_route(
        tmp_path,
        f"""
        - provider: vllm
          endpoint: {endpoint}
""",
    )
    if expected_substitution is None:
        assert "regex_rewrite" not in route
    else:
        assert route["regex_rewrite"]["substitution"] == expected_substitution


def test_host_port_and_url_endpoints_with_trailing_slash_share_one_pool(tmp_path):
    route = _render_default_route(
        tmp_path,
        """
        - name: a
          provider: vllm
          endpoint: http://local-a.example:8000/v1
        - name: b
          provider: vllm
          endpoint: local-b.example:8000/v1/
""",
    )
    assert route["regex_rewrite"]["substitution"] == "/v1\\1"
