"""Listener keys must never be silently discarded."""

import sys
from pathlib import Path

import pytest

CLI_ROOT = Path(__file__).resolve().parents[1]
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from cli.parser import ConfigParseError, parse_user_config  # noqa: E402


def _document(keys):
    return f"""version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    {keys}
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
"""


def _parse(tmp_path, document):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(document)
    return parse_user_config(str(config_path), log_summary=False)


@pytest.mark.parametrize("field", ["api_keys", "api_key_files"])
@pytest.mark.parametrize("value", ["[]", "null", "[legacy-canary]"])
def test_reject_listener_credentials(tmp_path, field, value):
    with pytest.raises(ConfigParseError, match="client_auth") as error:
        _parse(tmp_path, _document(f"{field}: {value}"))
    assert "legacy-canary" not in str(error.value)
