"""Entrypoint key names cross authoring tools without materializing secrets."""

import pytest
import yaml
from cli.commands.runtime_support import (
    append_passthrough_env_vars,
    sensitive_env_names,
)
from cli.models import UserConfig
from cli.parser import ConfigParseError, parse_user_config


def test_typed_config_preserves_entrypoint_key_names_before_activation(
    tmp_path, monkeypatch, caplog
):
    name = "FAST_CURRENT"
    secret = "entrypoint-key-fixture"
    monkeypatch.setenv(name, secret)
    source = {
        "version": "v0.5",
        "entrypoints": [
            {
                "model_names": ["fast"],
                "recipe": "default",
                "client_auth": {
                    "type": "bearer_api_key",
                    "api_key_envs": [name, "FAST_NEXT"],
                },
            },
            {"model_names": ["public"], "recipe": "default"},
        ],
    }
    config = UserConfig.model_validate(source)
    serialized = config.model_dump(exclude_none=True)
    assert serialized["entrypoints"] == source["entrypoints"]
    assert secret not in yaml.safe_dump(serialized)

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    assert {name, "FAST_NEXT"} <= sensitive_env_names(path)
    runtime_env: dict[str, str] = {}
    append_passthrough_env_vars(runtime_env, path)
    assert runtime_env[name] == secret
    assert secret not in caplog.text

    with pytest.raises(ConfigParseError, match="client_auth") as error:
        parse_user_config(str(path))
    assert secret not in str(error.value)
