"""Entrypoint key names cross authoring tools without materializing secrets."""

import pytest
import yaml
from cli.commands.runtime_support import (
    append_passthrough_env_vars,
    sensitive_env_names,
)
from cli.main import main
from cli.models import Entrypoint, UserConfig
from cli.parser import parse_user_config
from click.testing import CliRunner
from pydantic import ValidationError


def _entrypoint(names):
    return {
        "model_names": ["fast"],
        "recipe": "default",
        "client_auth": {"type": "bearer_api_key", "api_key_envs": names},
    }


@pytest.mark.parametrize("model", [Entrypoint, UserConfig])
def test_client_auth_validation_hides_invalid_input(model):
    marker = "invalid-key-fixture"
    source = _entrypoint([marker])
    if model is UserConfig:
        source = {"version": "v0.5", "entrypoints": [source]}

    with pytest.raises(ValidationError, match=r"client_auth\.api_key_envs") as error:
        model.model_validate(source, extra="allow")

    assert marker not in str(error.value)
    assert "input_value" not in str(error.value)


@pytest.mark.parametrize("names", [("FAST_CURRENT",), {"FAST_CURRENT"}])
def test_client_auth_requires_a_list_of_env_names(names):
    source = {"version": "v0.5", "entrypoints": [_entrypoint(names)]}
    with pytest.raises(ValidationError, match=r"client_auth\.api_key_envs"):
        UserConfig.model_validate(source, extra="allow")


@pytest.mark.parametrize(
    "auth",
    [
        "pasted-key-fixture",
        ["pasted-key-fixture"],
        {"type": "bearer_api_key", "api_key_envs": "pasted-key-fixture"},
        {"type": "bearer_api_key", "api_key_envs": ["FAST", ["pasted-key-fixture"]]},
        {"type": "bearer_api_key", "api_key_envs": ["pasted-key-fixture"] * 2},
        {"type": "pasted-key-fixture", "api_key_envs": ["FAST"]},
    ],
)
def test_config_validate_hides_malformed_client_auth(tmp_path, caplog, auth):
    entry = {**_entrypoint(["FAST"]), "client_auth": auth}
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({"version": "v0.5", "entrypoints": [entry]}), encoding="utf-8"
    )
    result = CliRunner().invoke(main, ["config", "validate", "--config", str(path)])
    assert result.exit_code == 1
    assert "pasted-key-fixture" not in result.output
    assert "pasted-key-fixture" not in caplog.text
    assert "entrypoints[0].client_auth" in result.output


def test_typed_config_preserves_entrypoint_key_names_before_activation(
    tmp_path, monkeypatch, caplog
):
    name = "FAST_CURRENT"
    secret = "entrypoint-key-fixture"
    monkeypatch.setenv(name, secret)
    source = {
        "version": "v0.5",
        "entrypoints": [
            _entrypoint([name, "FAST_NEXT"]),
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

    parsed = parse_user_config(str(path))
    assert parsed.model_dump(exclude_none=True)["entrypoints"] == source["entrypoints"]
    assert secret not in caplog.text
