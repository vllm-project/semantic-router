"""Tests for ``vllm-sr request chat`` and its HTTP helpers."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests
import yaml
from click.testing import CliRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

chat_client = importlib.import_module("cli.chat_client")
chat_command = importlib.import_module("cli.commands.chat")
main = importlib.import_module("cli.main").main


def _patch_stack_layout(monkeypatch: pytest.MonkeyPatch, port_offset: int) -> None:
    class _Layout:
        pass

    _layout = _Layout()
    _layout.port_offset = port_offset

    def _fake_resolve():
        return _layout

    monkeypatch.setattr(chat_client, "resolve_runtime_stack", _fake_resolve)


def test_resolve_chat_base_url_k8s_not_supported():
    with pytest.raises(ValueError, match="Non-Docker"):
        chat_client.resolve_chat_base_url(config_path="config.yaml", target="k8s")


def test_resolve_chat_base_url_explicit_url_overrides_target():
    assert (
        chat_client.resolve_chat_base_url(
            config_path="missing.yaml",
            target="k8s",
            base_url="https://router.example.test/",
        )
        == "https://router.example.test"
    )


def test_resolve_listener_host_port_with_offset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    _patch_stack_layout(monkeypatch, 10)
    host, port = chat_client.resolve_listener_host_port(str(cfg))
    assert host == "localhost"
    assert port == 8899 + 10


_PLAIN_LISTENER = {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
_TLS_LISTENER = {
    "name": "https-local",
    "address": "127.0.0.1",
    "port": 19881,
    "tls": {"cert_file": "certs/tls.crt", "key_file": "certs/tls.key"},
}


def _write_listeners(tmp_path: Path, listeners: list[dict]) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump({"version": "v0.5", "listeners": listeners}, sort_keys=False),
        encoding="utf-8",
    )
    return cfg


@pytest.mark.parametrize(
    ("listeners", "expected"),
    [
        ([_PLAIN_LISTENER], "http://localhost:8909"),
        ([_TLS_LISTENER], "https://localhost:19891"),
        ([_TLS_LISTENER, _PLAIN_LISTENER], "https://localhost:19891"),
        ([_PLAIN_LISTENER, _TLS_LISTENER], "http://localhost:8909"),
    ],
    ids=["plain", "tls-only", "tls-first", "plain-first"],
)
def test_resolve_chat_base_url_follows_the_first_listeners_tls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    listeners: list[dict],
    expected: str,
):
    cfg = _write_listeners(tmp_path, listeners)
    _patch_stack_layout(monkeypatch, 10)

    assert (
        chat_client.resolve_chat_base_url(config_path=str(cfg), target=None) == expected
    )


def test_build_chat_payload_and_extract():
    payload = chat_client.build_chat_payload(
        model="vllm-sr/auto",
        user_text="hi",
        system_text="be brief",
        temperature=0.2,
    )
    assert payload["model"] == "vllm-sr/auto"
    assert payload["temperature"] == 0.2
    assert len(payload["messages"]) == 2
    assert payload["messages"][0]["role"] == "system"

    text = chat_client.extract_assistant_text(
        {"choices": [{"message": {"content": "hello there"}}]}
    )
    assert text == "hello there"


def test_extract_assistant_text_api_error():
    with pytest.raises(ValueError, match="API error"):
        chat_client.extract_assistant_text(
            {"error": {"message": "bad request", "type": "invalid"}}
        )


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "http://localhost:8899",
            "http://localhost:8899/v1/chat/completions",
        ),
        (
            "http://localhost:8899/v1/",
            "http://localhost:8899/v1/chat/completions",
        ),
        (
            "https://router.example.test/prefix/v1",
            "https://router.example.test/prefix/v1/chat/completions",
        ),
        (
            "https://router.example.test/v1/chat/completions",
            "https://router.example.test/v1/chat/completions",
        ),
    ],
)
def test_chat_completions_url(base_url: str, expected: str):
    assert chat_client.chat_completions_url(base_url) == expected


def test_cli_chat_help_uses_namespaced_auto_model():
    result = CliRunner().invoke(main, ["request", "chat", "--help"])

    assert result.exit_code == 0
    assert "vllm-sr/auto" in result.output
    assert "MoM" not in result.output
    assert "--api-key-env NAME" in result.output


def test_cli_chat_invokes_post(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    _patch_stack_layout(monkeypatch, 0)

    monkeypatch.setattr(chat_command.ContainerBackend, "is_running", lambda self: True)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "assistant says hi"}}]
    }
    mock_post = MagicMock(return_value=mock_resp)
    monkeypatch.setattr(chat_command.requests, "post", mock_post)

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["request", "chat", "hello", "--config", str(cfg)],
    )

    assert result.exit_code == 0
    assert result.output.strip() == "assistant says hi"
    mock_post.assert_called_once()
    call_kw = mock_post.call_args.kwargs
    assert "Authorization" not in call_kw["headers"]
    assert call_kw["auth"] is None
    assert "json" in call_kw
    assert call_kw["json"]["model"] == "vllm-sr/auto"
    assert call_kw["json"]["messages"][-1]["content"] == "hello"


def test_cli_chat_reaches_a_tls_listener_over_https(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cfg = _write_listeners(tmp_path, [_TLS_LISTENER])
    _patch_stack_layout(monkeypatch, 0)
    monkeypatch.setattr(chat_command.ContainerBackend, "is_running", lambda self: True)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"choices": [{"message": {"content": "over tls"}}]}
    mock_post = MagicMock(return_value=mock_resp)
    monkeypatch.setattr(chat_command.requests, "post", mock_post)

    result = CliRunner().invoke(
        main, ["request", "chat", "hello", "--config", str(cfg)]
    )

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "over tls"
    assert mock_post.call_args.args[0] == (
        "https://localhost:19881/v1/chat/completions"
    )
    # The certificate is still verified: requests' default is left in place.
    assert "verify" not in mock_post.call_args.kwargs


def test_cli_chat_base_url_skips_local_container_check(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(chat_command.ContainerBackend, "is_running", lambda self: False)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "remote response"}}]
    }
    mock_post = MagicMock(return_value=mock_resp)
    monkeypatch.setattr(chat_command.requests, "post", mock_post)

    result = CliRunner().invoke(
        main,
        [
            "request",
            "chat",
            "hello",
            "--base-url",
            "https://router.example.test/",
        ],
    )

    assert result.exit_code == 0
    assert result.output.strip() == "remote response"
    assert mock_post.call_args.args[0] == (
        "https://router.example.test/v1/chat/completions"
    )


def test_cli_chat_sends_explicit_listener_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VSR_GATEWAY_KEY", "  fixture-gateway-key\n")
    mock_response = MagicMock(status_code=200)
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "authenticated response"}}]
    }
    send = MagicMock(return_value=mock_response)
    netrc_auth = MagicMock(return_value=("fixture-user", "fixture-password"))
    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr(requests.sessions, "get_netrc_auth", netrc_auth)

    result = CliRunner().invoke(
        main,
        [
            "request",
            "chat",
            "--base-url",
            "https://router.example.test/v1",
            "--api-key-env",
            "VSR_GATEWAY_KEY",
            "hello",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "authenticated response"
    send.assert_called_once()
    netrc_auth.assert_not_called()
    request = send.call_args.args[0]
    assert request.headers["Authorization"] == "Bearer fixture-gateway-key"


@pytest.mark.parametrize(
    ("value", "expected_message"),
    [
        (None, "must contain an entrypoint API key"),
        ("  ", "must contain an entrypoint API key"),
        ("first-part\nsecond-part", "must contain a single-line API key"),
    ],
)
def test_cli_chat_rejects_invalid_api_key_before_sending(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected_message: str
):
    if value is None:
        monkeypatch.delenv("VSR_GATEWAY_KEY", raising=False)
    else:
        monkeypatch.setenv("VSR_GATEWAY_KEY", value)
    post = MagicMock()
    monkeypatch.setattr(chat_command.requests, "post", post)

    result = CliRunner().invoke(
        main,
        ["request", "chat", "--api-key-env", "VSR_GATEWAY_KEY", "hello"],
    )

    assert result.exit_code == 2, result.output
    assert "--api-key-env" in result.stderr
    assert "VSR_GATEWAY_KEY" in result.stderr
    assert expected_message in result.stderr
    assert "first-part" not in result.stderr
    post.assert_not_called()


def test_cli_chat_json_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    _patch_stack_layout(monkeypatch, 0)
    monkeypatch.setattr(chat_command.ContainerBackend, "is_running", lambda self: True)

    body = {"choices": [{"message": {"content": "x"}}]}
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = body
    monkeypatch.setattr(
        chat_command.requests, "post", MagicMock(return_value=mock_resp)
    )

    runner = CliRunner()
    result = runner.invoke(
        main, ["request", "chat", "--json", "hi", "--config", str(cfg)]
    )

    assert result.exit_code == 0
    assert json.loads(result.output) == body


def test_cli_chat_not_running(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    _patch_stack_layout(monkeypatch, 0)
    monkeypatch.setattr(chat_command.ContainerBackend, "is_running", lambda self: False)

    runner = CliRunner()
    result = runner.invoke(main, ["request", "chat", "hello", "--config", str(cfg)])

    assert result.exit_code != 0
    assert result.stdout == ""
    assert "does not appear to be running" in result.stderr


def test_cli_chat_connection_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    _patch_stack_layout(monkeypatch, 0)
    monkeypatch.setattr(chat_command.ContainerBackend, "is_running", lambda self: True)

    monkeypatch.setattr(
        chat_command.requests,
        "post",
        MagicMock(side_effect=requests.exceptions.ConnectionError("refused")),
    )

    runner = CliRunner()
    result = runner.invoke(main, ["request", "chat", "hello", "--config", str(cfg)])

    assert result.exit_code != 0
    assert result.stdout == ""
    assert "Could not reach" in result.stderr
