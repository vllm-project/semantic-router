"""Offline checks for the Codex Harbor entrypoint."""

import json
import shlex
import subprocess

import pytest

from . import codex_run as run

ARGS = [
    "--dataset",
    "terminal bench",
    "--router-url",
    "http://router:8899/",
    "--model",
    "vllm-sr/parent",
    "--job-name",
    "smoke",
]


def test_preview_matches_launch_without_host_auth(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "host-secret")
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", "/private/auth.json")
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "true")
    monkeypatch.setenv("PYTHONPATH", "/private/packages")
    assert run.main([*ARGS, "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "host-secret" not in preview and "/private" not in preview
    args = shlex.split(preview)
    start = args.index("harbor")
    overrides = dict(arg.split("=", 1) for arg in args[1:start])
    assert overrides == {
        "OPENAI_API_KEY": "router",
        "CODEX_AUTH_JSON_PATH": "",
        "CODEX_FORCE_AUTH_JSON": "false",
        "PYTHONPATH": str(run.BENCH_DIR),
    }

    exit_code = 7

    def launch(command, *, env, check):
        assert command == args[start:]
        assert all(env[key] == value for key, value in overrides.items())
        return subprocess.CompletedProcess(command, exit_code)

    monkeypatch.setattr(subprocess, "run", launch)
    assert run.main(ARGS) == exit_code
    command = args[start:]
    assert (
        command[command.index("-a") + 1] == "coding_agent_live.codex_agent:RouterCodex"
    )
    assert command[command.index("-m") + 1] == "vllm-sr/parent"
    assert "version=0.179.0" in command
    assert "OPENAI_BASE_URL=http://router:8899/v1" in command
    config = json.loads(next(arg[7:] for arg in command if arg.startswith("config=")))
    assert config["web_search"] == "disabled"
    assert config["agents"]["enabled"] is False
    assert config["model_reasoning_summary"] == "none"
    provider = config["model_providers"][config["model_provider"]]
    assert provider["base_url"] == "http://router:8899/v1"
    assert not provider["supports_websockets"]
    assert config["features"]["multi_agent"] is False
    assert config["model"] == config["review_model"] == "vllm-sr/parent"


@pytest.mark.parametrize(
    "url",
    ["http://router/v1", "http://user:secret@router", "http://router?token=secret"],
)
def test_requires_clean_router_base(url, capsys):
    with pytest.raises(SystemExit):
        run.parse_args([*ARGS, "--router-url", url])
    assert "secret" not in capsys.readouterr().err


def test_restore_only_truncated_exec_model():
    command = (
        "fi; codex exec --dangerously-bypass-approvals-and-sandbox "
        "--skip-git-repo-check --model parent --json --enable unified_exec "
        "-- 'keep --model parent '"
    )
    restored = run.restore_model(command, "vllm-sr/parent")
    assert restored == command.replace("--model parent", "--model vllm-sr/parent", 1)
    assert run.restore_model(restored, "vllm-sr/parent") == restored


@pytest.mark.parametrize(
    "flag,value", [("--model", "router/foo;id"), ("--codex-version", "latest;id")]
)
def test_rejects_shell_syntax_in_harbor_commands(flag, value):
    with pytest.raises(SystemExit):
        run.parse_args([*ARGS, flag, value])
