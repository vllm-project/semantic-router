"""vllm-sr connect for OpenCode, OpenClaw, DeepSeek Harness and Antigravity, and
the harness layer's entries for them."""

import hashlib
import importlib
import json
import os
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

main = importlib.import_module("cli.main").main
hc = importlib.import_module("cli.harness_connect")
hk = importlib.import_module("cli.harness_check")
hr = importlib.import_module("cli.harness_requirements")
rc = importlib.import_module("cli.harness_router_check")
ho = importlib.import_module("cli.harness_opencode")
hw = importlib.import_module("cli.harness_openclaw")
hd = importlib.import_module("cli.harness_dsh")
ha = importlib.import_module("cli.harness_agy")
he = importlib.import_module("cli.harness_envfile")
hs = importlib.import_module("cli.harness_session")

SERVED = [{"name": "served", "provider": "vllm", "endpoint": "backend:8000"}]
SESSION = {
    "enabled": True,
    "adaptation": {"enabled": False},
    "protection": {"enabled": True, "scope": "session"},
}
FALLBACK = {"enabled": True, "total_timeout": "1200s", "per_attempt_timeout": "1200s"}
DSH_HEADER = (
    "# Your patch layer for this dsh profile, applied after every bundle layer:\n"
    "# a top-level YAML array of loader patch entries.\n"
)


def _router(lossy=("reasoning.signature",), learning=SESSION):
    models = [
        {
            "name": name,
            "api_format": "messages",
            "context_window_size": 65536,
            "reliability": {"total_timeout": "0s"},
            "backend_refs": SERVED,
        }
        for name in ("m", "m2")
    ]
    doc = {
        "listeners": [{"name": "public", "address": "127.0.0.1", "port": 8899}],
        "providers": {"models": models},
        "recipes": [
            {
                "name": "default",
                "decisions": [
                    {"name": "d", "modelRefs": [{"model": "m"}, {"model": "m2"}]}
                ],
            }
        ],
        "global": {
            "router": {
                "allow_lossy_translation": list(lossy),
                "learning": learning,
                "fallback": FALLBACK,
            }
        },
    }
    return doc


def test_every_harness_the_router_recognizes_has_a_file():
    found = hr.harnesses()
    assert {
        "claude-code",
        "codex",
        "pi",
        "opencode",
        "openclaw",
        "deepseek-harness",
        "antigravity",
    } <= set(found)
    connect = {h for h, needs in found.items() if needs.connect}
    assert {"opencode", "openclaw", "deepseek-harness", "antigravity"} <= connect
    assert found["opencode"].identity == {"session": "x-session-id", "agent": "builtin"}
    assert found["antigravity"].identity == {"session": "builtin", "agent": "builtin"}


def test_a_harness_the_router_works_out_needs_identity_headers_left_unset():
    assert rc.check_router_config(_router(), "antigravity") == []
    assert rc.check_router_config(_router(), "opencode") == []
    named = dict(SESSION)
    named["protection"] = {
        **SESSION["protection"],
        "identity": {"headers": {"agent": "x-a"}},
    }
    (finding,) = rc.check_router_config(_router(learning=named), "opencode")
    assert "remove agent: x-a" in finding.need
    named["protection"]["identity"] = {"headers": {"session": "x-s"}}
    (finding,) = rc.check_router_config(_router(learning=named), "antigravity")
    assert "works out this harness's own session itself" in finding.need


def test_protection_is_needed_by_exactly_the_harnesses_that_declare_an_identity():
    off = {"enabled": False}
    for harness in ("opencode", "openclaw", "deepseek-harness", "antigravity"):
        needs = [f.need for f in rc.check_router_config(_router(learning=off), harness)]
        assert (rc.PROTECTION_NEED in needs) == bool(hr.get(harness).identity), harness
        assert rc.check_router_config(_router(), harness) == [], harness


# --- the YAML list DeepSeek Harness's profile patch is ----------------------------


def _yaml_change(path, values):
    return hc.Change(path, "yaml-entries", values)


def test_a_yaml_patch_keeps_its_opening_comments_and_other_entries(tmp_path):
    path = tmp_path / "cordis.patch.yml"
    path.write_text(
        DSH_HEADER
        + "- id: llm-pi-ai\n  config:\n    providers:\n      mine: {api: openai-completions}\n"
        + "- id: web\n  disabled: true\n"
    )
    before = path.read_bytes()
    change = _yaml_change(path, hd.owned("vllm-sr/auto", {"api": "openai-completions"}))
    hc.apply_changes([change], tmp_path)
    text = path.read_text()
    assert text.startswith(DSH_HEADER)
    entries = {e["id"]: e for e in yaml.safe_load(text)}
    assert set(entries["llm-pi-ai"]["config"]["providers"]) == {"mine", "vllm-sr"}
    assert entries["web"] == {"id": "web", "disabled": True}
    assert entries["agent-default-model"]["config"] == {
        "provider": "vllm-sr",
        "model": "vllm-sr/auto",
    }
    hc.undo_changes(tmp_path)
    assert path.read_bytes() == before


def test_a_yaml_patch_is_shown_as_the_entries_it_writes(tmp_path):
    path = tmp_path / "cordis.patch.yml"
    path.write_text(
        DSH_HEADER + "- id: llm-pi-ai\n  config:\n    providers:\n      mine: {}\n"
    )
    change = _yaml_change(path, hd.owned("vllm-sr/auto", {"api": "openai-completions"}))
    shown = change.diff(path.read_text(), change.new_text(), "")
    added = "".join(
        line[1:] for line in shown.splitlines(keepends=True)[2:] if line[0] == "+"
    )
    assert [e["id"] for e in yaml.safe_load(added)] == [
        "llm-pi-ai",
        "agent-default-model",
    ]
    assert "mine" not in shown


def test_a_yaml_patch_it_would_lose_something_of_is_refused(tmp_path):
    path = tmp_path / "cordis.patch.yml"
    change = _yaml_change(path, {"a/config": {"x": 1}})
    for text, said in (
        (DSH_HEADER + "- id: a  # mine\n", "comments below its opening ones"),
        ("- id: a\n  config: !!js dshHomePath('x')\n", "not plain YAML"),
        ("{}\n", "not a list of entries"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=said):
            change.new_text()


def test_undo_drops_an_entry_it_added_once_its_keys_are_gone(tmp_path):
    path = tmp_path / "cordis.patch.yml"
    path.write_text(DSH_HEADER + "[]\n")
    hc.apply_changes(
        [_yaml_change(path, {"agent-default-model/config": {"m": 1}})], tmp_path
    )
    path.write_text(
        path.read_text() + "- id: mine\n  disabled: true\n"
    )  # an edit since
    hc.undo_changes(tmp_path)
    assert yaml.safe_load(path.read_text()) == [{"id": "mine", "disabled": True}]
    assert path.read_text().startswith(DSH_HEADER)


# --- what each harness's settings say -----------------------------------------


def test_opencode_writes_the_shape_its_version_reads():
    v2 = ho.provider("http://gw:8899/", "vllm-sr/auto", "VLLM_SR_API_KEY", 65536, 32000)
    assert v2["package"] == ho.PACKAGE and v2["env"] == ["VLLM_SR_API_KEY"]
    assert v2["settings"] == {"baseURL": "http://gw:8899/v1"}
    assert v2["models"] == {
        "auto": {
            "modelID": "vllm-sr/auto",
            "name": "vllm-sr/auto",
            "limit": {"context": 65536, "output": 32000},
        }
    }
    assert ho.owned("vllm-sr/auto", v2) == {
        "providers/vllm-sr": v2,
        "model": "vllm-sr/auto",
    }
    v1 = ho.provider("http://gw:8899", "team/coding", None, None, 32000, version=1)
    assert v1["npm"] == ho.NPM and v1["options"]["apiKey"] == hc.NO_KEY
    assert ho.owned("team/coding", v1) == {
        "provider/vllm-sr": v1,
        "model": "vllm-sr/team-coding",
    }


def test_openclaw_names_the_variable_and_carries_the_session_in_the_cache_key():
    entry = hw.provider(
        "http://gw:8899", "vllm-sr/auto", "VLLM_SR_API_KEY", None, 32000
    )
    assert (
        entry["apiKey"] == "${VLLM_SR_API_KEY}" and entry["api"] == "openai-completions"
    )
    (model,) = entry["models"]
    assert "contextWindow" not in model and model["compat"]["supportsPromptCacheKey"]
    assert model["maxTokens"] == 32000
    windowed = hw.provider("http://gw:8899", "vllm-sr/auto", None, 65536, 32000)
    assert windowed["models"][0]["contextWindow"] == 65536
    assert hw.owned("vllm-sr/auto", entry)["agents/defaults/model/primary"] == (
        "vllm-sr/vllm-sr/auto"
    )


def test_dsh_provider_carries_the_limits_and_its_session_as_the_cache_key():
    entry = hd.provider(
        "http://gw:8899/", "vllm-sr/auto", "VLLM_SR_API_KEY", 65536, 32000
    )
    assert entry["models"] == [
        {
            "id": "vllm-sr/auto",
            "name": "vllm-sr/auto",
            "maxTokens": 32000,
            "contextWindow": 65536,
        }
    ]
    assert entry["compat"] == {"promptCacheKeyMode": "enabled"}
    assert entry["baseURL"] == "http://gw:8899/v1"
    assert entry["apiKeyEnv"] == "VLLM_SR_API_KEY"
    assert hd.owned("vllm-sr/auto", entry)[hd.DEFAULT_MODEL_KEY] == {
        "provider": "vllm-sr",
        "model": "vllm-sr/auto",
    }


def test_agy_holds_the_key_and_shows_it_as_its_variable(tmp_path):
    settings = ha.gateway_settings("http://gw:8899/", "sk-secret-key")
    models = ha.model_settings("vllm-sr/auto", 65536, 32000)
    assert settings["wireProtocol"] == "openai" and settings["url"] == "http://gw:8899"
    assert models["tiers"] == {
        t: ["vllm-sr/auto"] for t in ("flashLite", "flash", "pro")
    }
    path = tmp_path / "config.json"
    path.write_text('{"caCertPath": "/ca.pem"}')
    path.chmod(0o644)
    change = ha.change(path, settings, models, "sk-secret-key")
    shown = change.diff(path.read_text(), change.new_text(), "<$VLLM_SR_API_KEY>")
    assert "sk-secret-key" not in shown and "<$VLLM_SR_API_KEY>" in shown
    hc.apply_changes([change], tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert ha.stored_key(path) == "sk-secret-key"
    (found,) = ha.connections(tmp_path)
    assert found["login"] == "gateway key" and "sk-secret-key" not in json.dumps(found)


def test_copilot_gets_the_window_as_prompt_and_output():
    """Copilot CLI assumes 128,000 prompt tokens for a model it does not know, and
    its opening request alone took 14,266, so output gets a quarter."""
    values = he.settings(he.COPILOT, "http://gw:8899/", "vllm-sr/auto", 40960, 32000)
    assert values["COPILOT_PROVIDER_BASE_URL"] == "http://gw:8899/v1"
    assert values["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"] == "10240"
    assert values["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"] == "30720"
    body = he.text(he.COPILOT, values, "VLLM_SR_API_KEY")
    lines = body.splitlines()
    # a key an earlier file left in the shell never reaches this gateway
    assert lines[2].startswith("unset COPILOT_PROVIDER_API_KEY ")
    assert lines.index('COPILOT_PROVIDER_API_KEY="${VLLM_SR_API_KEY}"') > 2
    shown = hc.hide_secrets(body)
    assert "<hidden>" not in shown and "=10240" in shown
    assert he.written(body)["key_env"] == "VLLM_SR_API_KEY"
    keyless = he.text(he.COPILOT, values, None)
    assert "COPILOT_PROVIDER_API_KEY=" not in keyless
    # what wins over the key or the base URL goes first, the prompt limit it sets
    # stays
    dropped = lines[2].split()[1:]
    assert {"COPILOT_PROVIDER_BEARER_TOKEN", "COPILOT_PROVIDERS_CONFIG"} <= set(dropped)
    assert "COPILOT_PROVIDER_MAX_PROMPT_TOKENS" not in dropped


def test_the_shell_file_drops_another_providers_settings_and_keeps_the_key(tmp_path):
    """Loaded in a shell that holds another provider's credential, the file
    leaves only the gateway's key, also when it reads it from the key's own
    variable."""
    spec = he.COPILOT
    values = he.settings(spec, "http://gw:8899", "vllm-sr/auto", None, 32000)
    stale = dict.fromkeys(spec.clears, "other")
    for key_env in ("VLLM_SR_API_KEY", spec.key):
        path = tmp_path / "vllm-sr.env"
        path.write_text(he.text(spec, values, key_env))
        # a shell inside the first one loads it again
        shell = f'. {path}; . {path}; env | grep -E "^({spec.key}|{"|".join(spec.clears)})="'
        held = {**os.environ, **stale, key_env: "sk-gateway"}
        out = subprocess.run(
            ["bash", "-c", shell], env=held, capture_output=True, text=True, check=True
        ).stdout
        assert out.splitlines() == [f"{spec.key}=sk-gateway"], key_env


def test_the_key_variable_has_to_be_a_shell_name(homes, gateway):
    _, config = homes
    args = ["connect", "copilot-cli", "--config", str(config), "--dry-run"]
    bad = CliRunner().invoke(main, [*args, "--api-key-env", "MY-KEY"])
    assert bad.exit_code == 2 and "--api-key-env" in bad.output


def test_the_key_variable_is_none_the_file_sets_or_unsets(homes, gateway, tmp_path):
    """Loaded, the file would clear the key before it reads it, or read its own
    setting as the key."""
    _, config = homes
    args = ["connect", "copilot-cli", "--config", str(config), "--dry-run"]
    spec = he.COPILOT
    values = he.settings(spec, "http://gw:8899", "vllm-sr/auto", 128000, 32000)
    path = tmp_path / "vllm-sr.env"
    for name in (*spec.clears, *values):
        path.write_text(he.text(spec, values, name))
        shell = f'. {path}; printf %s "${spec.key}"'
        held = {**os.environ, name: "sk-gateway"}
        read = subprocess.run(
            ["bash", "-c", shell], env=held, capture_output=True, check=True
        )
        assert read.stdout != b"sk-gateway", name
        refused = CliRunner().invoke(
            main, [*args, "--api-key-env", name], env={name: "sk-gateway"}
        )
        assert refused.exit_code == 2 and f"${name} itself" in " ".join(
            refused.output.replace("│", " ").split()
        ), refused.output


def test_agy_takes_the_window_as_input_beside_a_quarter_for_output(tmp_path):
    """agy 1.6.1 fails every turn on a 40,960 maxTokens, or on 8,960 input
    beside 32,000 output, and answers on 30,720 input beside 10,240 output."""
    models = ha.model_settings("vllm-sr/auto", 40960, 32000)
    (entry,) = models["list"]
    assert "maxTokens" not in entry
    assert (entry["maxInputTokens"], entry["maxOutputTokens"]) == (30720, 10240)
    path = tmp_path / "config.json"
    change = ha.change(path, ha.gateway_settings("http://gw:8899", None), models, None)
    hc.apply_changes([change], tmp_path)
    (found,) = ha.connections(tmp_path)
    assert found["context_window"] == 40960


def test_folders_connect_makes_are_its_owners_only(tmp_path):
    """OpenClaw drops its logs when its state folder is group-writable, as a
    umask of 002 would make a folder created with the default mode."""
    old = os.umask(0o002)
    try:
        hc.write_private(tmp_path / "state" / "inner" / "openclaw.json", "{}")
    finally:
        os.umask(old)
    for folder in (tmp_path / "state", tmp_path / "state" / "inner"):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700


def test_the_check_runs_the_harness_with_pwd_at_its_directory(tmp_path):
    """OpenCode runs its shell tool in $PWD, so the check's file has to be there."""
    out, _, code, _ = hk._run_harness(
        [sys.executable, "-c", "import os; print(os.environ['PWD'], end='')"],
        {**os.environ, "PWD": "/"},
        tmp_path,
    )
    assert code == 0 and out == str(tmp_path)


# --- reading each harness's run for --check ------------------------------------

TOKEN = "vsr-check-1234abcd"


def test_opencode_run_events_give_each_row():
    events = [
        {"type": "step_start"},
        {
            "type": "tool_use",
            "part": {
                "tool": "shell",
                "state": {
                    "status": "completed",
                    "input": {"command": "cat vsr-check.txt"},
                    "output": f"{TOKEN}\n",
                },
            },
        },
        {"type": "text", "part": {"text": TOKEN}},
    ]
    login, tool = hk._opencode_rows(events, TOKEN)
    assert (login.state, tool.state) == ("ok", "ok")
    login, tool = hk._opencode_rows(
        [{"type": "error", "error": {"name": "APIError"}}], TOKEN
    )
    assert login.state == "failed" and "APIError" in login.detail


def test_openclaw_document_gives_each_row():
    document = {
        "payloads": [{"text": TOKEN}],
        "meta": {
            "agentMeta": {
                "assistantTurns": 2,
                "terminalReceipt": {
                    "effective": {"responseModel": "qwen"},
                    "successfulToolNames": ["exec"],
                },
            }
        },
    }
    (event,) = hk._document("[openclaw] booting\n" + json.dumps(document, indent=2))
    login, tool = hk._openclaw_rows([event], TOKEN)
    assert login.detail == "the gateway answered, as qwen" and tool.state == "ok"
    login, _ = hk._openclaw_rows([{"ok": False, "error": {"message": "401"}}], TOKEN)
    assert login.state == "failed"


def test_dsh_events_give_each_row():
    events = [
        {"type": "session"},
        {
            "type": "tool_call",
            "callId": "c1",
            "name": "bash",
            "args": {"command": "cat vsr-check.txt"},
        },
        {"type": "tool_result", "callId": "c1", "status": "completed", "result": TOKEN},
        {"type": "text", "text": TOKEN},
        {"type": "final", "text": TOKEN, "reason": {"kind": "completed"}},
    ]
    login, tool = hk._dsh_rows(events, TOKEN)
    assert (login.state, tool.state) == ("ok", "ok")


def test_agy_events_give_each_row_and_a_failed_result_fails_the_exit():
    step = {
        "step_type": "tool",
        "state": "DONE",
        "tool_info": {
            "parameters": {"CommandLine": "cat vsr-check.txt"},
            "output": f"Command output:\n{TOKEN}\r\n",
        },
    }
    events = [
        {"event": "init"},
        {"event": "step_update", "step_update": step},
        {"event": "result", "result": {"status": "SUCCESS", "response": TOKEN}},
    ]
    login, tool = hk._agy_rows(events, TOKEN)
    assert (login.state, tool.state) == ("ok", "ok")
    failed = [{"event": "result", "result": {"status": "ERROR", "response": "quota"}}]
    assert hk._exit_row("agy", failed, "", 0, False).state == "failed"


def test_copilot_events_give_each_row_and_a_session_error_fails_the_exit():
    """copilot -p --output-format json (1.0.129), trimmed."""
    start = {
        "type": "tool.execution_start",
        "data": {
            "toolCallId": "t1",
            "toolName": "bash",
            "arguments": {"command": "cat vsr-check.txt"},
        },
    }
    done = {
        "type": "tool.execution_complete",
        "data": {"toolCallId": "t1", "success": True, "result": {"content": TOKEN}},
    }
    events = [
        {"type": "session.start", "data": {"sessionId": "s1"}},
        {"type": "assistant.message", "data": {"content": "", "toolRequests": [{}]}},
        start,
        done,
        {"type": "assistant.message", "data": {"content": TOKEN}},
        {"type": "result"},
    ]
    login, tool = hk._copilot_rows(events, TOKEN)
    assert (login.state, tool.state) == ("ok", "ok")
    other = {**done, "data": {**done["data"], "toolCallId": "t2"}}
    failed = {"type": "tool.execution_complete", "data": {"toolCallId": "t1"}}
    _, tool = hk._copilot_rows([*events[:3], failed, other, events[4]], TOKEN)
    assert tool.state == "failed"
    error = [{"type": "session.error", "data": {"message": "HTTP 401"}}]
    assert hk._copilot_rows(error, TOKEN)[0].detail == "HTTP 401"
    exit_row = hk._exit_row("copilot", error, "", 0, False)
    assert exit_row.state == "failed" and "HTTP 401" in exit_row.detail


# --- the commands, against a stub gateway --------------------------------------


@pytest.fixture
def gateway():
    """A Chat Completions gateway: a plain reply, then the probe's streamed tool
    call and the answer to its result."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((body.get("model"), self.headers.get("Authorization")))
            self.send_response(200)
            if not body.get("stream"):
                self.send_header("content-type", "application/json")
                self.end_headers()
                reply = {
                    "object": "chat.completion",
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ],
                }
                self.wfile.write(json.dumps(reply).encode())
                return
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            answered = any(m.get("role") == "tool" for m in body["messages"])
            delta = (
                {"content": "It is 12:00."}
                if answered
                else {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c",
                            "function": {"name": "get_time", "arguments": "{}"},
                        }
                    ]
                }
            )
            finish = "stop" if answered else "tool_calls"
            for chunk in (
                {"choices": [{"index": 0, "delta": delta}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            ):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", seen
    server.shutdown()


@pytest.fixture
def homes(tmp_path, monkeypatch):
    for name, value in {
        "HOME": tmp_path / "home",
        "XDG_CONFIG_HOME": tmp_path / "config",
        "XDG_STATE_HOME": tmp_path / "state",
        "XDG_DATA_HOME": tmp_path / "data",
        "OPENCLAW_STATE_DIR": tmp_path / "openclaw",
        "DSH_HOME": tmp_path / "dsh",
        "PI_CODING_AGENT_DIR": tmp_path / "pi",
        "VLLM_SR_API_KEY": "sk-gateway-secret",
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("OPENCLAW_CONFIG_PATH", raising=False)
    monkeypatch.delenv("COPILOT_HOME", raising=False)
    monkeypatch.delenv("OPENCODE_DB", raising=False)
    monkeypatch.setattr("shutil.which", lambda *_, **__: None)
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "router.yaml"
    config.write_text(yaml.safe_dump(_router()))
    return tmp_path, config


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "harness, path, before",
    [
        ("opencode", "config/opencode/opencode.json", '{\n  "share": "disabled"\n}'),
        (
            "openclaw",
            "openclaw/openclaw.json",
            '{"agents": {"defaults": {"workspace": "/w"}}}',
        ),
        ("deepseek-harness", "dsh/profiles/web/cordis.patch.yml", DSH_HEADER + "[]\n"),
        (
            "antigravity",
            "home/.gemini/config/config.json",
            '{"caCertPath": "/ca.pem"}\n',
        ),
        ("copilot-cli", "home/.copilot/vllm-sr.env", "# mine\n"),
    ],
    ids=[
        "opencode",
        "openclaw",
        "deepseek-harness",
        "antigravity",
        "copilot-cli",
    ],
)
def test_connect_writes_probes_reports_and_undoes(
    harness, path, before, homes, gateway
):
    tmp_path, config = homes
    url, seen = gateway
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text(before)
    if harness == "deepseek-harness":
        (target.parent / "cordis.yml").write_text("[]\n")
    original = _sha(target)
    args = ["connect", harness, "--config", str(config), "--base-url", url]
    dry = CliRunner().invoke(main, [*args, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "sk-gateway-secret" not in dry.output and _sha(target) == original
    assert f"Router configuration: has what {harness} needs" in dry.output
    written = CliRunner().invoke(main, [*args, "--yes"])
    assert written.exit_code == 0, written.output
    assert "Streamed tool loop: ok" in written.output and seen
    assert "sk-gateway-secret" not in written.output
    status = CliRunner().invoke(main, ["connect", "status", "--json"])
    (entry,) = [
        e for e in json.loads(status.output)["connections"] if e["harness"] == harness
    ]
    assert (
        entry["connected"]
        and entry["gateway"] == url
        and entry["model"] == "vllm-sr/auto"
    )
    assert (
        entry["files"][0]["state"] == "as written" and entry["probe"]["state"] == "ok"
    )
    assert "sk-gateway-secret" not in status.output
    undone = CliRunner().invoke(main, ["connect", harness, "--undo"])
    assert undone.exit_code == 0, undone.output
    assert _sha(target) == original


def test_dsh_without_a_key_is_started_with_the_placeholder_it_needs(
    homes, gateway, monkeypatch
):
    """dsh refuses a provider whose key variable is unset, so on a listener
    without keys the start line sets it."""
    tmp_path, config = homes
    monkeypatch.delenv("VLLM_SR_API_KEY")
    profile = tmp_path / "dsh" / "profiles" / "web"
    profile.mkdir(parents=True)
    (profile / "cordis.yml").write_text("[]\n")
    args = ["connect", "deepseek-harness", "--config", str(config)]
    written = CliRunner().invoke(main, [*args, "--base-url", gateway[0], "--yes"])
    assert written.exit_code == 0, written.output
    assert (
        f"Start DeepSeek Harness with: VLLM_SR_API_KEY={hc.NO_KEY} dsh web"
        in written.output
    )


def test_agy_denies_search_web_by_a_hook_beside_yours(homes, gateway):
    tmp_path, config = homes
    url, _ = gateway
    hooks = tmp_path / "home" / ".gemini" / "config" / "hooks.json"
    hooks.parent.mkdir(parents=True)
    hooks.write_text('{"mine": {"PreToolUse": []}}\n')
    original = _sha(hooks)
    args = ["connect", "antigravity", "--config", str(config), "--base-url", url]
    written = CliRunner().invoke(main, [*args, "--yes"])
    assert written.exit_code == 0, written.output
    assert "a hook in hooks.json denies it" in written.output
    held = json.loads(hooks.read_text())
    assert held["mine"] == {"PreToolUse": []}
    (rule,) = held["vllm-sr"]["PreToolUse"]
    assert rule["matcher"] == "^(search_web)$"
    assert '"decision": "deny"' in rule["hooks"][0]["command"]
    undone = CliRunner().invoke(main, ["connect", "antigravity", "--undo"])
    assert undone.exit_code == 0, undone.output
    assert _sha(hooks) == original


@pytest.fixture
def launch_bin(tmp_path, monkeypatch):
    """An opencode, a dsh and an agy that record their arguments, the settings they
    were handed (a --patch file, OPENCODE_CONFIG_CONTENT, the AGY_LLM_GATEWAY_
    variables) and the session, then exit 3."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "ran.json"
    handed = (ho.CONTENT_VARIABLE, ha.VARIABLES, hs.SESSION_ENV, "COPILOT_")
    for name in ("opencode", "dsh", "agy", "copilot"):
        script = bin_dir / name
        script.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "patch = args[args.index('--patch') + 1] if '--patch' in args else None\n"
            f"env = {{k: v for k, v in os.environ.items() if k.startswith({handed!r})}}\n"
            "json.dump({'args': args, 'patch': open(patch).read() if patch else None,"
            f" 'env': env}}, open({str(record)!r}, 'w'))\n"
            "sys.exit(3)\n"
        )
        script.chmod(0o755)
    monkeypatch.setattr(
        "shutil.which",
        lambda name, *_, **__: (
            str(bin_dir / name) if (bin_dir / name).exists() else None
        ),
    )
    return record


@pytest.mark.parametrize(
    "harness, args, written",
    [
        ("opencode", ["run", "hi"], "config/opencode/opencode.json"),
        ("deepseek-harness", ["--json", "hi"], "dsh/profiles/web/cordis.patch.yml"),
        ("antigravity", ["-p", "hi"], "home/.gemini/config/config.json"),
        ("copilot-cli", ["-p", "hi"], "home/.copilot/vllm-sr.env"),
    ],
    ids=["opencode", "deepseek-harness", "antigravity", "copilot-cli"],
)
def test_launch_runs_the_harness_through_the_gateway_and_writes_nothing(
    homes, gateway, launch_bin, harness, args, written
):
    tmp_path, config = homes
    url, _ = gateway
    launch = ["--config", str(config), "--base-url", url, "--launch", "--", *args]
    result = CliRunner().invoke(main, ["connect", harness, *launch])
    assert result.exit_code == 3, result.output
    assert "Streamed tool loop: ok" in result.output
    ran = json.loads(launch_bin.read_text())
    assert ran["args"][-len(args) :] == args
    assert "sk-gateway-secret" not in " ".join(ran["args"]) + result.output
    session = ran["env"][hs.SESSION_ENV]
    if harness == "opencode":
        handed = ran["env"][ho.CONTENT_VARIABLE]
        assert f"{url}/v1" in handed and session in handed
    elif harness == "deepseek-harness":
        assert ran["args"][:2] == ["--profile", "web"]
        assert f"{url}/v1" in ran["patch"] and session in ran["patch"]
        assert not Path(ran["args"][ran["args"].index("--patch") + 1]).exists()
    elif harness == "antigravity":
        assert ran["env"][f"{ha.VARIABLES}URL"] == url
        assert ran["env"][f"{ha.VARIABLES}API_KEY"] == "sk-gateway-secret"
    else:
        spec = he.SPECS[harness]
        assert ran["args"][:2] == ["--model", "vllm-sr/auto"]
        assert ran["env"][spec.url] == f"{url}/v1"
        assert ran["env"][spec.key] == "sk-gateway-secret"
        assert ran["env"][spec.headers] == f"{hs.SESSION_HEADER}: {session}"
    assert not (tmp_path / written).exists()


@pytest.mark.parametrize("harness", ["copilot-cli"])
def test_launch_without_a_key_leaves_out_one_this_shell_holds(
    homes, gateway, launch_bin, monkeypatch, harness
):
    """A key the shell holds for another gateway never reaches this one."""
    _, config = homes
    spec = he.SPECS[harness]
    monkeypatch.delenv("VLLM_SR_API_KEY")
    monkeypatch.setenv(spec.key, "sk-another-gateway")
    args = ["--config", str(config), "--base-url", gateway[0], "--launch"]
    result = CliRunner().invoke(main, ["connect", harness, *args])
    assert result.exit_code == 3, result.output
    assert spec.key not in json.loads(launch_bin.read_text())["env"]


def test_dsh_refuses_a_profile_it_has_not_made(homes, gateway):
    _, config = homes
    url, _ = gateway
    result = CliRunner().invoke(
        main,
        ["connect", "deepseek-harness", "--config", str(config), "--base-url", url],
    )
    assert (
        result.exit_code != 0 and "has not set up its web profile yet" in result.output
    )


def test_opencode_leaves_a_jsonc_configuration_alone(homes, gateway):
    tmp_path, config = homes
    url, _ = gateway
    jsonc = tmp_path / "config" / "opencode" / "opencode.jsonc"
    jsonc.parent.mkdir(parents=True)
    jsonc.write_text("{\n  // mine\n}\n")
    result = CliRunner().invoke(
        main, ["connect", "opencode", "--config", str(config), "--base-url", url]
    )
    assert result.exit_code != 0 and "may hold comments" in result.output


def _router_with_private_entrypoint():
    doc = _router()
    doc["entrypoints"] = [
        {"model_names": ["vllm-sr/auto"], "recipe": "default"},
        {
            "model_names": ["private"],
            "recipe": "default",
            "client_auth": {"type": "bearer_api_key", "api_key_envs": ["CLIENT_KEY"]},
        },
    ]
    return doc


@pytest.mark.parametrize(
    "harness",
    ["opencode", "openclaw", "deepseek-harness", "antigravity", "copilot-cli"],
)
def test_connect_requires_the_selected_entrypoints_key(harness, homes, monkeypatch):
    tmp_path, config = homes
    monkeypatch.delenv("VLLM_SR_API_KEY")
    if harness == "deepseek-harness":
        profile = tmp_path / "dsh/profiles/web"
        profile.mkdir(parents=True)
        (profile / "cordis.yml").write_text("[]\n")
    config.write_text(yaml.safe_dump(_router_with_private_entrypoint()))
    args = ["connect", harness, "--config", str(config), "--model", "private"]
    result = CliRunner().invoke(main, [*args, "--no-serve", "--yes"])
    assert result.exit_code == 1, result.output
    assert "takes an API key and $VLLM_SR_API_KEY is not set" in result.output


def test_copilot_protected_entrypoint_uses_the_named_key(homes, gateway, monkeypatch):
    tmp_path, config = homes
    url, seen = gateway
    doc = _router_with_private_entrypoint()
    doc["listeners"][0]["port"] = int(url.rsplit(":", 1)[1])
    config.write_text(yaml.safe_dump(doc))
    target = tmp_path / "home/.copilot/vllm-sr.env"
    target.parent.mkdir(parents=True)
    target.write_text("# existing settings\n")
    before = _sha(target)
    args = [
        "connect",
        "copilot-cli",
        "--config",
        str(config),
        "--model",
        "private",
        "--api-key-env",
        "COPILOT_TEST_KEY",
        "--no-serve",
        "--yes",
    ]
    monkeypatch.delenv("COPILOT_TEST_KEY", raising=False)
    refused = CliRunner().invoke(main, args)
    assert refused.exit_code == 1 and "$COPILOT_TEST_KEY is not set" in refused.output
    assert not seen and _sha(target) == before

    monkeypatch.setenv("COPILOT_TEST_KEY", "fixture-client-key")
    connected = CliRunner().invoke(main, args)
    assert connected.exit_code == 0, connected.output
    assert set(seen) == {("private", "Bearer fixture-client-key")}
    written = target.read_text()
    assert 'COPILOT_PROVIDER_API_KEY="${COPILOT_TEST_KEY}"' in written
    assert "fixture-client-key" not in written + connected.output


@pytest.mark.parametrize(
    "harness, path, before",
    [
        ("opencode", "config/opencode/opencode.json", '{\n  "share": "disabled"\n}'),
        ("openclaw", "openclaw/openclaw.json", '{"agents": {}}'),
        ("deepseek-harness", "dsh/profiles/web/cordis.patch.yml", DSH_HEADER + "[]\n"),
        ("antigravity", "home/.gemini/config/config.json", "{}\n"),
        ("copilot-cli", "home/.copilot/vllm-sr.env", "# mine\n"),
    ],
    ids=["opencode", "openclaw", "deepseek-harness", "antigravity", "copilot-cli"],
)
def test_connect_refuses_a_gateway_on_each_clients_own_login(
    harness, path, before, homes, gateway
):
    tmp_path, config = homes
    url, seen = gateway
    doc = _router()
    doc["providers"]["models"][0]["backend_refs"] = [
        {"name": "a", "provider": "anthropic", "auth": {"credential": "caller"}}
    ]
    config.write_text(yaml.safe_dump(doc))
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text(before)
    if harness == "deepseek-harness":
        (target.parent / "cordis.yml").write_text("[]\n")
    original = _sha(target)
    result = CliRunner().invoke(
        main, ["connect", harness, "--config", str(config), "--base-url", url, "--yes"]
    )
    assert result.exit_code != 0
    flat = " ".join(result.output.split())
    assert "own anthropic login upstream" in flat
    assert "sends no login of its own, so every call would be refused" in flat
    assert _sha(target) == original and not seen


@pytest.mark.parametrize("where", ["auth.json", "opencode 1 database", "opencode.db"])
def test_opencode_refuses_while_it_holds_a_vllm_sr_credential(where, homes, gateway):
    tmp_path, config = homes
    url, seen = gateway
    data = tmp_path / "data" / "opencode"
    data.mkdir(parents=True)
    if where == "opencode 1 database":
        # OpenCode 1 keeps its sessions in a database and its keys in auth.json
        with closing(sqlite3.connect(data / "opencode.db")) as conn:
            conn.execute("CREATE TABLE session (id text)")
            conn.commit()
    if where != "opencode.db":
        (data / "auth.json").write_text(
            '{"vllm-sr": {"type": "api", "key": "sk-stored-secret"}}'
        )
    else:
        with closing(sqlite3.connect(data / "opencode.db")) as conn:
            conn.execute("CREATE TABLE credential (integration_id text, value text)")
            conn.execute(
                "INSERT INTO credential VALUES ('vllm-sr', 'sk-stored-secret')"
            )
            conn.commit()
    result = CliRunner().invoke(
        main, ["connect", "opencode", "--config", str(config), "--base-url", url]
    )
    assert result.exit_code != 0
    assert "opencode auth logout" in " ".join(result.output.split())
    assert "sk-stored-secret" not in result.output and not seen
    assert not (tmp_path / "config" / "opencode" / "opencode.json").exists()


def test_opencode_reads_auth_json_only_until_its_database_imports_it(homes):
    tmp_path, _ = homes
    data = tmp_path / "data" / "opencode"
    data.mkdir(parents=True)
    (data / "auth.json").write_text('{"vllm-sr": {"type": "api", "key": "k"}}')
    with closing(sqlite3.connect(data / "opencode.db")) as conn:
        conn.execute("CREATE TABLE credential (integration_id text, value text)")
        conn.commit()
    assert not ho.stored_key(dict(os.environ))


def test_status_fails_the_opencode_probe_while_it_holds_a_credential(homes, gateway):
    tmp_path, config = homes
    url, _ = gateway
    args = ["connect", "opencode", "--config", str(config), "--base-url", url]
    written = CliRunner().invoke(main, [*args, "--yes"])
    assert written.exit_code == 0, written.output
    data = tmp_path / "data" / "opencode"
    data.mkdir(parents=True)
    (data / "auth.json").write_text('{"vllm-sr": {"type": "api", "key": "k"}}')
    status = CliRunner().invoke(main, ["connect", "status", "--json"])
    (entry,) = [
        e
        for e in json.loads(status.output)["connections"]
        if e["harness"] == "opencode"
    ]
    assert entry["probe"] == {"state": "failed", "detail": ho.STORED_KEY}


def test_opencode_ignores_a_credential_for_another_provider(homes):
    tmp_path, _ = homes
    data = tmp_path / "data" / "opencode"
    data.mkdir(parents=True)
    (data / "auth.json").write_text('{"anthropic": {"type": "oauth"}}')
    assert not ho.stored_key(dict(os.environ))


@pytest.mark.parametrize(
    "harness",
    ["claude-code", "codex", "opencode", "openclaw", "antigravity", "copilot-cli"],
)
def test_a_gateway_that_does_not_answer_leaves_every_setting_alone(homes, harness):
    """The probes run before anything is written, so a harness is never left
    pointing at a gateway that does not answer."""
    tmp_path, config = homes
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    args = ["connect", harness, "--config", str(config), "--base-url", dead, "--yes"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    out = result.output
    assert "Nothing was written" in out, out
    assert out.index("vllm-sr connect") < out.index("Router configuration")
    assert out.index("Router configuration") < out.index("Nothing was written")
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before
