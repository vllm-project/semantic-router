import importlib
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

hr = importlib.import_module("cli.harness_requirements")
rc = importlib.import_module("cli.harness_router_check")
STAGER = PROJECT_ROOT.parents[1] / "tools" / "release" / "stage_harness_requirements.py"


def _harness(**router):
    return {"id": "h", "title": "H", "protocol": "chat", "router": router}


def test_every_harness_file_builds():
    found = hr.snapshot(hr.REPO_HARNESSES)["harnesses"]
    assert {"claude-code", "codex", "pi"} <= set(found)
    for document in found.values():
        harness = hr.build(document)
        assert harness.protocol in hr.PROTOCOLS


def test_the_files_say_what_connect_has_always_checked():
    claude = hr.get("claude-code")
    assert claude.protocol == "messages" and claude.login == "anthropic"
    assert claude.identity == {
        "session": "x-claude-code-session-id",
        "agent": "x-claude-code-agent-id",
    }
    assert [lossy.fields for lossy in claude.lossy] == [
        ("tools.defer_loading",),
        ("tool_result.is_error", "messages[].role", "content.file"),
    ]
    codex = hr.get("codex")
    assert codex.protocol == "responses" and codex.login == "openai"
    assert [(d.name, d.value, d.backends) for d in codex.defaults] == [
        ("default_max_tokens", 32000, ("messages",))
    ]
    assert [s.name for s in codex.services] == ["response_api"]
    assert rc.CODEX_HEADERS == {"session": "session-id", "agent": "thread-id"}
    assert hr.get("pi").login is None  # Pi picks among its own logins


def test_a_login_changes_what_the_harness_sends():
    pi = hr.get("pi")
    on_claude = pi.on_login("anthropic")
    assert on_claude.protocol == "messages"
    assert on_claude.identity == {} and on_claude.lossy == ()
    assert pi.on_login("openai") is pi
    assert pi.on_login(None) is pi


@pytest.mark.parametrize(
    "document, error",
    [
        ({"id": "h", "protocol": "grpc"}, "protocol must be one of"),
        (_harness(identities={}), "router takes only"),
        (_harness(identity={"user": "x-user"}), "router.identity takes only"),
        (_harness(lossy=[{"fields": ["a"]}]), "each entry needs fields and why"),
        (
            _harness(lossy=[{"fields": ["a"], "why": "w", "backends": ["grpc"]}]),
            "unknown backends",
        ),
        (_harness(unserved_models="drop"), "can only be route"),
        (_harness(logins={"anthropic": {"headers": {}}}), "takes only protocol"),
    ],
)
def test_a_field_it_does_not_know_fails(document, error):
    with pytest.raises(ValueError, match=error):
        hr.build(document)


def test_a_file_named_after_another_id_fails(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"id": "b", "protocol": "chat"}))
    with pytest.raises(ValueError, match="its id must be its file name"):
        hr.snapshot(tmp_path)


def test_a_built_cli_reads_what_the_build_staged(tmp_path, monkeypatch):
    stager = runpy.run_path(str(STAGER))
    staged = json.loads(stager["render"]())
    assert staged == json.loads(json.dumps(hr.snapshot(hr.REPO_HARNESSES)))
    monkeypatch.setattr(hr, "_packaged", lambda: staged)
    hr.harnesses.cache_clear()
    try:
        assert hr.get("codex").services[0].name == "response_api"
    finally:
        hr.harnesses.cache_clear()


def test_an_unknown_harness_names_the_known_ones():
    with pytest.raises(ValueError, match="claude-code, codex"):
        hr.get("nope")
