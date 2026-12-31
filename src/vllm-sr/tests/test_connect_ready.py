import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

main = importlib.import_module("cli.main").main
connect = importlib.import_module("cli.commands.connect")
rc = importlib.import_module("cli.harness_router_check")
client = importlib.import_module("cli.router_management_client")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No config.yaml in the working directory, Pi's agent directory and the CLI's
    state in the test's own folder, and no port offset."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("VLLM_SR_PORT_OFFSET", raising=False)
    monkeypatch.delenv("VLLM_SR_API_KEY", raising=False)


@pytest.fixture
def gateway():
    """A gateway that answers a plain Chat Completions request for each model
    except those in refused, with the status given there."""
    refused: dict[str, tuple[int, dict]] = {}
    asked: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            asked.append(body["model"])
            status, reply = refused.get(
                body["model"],
                (
                    200,
                    {
                        "object": "chat.completion",
                        "choices": [
                            {"message": {"content": "ok"}, "finish_reason": "stop"}
                        ],
                    },
                ),
            )
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], refused, asked
    server.shutdown()


def _doc(port, decisions):
    return {
        "version": "v0.5",
        "listeners": [{"name": "public", "address": "0.0.0.0", "port": port}],
        "providers": {
            "models": [
                {"name": name, "backend_refs": [{"provider": "openai"}]}
                for name in ("alive", "dead", "other")
            ]
        },
        "recipes": [{"name": "default", "decisions": decisions}],
        "entrypoints": [
            {"model_names": ["vllm-sr/auto"], "recipe": "default", "default": True}
        ],
    }


def _decision(name, *models, block=False):
    decision = {"name": name, "modelRefs": [{"model": m} for m in models]}
    if block:
        decision["plugins"] = [
            {"type": "fast_response", "configuration": {"message": "no", "block": True}}
        ]
    return decision


def _serving(monkeypatch, doc):
    """The local Router's management API answers with doc as its configuration."""
    monkeypatch.setattr(
        client.RouterManagementClient,
        "get_config",
        lambda self: client.RouterResponse(payload=doc),
    )


def _connect(*args):
    return CliRunner().invoke(main, ["connect", "pi", "--dry-run", *args])


def test_with_no_configuration_and_no_router_it_says_how_to_start_one(monkeypatch):
    def unreachable(self):
        raise client.RouterManagementError("Router management API is not reachable")

    monkeypatch.setattr(client.RouterManagementClient, "get_config", unreachable)
    result = _connect()
    assert result.exit_code != 0
    assert "no local Router answers" in result.output
    assert "vllm-sr serve --recipe" in result.output


@pytest.mark.parametrize("field", ["api_keys", "api_key_files"])
def test_connect_rejects_removed_listener_keys_from_a_running_router(
    monkeypatch, field
):
    doc = _doc(8899, [])
    doc["listeners"][0][field] = ["legacy"]
    _serving(monkeypatch, doc)
    result = _connect()
    assert result.exit_code == 1, result.output
    assert f"listeners[0].{field} is removed" in result.output


def test_connect_checks_literal_aliases_from_the_running_router(monkeypatch):
    monkeypatch.setenv("MODEL_ALIAS", "different-model")
    doc = _doc(8899, [])
    doc["entrypoints"][0].update(
        model_names=["$MODEL_ALIAS"],
        client_auth={"type": "bearer_api_key", "api_key_envs": ["CLIENT_KEY"]},
    )
    _serving(monkeypatch, doc)
    result = _connect("--model", "$MODEL_ALIAS")
    assert result.exit_code == 1, result.output
    assert "takes an API key and $VLLM_SR_API_KEY is not set" in result.output


def test_it_refuses_a_router_still_in_setup(monkeypatch, gateway):
    port, _, _ = gateway
    doc = _doc(port, [_decision("d", "alive")])
    doc["setup"] = {"mode": True}
    _serving(monkeypatch, doc)
    result = _connect()
    assert result.exit_code != 0
    assert "is still in setup" in result.output and "Dashboard" in result.output


def test_it_refuses_a_decision_with_no_model_bound(monkeypatch, gateway):
    port, _, asked = gateway
    decisions = [
        _decision("plan", "alive"),
        _decision("review"),
        _decision("titles", "not-declared"),
        _decision("guard", block=True),  # answers by itself
    ]
    _serving(monkeypatch, _doc(port, decisions))
    result = _connect()
    assert result.exit_code != 0
    assert "2 of the 4 decisions vllm-sr/auto can take have no model bound" in (
        result.output
    )
    assert "review, titles" in result.output and "guard" not in result.output
    assert "Nothing was written" in result.output
    assert asked == []  # refused before any model was asked


def test_it_refuses_a_decision_whose_models_all_fail(monkeypatch, gateway):
    port, refused, asked = gateway
    refused["dead"] = (502, {"error": {"message": "upstream connect error"}})
    decisions = [_decision("plan", "dead", "alive"), _decision("review", "dead")]
    _serving(monkeypatch, _doc(port, decisions))
    result = _connect()
    assert result.exit_code != 0
    assert "1 of the 2 decisions vllm-sr/auto can take has no model that answers" in (
        result.output
    )
    assert "- review: dead:" in result.output and "HTTP 502" in result.output
    assert sorted(asked) == ["alive", "dead"]  # each model once


def test_a_router_whose_decisions_all_answer_is_connected(monkeypatch, gateway):
    port, _, asked = gateway
    decisions = [_decision("plan", "alive"), _decision("review", "other", "alive")]
    _serving(monkeypatch, _doc(port, decisions))
    result = _connect()
    assert result.exit_code == 0, result.output
    assert "each of the 2 decisions vllm-sr/auto can take has a model" in result.output
    assert (
        f"http://localhost:{port}/v1" in result.output
    )  # Pi's provider, from the Router
    assert sorted(asked) == ["alive", "other"]


def test_a_router_with_one_decision_says_so(monkeypatch, gateway):
    port, _, _ = gateway
    _serving(monkeypatch, _doc(port, [_decision("plan", "alive")]))
    result = _connect()
    assert result.exit_code == 0, result.output
    assert "the one decision vllm-sr/auto can take has a model" in result.output


def test_a_listener_that_takes_no_model_name_skips_the_one_by_one_check(
    monkeypatch, gateway
):
    port, refused, _ = gateway
    no = (403, {"error": {"code": "model_not_allowed", "message": "model_not_allowed"}})
    refused.update(alive=no, other=no)
    _serving(monkeypatch, _doc(port, [_decision("plan", "alive", "other")]))
    result = _connect()
    assert result.exit_code == 0, result.output
    assert "not checked one by one" in result.output


def test_a_configuration_file_is_checked_for_bindings_without_calls(gateway, tmp_path):
    port, _, asked = gateway
    path = tmp_path / "router.yaml"
    path.write_text(yaml.safe_dump(_doc(port, [_decision("review")])))
    result = _connect("--config", str(path))
    assert result.exit_code != 0
    assert "The one decision vllm-sr/auto can take has no model bound: review" in (
        result.output
    )
    path.write_text(yaml.safe_dump(_doc(port, [_decision("review", "dead")])))
    result = _connect("--config", str(path))
    assert result.exit_code == 0, result.output
    assert asked == []  # a file of yours is checked, not called


def test_decision_bindings_read_the_entrypoints_recipe_only():
    doc = _doc(8899, [_decision("plan", "alive")])
    doc["recipes"].append({"name": "other", "decisions": [_decision("x")]})
    bindings = rc.decision_bindings(doc, "vllm-sr/auto")
    assert [(b.name, b.models, b.answers_itself) for b in bindings] == [
        ("plan", ["alive"], False)
    ]


def test_a_recommended_model_not_bound_yet_is_no_binding(monkeypatch, gateway):
    """In setup a recipe holds its recommended models as facts only, with no
    backend_refs and no deployment, until each is bound."""
    port, _, asked = gateway
    doc = _doc(port, [_decision("plan", "recommended"), _decision("local", "served")])
    doc["providers"]["models"] += [
        {"name": "recommended", "catalog": "anthropic/claude-sonnet-5.5"},
        {"name": "served", "deployment": "primary"},
    ]
    assert [b.models for b in rc.decision_bindings(doc, "vllm-sr/auto")] == [
        [],
        ["served"],
    ]
    _serving(monkeypatch, doc)
    result = _connect()
    assert result.exit_code != 0
    assert "1 of the 2 decisions vllm-sr/auto can take has no model bound: plan" in (
        result.output
    )
    assert asked == []
