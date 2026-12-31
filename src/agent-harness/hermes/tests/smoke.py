"""Opt-in Hermes CLI smoke test. Uses a disposable profile and loopback models."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
PARENT = "fixture-parent"
LIGHT = "fixture-light"
STRONG = "fixture-strong"
BACKUP = "fixture-backup"
MAX_PORT = 65535
LOOKUP = "Find the value of the port key in config.yaml."
ANALYSIS = (
    "Diagnose a race condition that causes simultaneous retries to overwrite newer "
    "results across services and design a fix that preserves ordering and idempotency."
)
FAILURE = "Run the failing decision fixture."
SKILL = "vsr-example"


def _call(tool, **args):
    return {
        "id": f"call_{tool}",
        "type": "function",
        "function": {"name": tool, "arguments": json.dumps(args)},
    }


class RecordingProvider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value, stream=False, status=200):
        body = json.dumps(value)
        if stream:
            body = f"data: {body}\n\ndata: [DONE]\n\n"
        data = body.encode()
        self.send_response(status)
        self.send_header(
            "Content-Type", "text/event-stream" if stream else "application/json"
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send(
            {
                "object": "list",
                "data": [
                    {
                        "id": name,
                        "object": "model",
                        "owned_by": "local",
                        "context_length": 100000,
                    }
                    for name in (PARENT, LIGHT, STRONG, BACKUP)
                ],
            }
        )

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/decisions":
            goal = body["state"]
            self.server.decisions.append(goal)
            if goal == FAILURE:
                self.send_error(503)
                return
            self.send(
                {
                    "answers": {
                        "difficulty": {
                            "type": "choice",
                            "choice": "light" if goal == LOOKUP else "strong",
                            "confidence": 0.95,
                            "input_coverage": "complete",
                        }
                    }
                }
            )
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        messages = body["messages"]
        model = body["model"]
        # Identify the task independently of the model and the arrival order.
        users = [str(m["content"]) for m in messages if m["role"] == "user"]
        goal = next((g for g in self.server.goals if any(g in u for u in users)), None)
        tools = {t["function"]["name"] for t in body.get("tools", [])}
        call = None
        if tools:
            self.server.models[goal].append(model)
            if self.server.reject_light and model == LIGHT:
                self.send(
                    {
                        "error": {
                            "message": "Fixture quota exhausted",
                            "code": "insufficient_quota",
                            "type": "insufficient_quota",
                        }
                    },
                    status=402,
                )
                return
        if not tools:
            pass  # Hermes may also generate a title.
        elif messages[-1]["role"] == "tool":
            self.server.followups[goal] = json.loads(messages[-1]["content"])
        elif goal is None:
            self.server.delegation_schema = next(
                item["function"]
                for item in body["tools"]
                if item["function"]["name"] == "delegate_task"
            )
            call = _call(
                "delegate_task",
                tasks=[
                    {"goal": g, "context": "not for classification"}
                    for g in self.server.goals
                ],
            )
        else:
            call = _call("skill_view", name=SKILL)

        stream = body.get("stream", False)
        reply = {"role": "assistant", "content": None if call else "Fixture complete."}
        if call:
            if stream:
                call["index"] = 0
            reply["tool_calls"] = [call]
        self.send(
            {
                "id": "chatcmpl-fixture",
                "model": model,
                "created": int(time.time()),
                "object": "chat.completion.chunk" if stream else "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "delta" if stream else "message": reply,
                        "finish_reason": "tool_calls" if call else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                },
            },
            stream,
        )


def _run(home, url, endpoint, backend, reject_light):
    profile = home / ".hermes"
    if backend is not None:
        (profile / "plugins").mkdir(parents=True)
        (profile / "plugins" / "vsr").symlink_to(PLUGIN, target_is_directory=True)
    skill = profile / "skills" / SKILL / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        f"---\nname: {SKILL}\ndescription: A local exercise.\n---\nReturn OK.\n"
    )
    config = {
        "plugins": {"enabled": ["vsr"] if backend is not None else []},
        "model": {
            "provider": "custom",
            "base_url": url,
            "default": PARENT,
            "context_length": 100000,
        },
        "delegation": {
            "backend": backend or "default",
            "max_concurrent_children": 2,
            "backends": {
                "vsr": {
                    "endpoint": endpoint,
                    "light": {"model": LIGHT, "reasoning_effort": "low"},
                    "strong": {"model": STRONG, "reasoning_effort": "high"},
                }
            },
        },
        "memory": {"memory_enabled": False, "user_profile_enabled": False},
        "gateway": {"unmanaged_idle_exit_seconds": 2},
    }
    if reject_light:
        config["delegation"]["fallback_providers"] = [
            {
                "provider": "custom",
                "model": BACKUP,
                "base_url": url,
                "api_key": "fixture",
            }
        ]
    (profile / "config.yaml").write_text(json.dumps(config))
    env = {
        "HOME": str(home),
        "HERMES_HOME": str(profile),
        "PATH": os.environ["PATH"],
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "UV_OFFLINE": "1",
        "HERMES_NO_AUTO_UPDATE": "1",
        "OPENAI_API_KEY": "fixture",
        "OPENAI_BASE_URL": url,
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    subprocess.run(
        [
            "hermes",
            "chat",
            "--cli",
            "-Q",
            "-q",
            "Dispatch the fixture batch",
            "--provider",
            "custom",
            "--base-url",
            url,
            "--api-key",
            "fixture",
            "-m",
            PARENT,
            "-t",
            "delegation,skills",
            "--max-turns",
            "6",
        ],
        cwd=home,
        env=env,
        timeout=90,
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )


def exercise(name, goals, expected, *, backend="vsr", cpu_port=None):
    routed = backend == "vsr"
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(
        ("127.0.0.1", 0), RecordingProvider
    ) as server:
        server.goals = goals
        server.reject_light = BACKUP in expected
        server.models = defaultdict(list)
        server.decisions = []
        server.followups = {}
        url = f"http://127.0.0.1:{server.server_port}/v1"
        endpoint = f"http://127.0.0.1:{cpu_port or server.server_port}/v1/decisions"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            _run(Path(tmp), url, endpoint, backend, server.reject_light)
        finally:
            server.shutdown()
            # Keep the disposable profile alive until its gateway exits. Hermes
            # re-reads the idle timeout and would fall back to ten minutes if
            # the configuration disappeared as soon as the CLI returned.
            deadline = time.monotonic() + 20
            while (Path(tmp) / ".hermes" / "gateway.pid").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{name}: disposable Hermes gateway still running"
                    )
                time.sleep(0.2)
        if not cpu_port:
            assert server.decisions == (goals if routed else []), name
        description = server.delegation_schema["description"]
        assert ("vSR" in description) == routed, name
        if routed:
            assert "goal" in description and "context" in description, name
            assert all(
                value not in description for value in (LIGHT, STRONG, endpoint)
            ), name
        assert server.models[None] == [PARENT, PARENT], name
        results = server.followups[None]["results"]
        assert sorted(r["task_index"] for r in results) == list(range(len(goals))), name
        for entry in results:
            index = entry["task_index"]
            goal = goals[index]
            model = expected[index]
            assert entry["status"] == "completed", (name, index)
            requests = [LIGHT, BACKUP, BACKUP] if model == BACKUP else [model, model]
            assert server.models[goal] == requests, (
                name,
                index,
                server.models[goal],
            )
            assert server.followups[goal]["success"] is True, (name, index)
            if routed:
                receipt = entry["route"]
                assert entry["exit_reason"] == "completed", (name, index)
                assert entry["truncated"] is False, (name, index)
                assert receipt["backend"] == "vsr" and receipt["model"] == model
                assert receipt.get("fallback_activated", False) is (model == BACKUP)
                if model != BACKUP:
                    assert receipt["reasoning_effort"] == (
                        "low" if model == LIGHT else "high"
                    )
                intended = LIGHT if model == BACKUP else model
                tier = "light" if intended == LIGHT else "strong"
                suffix = " (default, HTTP 503)" if goal == FAILURE else ""
                assert receipt["label"] == f"{tier} -> {intended}{suffix}", (
                    name,
                    index,
                    receipt,
                )
            else:
                assert "route" not in entry
        print(f"{name} passed. Children {expected}, parent {PARENT}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-port", type=int, help="Test with vllm-srun on this loopback port"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that the smoke assertions are active")
    if args.cpu_port is not None and not 0 < args.cpu_port <= MAX_PORT:
        parser.error("Use a valid loopback port")
    if not shutil.which("hermes"):
        parser.error("Hermes v1.1.2 must be on PATH")
    if args.cpu_port:
        exercise("CPU", [LOOKUP, ANALYSIS], [LIGHT, STRONG], cpu_port=args.cpu_port)
        exercise(
            "CPU short diagnosis and explicit lookup",
            [
                "为什么乱序写入会丢列?",
                "Read the two integers replicas, then batch, for prod in the executor configuration.",
            ],
            [STRONG, LIGHT],
            cpu_port=args.cpu_port,
        )
        exercise(
            "CPU recipe lookup and hardware analysis",
            [
                "Read the exact INT4 model_id from the MOBIUS-1 Flash recipe.",
                "Compare the two deployment recipes with the runtime memory requirements, "
                "explain which decision model fits an 8 GiB laptop, and identify what "
                "remains unverified.",
            ],
            [LIGHT, STRONG],
            cpu_port=args.cpu_port,
        )
    else:
        exercise("forward", [LOOKUP, ANALYSIS], [LIGHT, STRONG])
        exercise("reverse", [ANALYSIS, LOOKUP], [STRONG, LIGHT])
        exercise("one unavailable decision", [FAILURE, LOOKUP], [STRONG, LIGHT])
        exercise("Hermes provider fallback", [LOOKUP, ANALYSIS], [BACKUP, STRONG])
        exercise(
            "default backend", [LOOKUP, ANALYSIS], [PARENT, PARENT], backend="default"
        )
        exercise("disabled", [LOOKUP, ANALYSIS], [PARENT, PARENT], backend=None)
