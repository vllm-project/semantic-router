"""Run two delegated tasks in a disposable Hermes chat with scripted local models."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
GOALS = (
    "Read the HTTP port from config.yaml",
    "Investigate why concurrent retries produce duplicate writes",
)
MODELS = ("demo-parent", "demo-light", "demo-strong")
TOOL_LIMIT = 4
MAX_REQUEST_BYTES = 2_000_000
GUIDE = "Scripted demo. Try /vsr status or type demo to delegate the two example goals."


def choice(goal):
    # Unscripted goals deliberately exercise the default route.
    return ("strong" if goal == GOALS[1] else "light", 0.95 if goal in GOALS else 0.25)


def tool(name, args, stream):
    call = {
        "id": "call_" + uuid.uuid4().hex[:14],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    if stream:
        call["index"] = 0
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def reply(text):
    return {"role": "assistant", "content": text}


def script(model, messages, stream, tools):
    last = messages[-1] if messages else {}
    body = str(last.get("content", ""))
    if model == MODELS[0]:
        if last.get("role") == "tool":
            try:
                entries = json.loads(body)["results"]
                by_index = {item["task_index"]: item for item in entries}
                first, second = by_index[0], by_index[1]
                if (
                    len(entries) == len(GOALS)
                    and first["exit_reason"] == first["status"] == "completed"
                    and first["truncated"] is False
                    and "8801" in first["summary"]
                    and second["exit_reason"] == "max_iterations"
                    and second["truncated"] is True
                ):
                    return reply(
                        "Batch returned. The port is 8801. The audit is unfinished. Run /vsr."
                    )
            except (KeyError, TypeError, ValueError):
                pass
            return reply("The sample result differed. Check /vsr and /vsr details.")
        if body.strip().casefold() == "demo" and "delegate_task" in tools:
            return tool(
                "delegate_task",
                {
                    "tasks": [
                        {
                            "goal": GOALS[0],
                            "context": "Read sample 0 for the HTTP port.",
                        },
                        {
                            "goal": GOALS[1],
                            "context": "Audit samples 1 through 6 in order.",
                        },
                    ],
                },
                stream,
            )
        return reply(GUIDE)
    # Follow the task rather than assuming that the expected model was selected.
    turns = [str(m.get("content")) for m in messages if m.get("role") == "user"]
    results = [str(m.get("content")) for m in messages if m.get("role") == "tool"]
    lookup = any(GOALS[0] in t or "Read sample 0" in t for t in turns)
    audit = any(GOALS[1] in t or "Audit samples" in t for t in turns)
    if lookup == audit:
        return reply("Demo task not recognized.")
    if lookup and results:
        return reply(
            "The HTTP port is 8801." if "8801" in results[0] else "No port found."
        )
    if len(results) >= TOOL_LIMIT or "skill_view" not in tools:
        return reply("The audit is unfinished. The last two samples still need review.")
    sample = 0 if lookup else 1 + len(results)
    return tool("skill_view", {"name": f"vsr-sample-{sample}"}, stream)


class LocalModels(BaseHTTPRequestHandler):
    """Loopback only. No request logs, file access, forwarding or external clients."""

    timeout = 5

    def log_message(self, *args):
        pass

    def respond(self, obj, stream=False, status=200):
        text = json.dumps(obj)
        data = (f"data: {text}\n\ndata: [DONE]\n\n" if stream else text).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type", "text/event-stream" if stream else "application/json"
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/v1/models":
            return self.respond({}, status=404)
        data = [
            {"id": m, "object": "model", "owned_by": "demo", "context_length": 100000}
            for m in MODELS
        ]
        self.respond({"object": "list", "data": data})

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                return self.respond({}, status=413)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                return self.respond({}, status=400)
            if self.path == "/v1/decisions":
                goal = str(data.get("state", "")).strip()
                tier, confidence = choice(goal)
                self.respond(
                    {
                        "answers": {
                            "difficulty": {
                                "type": "choice",
                                "choice": tier,
                                "input_coverage": "complete",
                                "confidence": confidence,
                            }
                        }
                    }
                )
                return
            model = data.get("model")
            if self.path != "/v1/chat/completions" or model not in MODELS:
                return self.respond({}, status=404)
            stream = bool(data.get("stream"))
            tools = [t["function"]["name"] for t in data.get("tools") or []]
            msg = script(model, data.get("messages") or [], stream, tools)
            self.respond(
                {
                    "id": "chatcmpl-" + uuid.uuid4().hex[:14],
                    "object": "chat.completion.chunk" if stream else "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta" if stream else "message": msg,
                            "finish_reason": (
                                "tool_calls" if "tool_calls" in msg else "stop"
                            ),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 25,
                        "total_tokens": 75,
                    },
                },
                stream,
            )
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            self.respond({}, status=400)


def config(url):
    route = {
        "endpoint": url + "/decisions",
        "decision_model": "scripted-router",
        "min_confidence": 0.5,
        "timeout_seconds": 2,
        "default": "strong",
        "light": {"model": MODELS[1]},
        "strong": {"model": MODELS[2]},
    }
    return {
        "plugins": {"enabled": ["vsr"]},
        "tools": {"tool_search": {"enabled": "off"}},
        "telemetry": {"shared_metrics": {"enabled": False, "send": False}},
        "model": {
            "provider": "custom",
            "base_url": url,
            "default": MODELS[0],
            "context_length": 100000,
            "streaming": False,
        },
        "delegation": {
            "backend": "vsr",
            "gateway_mode": "inline",
            "max_iterations": TOOL_LIMIT,
            "max_concurrent_children": 2,
            "backends": {"vsr": route},
        },
        "gateway": {"unmanaged_idle_exit_seconds": 2},
        "memory": {"memory_enabled": False, "user_profile_enabled": False},
        "auxiliary": {
            "title_generation": {"enabled": False, "model_upgrade_enabled": False}
        },
        "compression": {"enabled": False},
        "display": {"streaming": False},
    }


def run(cli, sandbox, url):
    home = sandbox / "home"
    profile = home / ".hermes"
    work = sandbox / "chat"
    work.mkdir()
    (profile / "plugins").mkdir(parents=True)
    (profile / "plugins/vsr").symlink_to(PLUGIN, target_is_directory=True)
    # Give real Hermes skill_view calls only the synthetic records used here.
    for index in range(7):
        name = f"vsr-sample-{index}"
        skill = profile / "skills" / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        sample = "http: {port: 8801}" if not index else f"Worker trace {index} of 6."
        skill.write_text(
            f"---\nname: {name}\ndescription: Demo record.\n---\n{sample}\n"
        )
    (profile / "config.yaml").write_text(json.dumps(config(url)))
    # Use a fresh home, a fresh working directory and an explicit environment allowlist.
    env = {
        "HOME": str(home),
        "HERMES_HOME": str(profile),
        "TMPDIR": str(sandbox),
        "PATH": os.pathsep.join(p for p in os.get_exec_path() if os.path.isabs(p)),
        "SHELL": "/bin/bash",
        "LANG": "C.UTF-8",
        "TERM": os.getenv("TERM", "xterm-256color"),
        "HISTFILE": os.devnull,
        "PROMPT_TOOLKIT_NO_CPR": "1",
        "HERMES_NO_AUTO_UPDATE": "1",
        "HERMES_DISABLE_LAZY_INSTALLS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_LAZY_FETCH": "1",
        "UV_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "NO_PROXY": "127.0.0.1,localhost",
        "OPENAI_API_KEY": "demo-only",
        "OPENAI_BASE_URL": url,
    }
    check = subprocess.run(
        [cli, "plugins", "validate", str(PLUGIN), "--require-sdk"],
        env=env,
        cwd=work,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if check.returncode:
        print("Hermes could not validate this plugin. See README.md for compatibility.")
        return check.returncode
    cmd = [
        cli,
        "chat",
        "--cli",
        "--provider",
        "custom",
        "--base-url",
        url,
        "--api-key",
        "demo-only",
        "-m",
        MODELS[0],
        "-t",
        "delegation,skills",
        "--max-turns",
        "6",
    ]
    try:
        return subprocess.run(cmd, cwd=work, env=env, check=False).returncode
    finally:
        for _ in range(48):
            if not (profile / "gateway.pid").exists():
                break
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cli = shutil.which("hermes")
    if not cli:
        parser.error(
            "Hermes Agent is required. Make sure 'hermes' is on PATH in this shell."
        )
    if not sys.platform.startswith("linux") or sys.version_info < (3, 10):
        parser.error("Use Linux or WSL with Python 3.10+ for the demo.")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("Run this command in an interactive terminal.")
    if not (PLUGIN / "plugin.yaml").is_file():
        parser.error("Run the demo from a complete plugin checkout.")
    print("Quick demo | Temporary Hermes profile | Scripted decisions and replies")
    print("Use sample text only. Enter the following one line at a time:\n")
    print("/vsr\n/vsr status\n/vsr doctor")
    for goal in GOALS:
        print("/vsr preview", goal)
    print(
        "demo\n\nAfter the reply, enter /vsr. Try /vsr details for skill counts. Leave with /exit.",
        flush=True,
    )
    with (
        tempfile.TemporaryDirectory(prefix="hermes-vsr-") as folder,
        ThreadingHTTPServer(("127.0.0.1", 0), LocalModels) as server,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = run(
                str(Path(cli).absolute()),
                Path(folder).resolve(),
                f"http://127.0.0.1:{server.server_port}/v1",
            )
        except subprocess.TimeoutExpired:
            parser.error(
                "Hermes plugin validation timed out. Check your Hermes installation."
            )
        finally:
            server.shutdown()
    print("Closed the vSR demo and removed its temporary profile.")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
