"""Pinned OpenAI clients reach the Router, which replays the codec's provider captures.

A row is one client, backend and operation. The replay server answers each
backend under its own API base path with the codec's captures, byte for byte,
so the Router's provider adapter and stream filters see what the provider sent
and the client sees what the Router made of it. The Router is a binary on this
host or a Router image in a container.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODEC_TESTDATA = ROOT / "src/semantic-router/pkg/protocolcodec/testdata"

BUFFERED_CHAT = "buffered-chat"
STREAMED_TOOL_CALL = "streamed-tool-call"
OPERATIONS = (BUFFERED_CHAT, STREAMED_TOOL_CALL)

ROUTER_READY_SECONDS = 60
CLIENT_SECONDS = 60
LOG_TAIL_CHARACTERS = 2000
# The stream error the Router raises for tool arguments that are not a JSON object.
ROUTER_STREAM_ERROR = "invalid_stream_tool_arguments"

# A Router container reaches the replay server on this host under the name a
# `vllm-sr serve` stack gives the host, so the server listens on every address.
CONTAINER_HOST = "host.docker.internal"
CONTAINER_REPLAY_BIND = "0.0.0.0"
# Where a Router image keeps its binary, and where its entrypoint reads the
# config of a stack started in standalone mode.
IMAGE_ROUTER_BINARY = "/usr/local/bin/router"
IMAGE_CONFIG = "/app/config.yaml"

# The questions the Ollama captures answer; OpenRouter's recorded tool turn
# answers the same weather question.
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
REQUESTS: dict[str, dict[str, Any]] = {
    BUFFERED_CHAT: {
        "messages": [{"role": "user", "content": "Say hello in one word."}],
    },
    STREAMED_TOOL_CALL: {
        "messages": [
            {"role": "user", "content": "What is the weather in Paris? Use the tool."}
        ],
        "tools": [WEATHER_TOOL],
        "stream_options": {"include_usage": True},
    },
}


@dataclass(frozen=True)
class Capture:
    """One provider reply in the codec testdata, or one named stream case of a golden file."""

    path: str
    case: str | None = None

    def body(self) -> bytes:
        data = (CODEC_TESTDATA / self.path).read_bytes()
        if self.case is None:
            return data
        for case in json.loads(data)["cases"]:
            if case["name"] == self.case:
                return "".join(case["stream"]["chunks"]).encode()
        raise KeyError(f"{self.path} has no stream case {self.case}")

    @property
    def source(self) -> str:
        location = (CODEC_TESTDATA / self.path).relative_to(ROOT).as_posix()
        return f"{location}#{self.case}" if self.case else location


@dataclass(frozen=True)
class Expected:
    finish_reason: str | None
    content: str | None = None
    tool_name: str | None = None
    tool_arguments: str | None = None


def stream_chunks(body: bytes) -> Iterator[dict[str, Any]]:
    """The JSON chunks of a Chat Completions stream, without comments or [DONE]."""
    for line in body.decode().splitlines():
        if line.startswith("data:"):
            data = line.removeprefix("data:").strip()
            if data != "[DONE]":
                yield json.loads(data)


def expected_chat(body: bytes) -> Expected:
    choice = json.loads(body)["choices"][0]
    return Expected(choice["finish_reason"], content=choice["message"]["content"])


def expected_tool_call(body: bytes) -> Expected:
    """The one tool call a client assembles from the stream's fragments."""
    names: dict[int, str] = {}
    arguments: dict[int, str] = {}
    finish_reason = None
    for chunk in stream_chunks(body):
        for choice in chunk.get("choices", []):
            for call in choice.get("delta", {}).get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name"):
                    names.setdefault(call["index"], function["name"])
                arguments[call["index"]] = arguments.get(call["index"], "") + (
                    function.get("arguments") or ""
                )
            finish_reason = choice.get("finish_reason") or finish_reason
    if len(names) != 1:
        raise ValueError(f"the capture streams {len(names)} tool calls, not one")
    [(index, name)] = names.items()
    return Expected(finish_reason, tool_name=name, tool_arguments=arguments[index])


def with_tool_arguments(body: bytes, arguments: str) -> bytes:
    """Replace the one stream fragment that carries tool arguments."""
    lines = body.decode().split("\n")
    replaced = 0
    for number, line in enumerate(lines):
        data = line.removeprefix("data:").strip()
        if not line.startswith("data:") or data == "[DONE]":
            continue
        chunk = json.loads(data)
        fragments = [
            call["function"]
            for choice in chunk.get("choices", [])
            for call in choice.get("delta", {}).get("tool_calls") or []
            if (call.get("function") or {}).get("arguments")
        ]
        for function in fragments:
            function["arguments"] = arguments
        if fragments:
            replaced += len(fragments)
            lines[number] = "data: " + json.dumps(chunk, separators=(",", ":"))
    if replaced != 1:
        raise ValueError(f"the capture has {replaced} tool-argument fragments, not one")
    return "\n".join(lines).encode()


@dataclass(frozen=True)
class Backend:
    """A provider the Router reaches through its own adapter, answered from captures.

    ``provider`` is the catalog provider ID that selects the Router's adapter,
    ``base_path`` the provider's API base path and ``model`` the model the
    captures were recorded with.
    """

    name: str
    provider: str
    base_path: str
    model: str
    chat: Capture
    tool_call: Capture
    malformed_arguments: str | None = None

    @property
    def route(self) -> str:
        return f"/{self.name}{self.base_path}/chat/completions"

    def capture(self, operation: str) -> Capture:
        return self.tool_call if operation == STREAMED_TOOL_CALL else self.chat

    def reply(self, operation: str) -> bytes:
        body = self.capture(operation).body()
        if operation == STREAMED_TOOL_CALL and self.malformed_arguments is not None:
            return with_tool_arguments(body, self.malformed_arguments)
        return body

    def expected(self, operation: str) -> Expected:
        if operation == STREAMED_TOOL_CALL:
            return expected_tool_call(self.reply(operation))
        return expected_chat(self.reply(operation))

    def request_problem(self, request: dict[str, Any]) -> str | None:
        if request.get("model") != self.model:
            return f"the {self.name} captures answer {self.model}, not {request.get('model')!r}"
        if request.get("stream") is not True:
            return None
        declared = [
            (tool.get("function") or {}).get("name")
            for tool in request.get("tools") or []
        ]
        wanted = self.expected(STREAMED_TOOL_CALL).tool_name
        if wanted not in declared:
            return f"the {self.name} capture calls {wanted}, which the request does not declare"
        return None


OLLAMA = Backend(
    name="ollama",
    provider="ollama",
    base_path="/v1",
    model="qwen3:0.6b",
    chat=Capture("providers/ollama-0.40.17-chat-text-out.json"),
    tool_call=Capture("providers/ollama-0.40.17-chat-tool-call-stream.sse"),
)
OPENROUTER = Backend(
    name="openrouter",
    provider="openrouter",
    base_path="/api/v1",
    model="google/gemma-4-31b-it",
    chat=Capture("contracts/openrouter-chat-response-in.json"),
    tool_call=Capture(
        "golden/capability/061-chat-openrouter-reasoning-details-stream-in.json",
        case="openrouter_gemini_recorded_tool_turn",
    ),
)
BACKENDS = (OLLAMA, OPENROUTER)
# The OpenRouter captures with an arguments fragment no JSON decoder reads: its
# streamed row must fail while its buffered row still passes.
MALFORMED_TOOL_ARGUMENTS = replace(
    OPENROUTER,
    name="openrouter-malformed-tool-arguments",
    malformed_arguments='{"city":Paris}',
)


def python_pin() -> str:
    for line in (HERE / "requirements.in").read_text().splitlines():
        name, separator, version = line.partition("==")
        if separator and name.strip() == "openai":
            return version.strip()
    raise ValueError("requirements.in does not pin openai")


def node_pin() -> str:
    return json.loads((HERE / "package.json").read_text())["dependencies"]["openai"]


@dataclass(frozen=True)
class Client:
    name: str
    package: str
    pinned_version: str
    command: tuple[str, ...]


CLIENTS = (
    Client(
        "openai-python",
        "openai",
        python_pin(),
        (sys.executable, str(HERE / "openai_python.py")),
    ),
    Client(
        "openai-node",
        "openai",
        node_pin(),
        (os.environ.get("CLIENT_MATRIX_NODE", "node"), str(HERE / "openai_node.mjs")),
    ),
)


@dataclass(frozen=True)
class Row:
    client: Client
    backend: Backend
    operation: str

    @property
    def name(self) -> str:
        return f"{self.client.name}/{self.backend.name}/{self.operation}"

    @property
    def control(self) -> bool:
        return self.backend.malformed_arguments is not None


ROWS = tuple(
    Row(client, backend, operation)
    for client in CLIENTS
    for backend in BACKENDS
    for operation in OPERATIONS
)
CONTROLS = tuple(
    Row(client, MALFORMED_TOOL_ARGUMENTS, operation)
    for client in CLIENTS
    for operation in OPERATIONS
)


@dataclass(frozen=True)
class Result:
    row: Row
    observation: dict[str, Any]
    problems: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.problems

    @property
    def error_code(self) -> str | None:
        return (self.observation.get("error") or {}).get("code")

    @property
    def held(self) -> bool:
        """Whether the row had the result it must have.

        A row and a buffered control pass. A streamed control fails: the
        pinned client raises the Router's stream error for the malformed
        fragment, and no other failure counts.
        """
        if self.row.control and self.row.operation == STREAMED_TOOL_CALL:
            pinned = self.observation.get("client_version") == (
                self.row.client.pinned_version
            )
            return pinned and self.error_code == ROUTER_STREAM_ERROR
        return self.passed

    def summary(self) -> str:
        return f"{self.row.name}: " + (
            "passed" if self.passed else "; ".join(self.problems)
        )

    def record(self, router_sha256: str) -> dict[str, Any]:
        """The row as release evidence: what ran, against which Router, and how."""
        return {
            "row": self.row.name,
            "client": self.row.client.name,
            "client_package": self.row.client.package,
            "client_version": self.observation.get("client_version"),
            "client_runtime": self.observation.get("runtime"),
            "backend": self.row.backend.name,
            "backend_provider": self.row.backend.provider,
            "operation": self.row.operation,
            "router_sha256": router_sha256,
            "obtained": "replayed",
            "capture": self.row.backend.capture(self.row.operation).source,
            "result": "passed" if self.passed else "failed",
            "problems": list(self.problems),
            "held": self.held,
        }


def parsed_object(arguments: str | None) -> dict[str, Any] | None:
    try:
        value = json.loads(arguments or "")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def problems(row: Row, observation: dict[str, Any]) -> Iterator[str]:
    version = observation.get("client_version")
    if version != row.client.pinned_version:
        yield f"ran {row.client.package} {version}, not the pinned {row.client.pinned_version}"
    error = observation.get("error")
    if error:
        yield f"the client raised {error['class']} ({error.get('code')}): {error.get('message')}"
        return
    expected = row.backend.expected(row.operation)
    if observation.get("finish_reason") != expected.finish_reason:
        yield f"finish_reason {observation.get('finish_reason')!r}, want {expected.finish_reason!r}"
    if row.operation == BUFFERED_CHAT:
        if observation.get("content") != expected.content:
            yield f"content {observation.get('content')!r}, want {expected.content!r}"
        return
    calls = observation.get("tool_calls") or []
    if len(calls) != 1:
        yield f"{len(calls)} tool calls, want 1"
        return
    call = calls[0]
    if not call.get("id"):
        yield "the tool call has no ID to answer it with"
    if call.get("name") != expected.tool_name:
        yield f"tool {call.get('name')!r}, want {expected.tool_name!r}"
    arguments = parsed_object(call.get("arguments"))
    if arguments is None:
        yield f"arguments {call.get('arguments')!r} are not a JSON object"
    elif arguments != parsed_object(expected.tool_arguments):
        yield f"arguments {call.get('arguments')!r}, want {expected.tool_arguments!r}"


def run(row: Row, router_url: str) -> Result:
    """Run one row's client in its own process, then check what it received."""
    case = {
        "base_url": f"{router_url}/v1",
        "model": row.backend.name,
        "operation": row.operation,
        "request": REQUESTS[row.operation],
    }
    try:
        completed = subprocess.run(
            row.client.command,
            input=json.dumps(case),
            capture_output=True,
            text=True,
            timeout=CLIENT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return Result(
            row, {}, (f"{row.client.name} did not finish within {CLIENT_SECONDS}s",)
        )
    except OSError as error:
        return Result(row, {}, (f"{row.client.name} could not start: {error}",))
    if completed.returncode:
        stderr = completed.stderr[-LOG_TAIL_CHARACTERS:]
        return Result(
            row, {}, (f"{row.client.name} exited {completed.returncode}: {stderr}",)
        )
    try:
        observation = json.loads(completed.stdout)
    except json.JSONDecodeError:
        output = completed.stdout[-LOG_TAIL_CHARACTERS:]
        return Result(row, {}, (f"{row.client.name} wrote no JSON: {output!r}",))
    if not isinstance(observation, dict):
        return Result(row, {}, (f"{row.client.name} wrote {observation!r}",))
    return Result(row, observation, tuple(problems(row, observation)))


class ReplayServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, backends: Sequence[Backend], host: str = "127.0.0.1") -> None:
        super().__init__((host, 0), ReplayHandler)
        self.routes = {backend.route: backend for backend in backends}

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def address(self) -> str:
        host, port = self.server_address[:2]
        return f"{host}:{port}"


class ReplayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ReplayServer

    def do_POST(self) -> None:
        backend = self.server.routes.get(self.path)
        if backend is None:
            self.send_error_body(
                HTTPStatus.NOT_FOUND, f"no captures are served at {self.path}"
            )
            return
        request = json.loads(
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
        )
        problem = backend.request_problem(request)
        if problem:
            self.send_error_body(HTTPStatus.BAD_REQUEST, problem)
            return
        streamed = request.get("stream") is True
        body = backend.reply(STREAMED_TOOL_CALL if streamed else BUFFERED_CHAT)
        self.send_body(
            HTTPStatus.OK, "text/event-stream" if streamed else "application/json", body
        )

    def send_error_body(self, status: HTTPStatus, message: str) -> None:
        error = {"error": {"message": message, "type": "invalid_request_error"}}
        self.send_body(status, "application/json", json.dumps(error).encode())

    def send_body(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """The Router's log records each provider call; keep the test output to rows."""


@contextmanager
def replay(
    backends: Sequence[Backend], host: str = "127.0.0.1"
) -> Iterator[ReplayServer]:
    server = ReplayServer(backends, host)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def router_config(port: int, replay_address: str, backends: Sequence[Backend]) -> dict:
    """One standalone listener, and one model per backend that names its provider."""
    return {
        "version": "v0.5",
        "listeners": [
            {
                "name": "client-matrix",
                "address": "127.0.0.1",
                "port": port,
                "timeout": "30s",
            }
        ],
        "providers": {
            "models": [
                {
                    "name": backend.name,
                    "provider_model_id": backend.model,
                    "backend_refs": [
                        {
                            "name": backend.name,
                            "provider": backend.provider,
                            "endpoint": f"{replay_address}/{backend.name}{backend.base_path}",
                            "protocol": "http",
                        }
                    ],
                }
                for backend in backends
            ]
        },
        "recipes": [],
        "global": {
            "services": {
                "response_api": {"enabled": False},
                "observability": {"tracing": {"enabled": False}},
            }
        },
    }


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wait_ready(url: str, exited: Callable[[], str | None]) -> None:
    """Poll the Router until it is ready; ``exited`` says why it stopped, if it did."""
    direct = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + ROUTER_READY_SECONDS
    while time.monotonic() < deadline:
        failure = exited()
        if failure:
            raise RuntimeError(failure)
        try:
            with direct.open(url, timeout=2) as response:
                if response.status == HTTPStatus.OK:
                    return
        except (OSError, URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"the Router was not ready within {ROUTER_READY_SECONDS}s")


@contextmanager
def standalone_router(
    binary: Path, replay_address: str, backends: Sequence[Backend], log: Path
) -> Iterator[str]:
    """Run the Router binary in standalone mode in a scratch directory; yield its URL."""
    with tempfile.TemporaryDirectory(prefix="client-matrix-") as workdir:
        port = free_port()
        config = Path(workdir) / "config.yaml"
        config.write_text(
            json.dumps(router_config(port, replay_address, backends), indent=2)
        )
        with log.open("w") as output:
            process = subprocess.Popen(
                [
                    str(binary),
                    f"-config={config}",
                    "-gateway=standalone",
                    "-enable-api=false",
                    "-metrics-port=0",
                ],
                cwd=workdir,
                stdout=output,
                stderr=subprocess.STDOUT,
            )

            def exited() -> str | None:
                if process.poll() is None:
                    return None
                tail = log.read_text()[-LOG_TAIL_CHARACTERS:]
                return f"the Router exited {process.returncode}:\n{tail}"

            try:
                url = f"http://127.0.0.1:{port}"
                wait_ready(f"{url}/ready", exited)
                yield url
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def docker(*arguments: str) -> str:
    """Run one docker command and return what it printed."""
    completed = subprocess.run(
        ["docker", *arguments], capture_output=True, text=True, check=False
    )
    if completed.returncode:
        output = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"docker {' '.join(arguments[:2])} failed: {output}")
    return completed.stdout


def container_name() -> str:
    return f"client-matrix-{uuid.uuid4().hex[:12]}"


def remove_container(name: str) -> None:
    subprocess.run(["docker", "rm", "--force", name], capture_output=True, check=False)


def container_logs(name: str) -> str:
    completed = subprocess.run(
        ["docker", "logs", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return completed.stdout


def container_exited(name: str) -> str | None:
    state = json.loads(docker("inspect", "--format", "{{json .State}}", name))
    if state.get("Running"):
        return None
    tail = container_logs(name)[-LOG_TAIL_CHARACTERS:]
    return f"the Router container exited {state.get('ExitCode')}:\n{tail}"


@contextmanager
def container_router(
    image: str, replay_port: int, backends: Sequence[Backend], log: Path
) -> Iterator[str]:
    """Run a Router image through its entrypoint in standalone mode; yield its URL.

    The entrypoint takes the config path a ``vllm-sr serve`` stack passes, and
    VLLM_SR_GATEWAY=standalone has it start the Router with
    -listener-address=0.0.0.0, so the listener binds every container address.
    As in a serve stack, the config's loopback listener address then decides
    only the host publication. The config is copied into the container, so the
    Docker daemon needs no access to this host's files.
    """
    port = free_port()
    name = container_name()
    config = router_config(port, f"{CONTAINER_HOST}:{replay_port}", backends)
    with tempfile.TemporaryDirectory(prefix="client-matrix-") as workdir:
        path = Path(workdir) / "config.yaml"
        path.write_text(json.dumps(config, indent=2))
        docker(
            "create",
            "--name",
            name,
            f"--add-host={CONTAINER_HOST}:host-gateway",
            "--publish",
            f"127.0.0.1:{port}:{port}",
            "--env",
            "VLLM_SR_GATEWAY=standalone",
            image,
            IMAGE_CONFIG,
        )
        try:
            docker("cp", str(path), f"{name}:{IMAGE_CONFIG}")
            docker("start", name)
            url = f"http://127.0.0.1:{port}"
            wait_ready(f"{url}/ready", lambda: container_exited(name))
            yield url
        finally:
            log.write_text(container_logs(name))
            remove_container(name)


def image_file_sha256(image: str, path: str) -> str:
    """SHA-256 of one file in an image, copied out of a container that never starts."""
    name = container_name()
    docker("create", "--name", name, image)
    try:
        with tempfile.TemporaryDirectory(prefix="client-matrix-") as workdir:
            copy = Path(workdir) / Path(path).name
            docker("cp", "--follow-link", f"{name}:{path}", str(copy))
            return sha256(copy)
    finally:
        remove_container(name)


@dataclass(frozen=True)
class RouterBinary:
    """A Router binary the clients reach on this host."""

    path: Path

    def identity(self) -> dict[str, Any]:
        return {"artifact": self.path.name, "sha256": sha256(self.path)}

    @contextmanager
    def serve(self, backends: Sequence[Backend], log: Path) -> Iterator[str]:
        with (
            replay(backends) as server,
            standalone_router(self.path, server.address, backends, log) as url,
        ):
            yield url


@dataclass(frozen=True)
class RouterImage:
    """A Router image the clients reach in a container on this host's Docker."""

    reference: str

    def identity(self) -> dict[str, Any]:
        """The image as Docker holds it, and the SHA-256 of the Router binary inside."""
        [image] = json.loads(docker("image", "inspect", self.reference))
        return {
            "artifact": self.reference,
            "image_id": image["Id"],
            "repo_digests": image.get("RepoDigests") or [],
            "platform": f"{image['Os']}/{image['Architecture']}",
            "sha256": image_file_sha256(self.reference, IMAGE_ROUTER_BINARY),
        }

    @contextmanager
    def serve(self, backends: Sequence[Backend], log: Path) -> Iterator[str]:
        with (
            replay(backends, CONTAINER_REPLAY_BIND) as server,
            container_router(self.reference, server.port, backends, log) as url,
        ):
            yield url


def report(results: Sequence[Result], router: dict[str, Any]) -> dict[str, Any]:
    """The matrix rows, then the control rows with the result each must have."""
    rows, controls = [], []
    for result in results:
        record = result.record(router["sha256"])
        if not result.row.control:
            rows.append(record)
        elif result.row.operation == STREAMED_TOOL_CALL:
            controls.append(
                {
                    **record,
                    "expected_result": "failed",
                    "expected_error": ROUTER_STREAM_ERROR,
                }
            )
        else:
            controls.append({**record, "expected_result": "passed"})
    return {"router": router, "rows": rows, "controls": controls}
