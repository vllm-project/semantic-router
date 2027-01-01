"""Deterministic offline OpenAI-compatible mock upstream for durable agent correlation."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_HTTP_ERROR_STATUS_MIN = 400


@dataclass(frozen=True)
class UpstreamRequestRecord:
    """Content-free summary of an HTTP request received by the mock upstream."""

    seq: int
    model: str
    stream: bool
    traceparent: str | None
    request_id: str | None
    has_tool_result: bool
    message_count: int


@dataclass
class MockAction:
    """Instruction returned by a scenario handler for one upstream attempt."""

    status_code: int = 200
    content: str = "ack"
    tool_call: dict[str, Any] | None = None
    prompt_tokens: int = 24
    completion_tokens: int = 8
    delay_s: float = 0.0
    stall_after_first_chunk_s: float = 0.0
    error_message: str = "upstream unavailable"
    headers: dict[str, str] = field(default_factory=dict)


ScenarioFn = Callable[[UpstreamRequestRecord, dict[str, Any]], MockAction]


class MockOpenAIUpstream:
    """Loopback HTTP server speaking OpenAI `/v1/chat/completions` JSON + SSE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: list[UpstreamRequestRecord] = []
        self._scenario: ScenarioFn = lambda _rec, _body: MockAction()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                pass

            def do_POST(self) -> None:
                if not self.path.startswith("/v1/chat/completions"):
                    self.send_error(404)
                    return
                length = int(self.headers.get("content-length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                messages = body.get("messages") or []
                has_tool_result = any(m.get("role") == "tool" for m in messages)
                stream = bool(body.get("stream"))
                with parent._lock:
                    seq = len(parent._requests) + 1
                    rec = UpstreamRequestRecord(
                        seq=seq,
                        model=str(body.get("model") or ""),
                        stream=stream,
                        traceparent=self.headers.get("traceparent"),
                        request_id=self.headers.get("x-request-id"),
                        has_tool_result=has_tool_result,
                        message_count=len(messages),
                    )
                    parent._requests.append(rec)
                    scenario = parent._scenario

                action = scenario(rec, body)
                if action.delay_s > 0:
                    time.sleep(action.delay_s)

                if action.status_code >= _HTTP_ERROR_STATUS_MIN:
                    err_bytes = json.dumps(
                        {
                            "error": {
                                "message": action.error_message,
                                "type": "server_error",
                                "code": str(action.status_code),
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(action.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    for k, v in action.headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return

                if not stream:
                    msg: dict[str, Any] = {"role": "assistant"}
                    finish_reason = "stop"
                    if action.tool_call is not None:
                        finish_reason = "tool_calls"
                        msg["content"] = None
                        msg["tool_calls"] = [
                            {
                                "id": action.tool_call.get("id", "call_1"),
                                "type": "function",
                                "function": {
                                    "name": action.tool_call["name"],
                                    "arguments": json.dumps(
                                        action.tool_call.get("arguments", {})
                                    ),
                                },
                            }
                        ]
                    else:
                        msg["content"] = action.content
                    payload = json.dumps(
                        {
                            "id": f"chatcmpl-mock-{rec.seq}",
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": rec.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": action.prompt_tokens,
                                "completion_tokens": action.completion_tokens,
                                "total_tokens": (
                                    action.prompt_tokens + action.completion_tokens
                                ),
                            },
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    for k, v in action.headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                # SSE streaming response
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                for k, v in action.headers.items():
                    self.send_header(k, v)
                self.end_headers()
                try:
                    if action.tool_call is not None:
                        chunks = [
                            {
                                "id": f"chatcmpl-mock-{rec.seq}",
                                "object": "chat.completion.chunk",
                                "model": rec.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": action.tool_call.get(
                                                        "id", "call_1"
                                                    ),
                                                    "type": "function",
                                                    "function": {
                                                        "name": action.tool_call[
                                                            "name"
                                                        ],
                                                        "arguments": json.dumps(
                                                            action.tool_call.get(
                                                                "arguments", {}
                                                            )
                                                        ),
                                                    },
                                                }
                                            ],
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            },
                            {
                                "id": f"chatcmpl-mock-{rec.seq}",
                                "object": "chat.completion.chunk",
                                "model": rec.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                            },
                        ]
                    else:
                        chunks = [
                            {
                                "id": f"chatcmpl-mock-{rec.seq}",
                                "object": "chat.completion.chunk",
                                "model": rec.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "content": action.content,
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            },
                            {
                                "id": f"chatcmpl-mock-{rec.seq}",
                                "object": "chat.completion.chunk",
                                "model": rec.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "stop",
                                    }
                                ],
                            },
                        ]

                    self.wfile.write(f"data: {json.dumps(chunks[0])}\n\n".encode())
                    self.wfile.flush()
                    if action.stall_after_first_chunk_s > 0:
                        time.sleep(action.stall_after_first_chunk_s)
                    self.wfile.write(f"data: {json.dumps(chunks[1])}\n\n".encode())
                    usage_chunk = {
                        "id": f"chatcmpl-mock-{rec.seq}",
                        "object": "chat.completion.chunk",
                        "model": rec.model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": action.prompt_tokens,
                            "completion_tokens": action.completion_tokens,
                            "total_tokens": (
                                action.prompt_tokens + action.completion_tokens
                            ),
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._server.server_port)

    @property
    def endpoint(self) -> str:
        return f"127.0.0.1:{self.port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)

    def set_scenario(self, fn: ScenarioFn) -> None:
        with self._lock:
            self._scenario = fn

    def clear_requests(self) -> None:
        with self._lock:
            self._requests.clear()

    def requests(self) -> list[UpstreamRequestRecord]:
        with self._lock:
            return list(self._requests)
