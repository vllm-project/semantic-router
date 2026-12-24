"""Minimal OpenAI-compatible target used for protocol smoke without Docker."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CANNED_REPLY = "A"
USAGE = {
    "prompt_tokens": 8,
    "completion_tokens": 1,
    "total_tokens": 9,
}


class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path in {"/health", "/ready"}:
            self._write(200, {"status": "ok"})
            return
        self._write(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._write(404, {"error": "not found"})
            return
        try:
            payload = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            self._write(400, {"error": "invalid json"})
            return
        model = payload.get("model") or "vllm-sr/auto"
        if payload.get("stream"):
            self._write_stream(model)
            return
        self._write(
            200,
            {
                "id": "rsi-fixture",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": CANNED_REPLY},
                        "finish_reason": "stop",
                    }
                ],
                "usage": USAGE,
            },
        )

    def _write_stream(self, model: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = [
            {
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": CANNED_REPLY},
                        "finish_reason": "stop",
                    }
                ],
            },
            {"model": model, "choices": [], "usage": USAGE},
        ]
        try:
            for event in events:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _write(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), FixtureHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
