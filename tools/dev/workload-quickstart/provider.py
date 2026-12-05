"""Loopback Chat Completions fixture for the workload quickstart."""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from sys import argv

MODELS = {
    "quickstart-fixed": ("quickstart-fixed", None, 4),
    "quickstart-router": ("quickstart-small", "quickstart-policy-v1", 1),
    "quickstart-router-v2": ("quickstart-tiny", "quickstart-policy-v2", 0.25),
}
SAMPLE_QUESTIONS = (
    "What is 2 + 2?",
    "I have two apples and get two more. How many do I have?",
    "What is four minus zero?",
)


def targets(port):
    return [
        {
            "id": model,
            "kind": "mom" if config else "single",
            "model": model,
            "base_url": f"http://127.0.0.1:{port}/v1",
            "prices": {
                selected: dict.fromkeys(
                    ("input", "cached_input", "cache_write", "output"), rate
                )
            },
            **({"config_hash": config, "max_inference_calls": 1} if config else {}),
        }
        for model, (selected, config, rate) in MODELS.items()
    ]


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                return self.send_error(413)
            request = json.loads(self.rfile.read(length))
            model = request["model"]
            selected, config, _ = MODELS[model]
        except (KeyError, TypeError, ValueError):
            return self.send_error(400)
        answer = "5" if model == "quickstart-router-v2" else "4"
        base = {"id": "quickstart-chat", "created": int(time.time()), "model": selected}
        usage = {"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21}
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if config:
                self.send_header(
                    "x-vsr-trace", f'config_hash="{config}", inference_calls=1'
                )
                self.send_header("x-vsr-selected-model", selected)
                self.send_header("x-vsr-selected-decision", "quickstart-arithmetic")
            self.end_headers()
            chunk = {
                **base,
                "object": "chat.completion.chunk",
                "usage": usage,
                "choices": [
                    {"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            return
        response = {
            **base,
            "object": "chat.completion",
            "usage": usage,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
        }
        data = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(argv[1])), Provider).serve_forever()
