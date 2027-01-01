"""Deterministic model endpoints for the live Router and Copilot CLI check."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "e2e/fixture-decisions"
CHAT_MODEL = "fixture-chat"
COMMANDS = {
    "guard": "printf '%s\\n' 'VSR_GUARD_SAMPLE'",
    "redact": "printf 'Fixture ID %s-%s\\n' FIXTURE 123456",
}


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}), flush=True)


def decision_answer(request):
    answers = {}
    spans = {}
    for name, question in request["questions"].items():
        kind = question.get("type")
        if kind == "choice":
            keys = list(question.get("criteria", {})) or [
                item["key"] for item in question["choices"]
            ]
            scores = {key: float(i == 0) for i, key in enumerate(keys)}
            answers[name] = {
                "type": "choice",
                "choice": keys[0],
                "scores": scores,
                "input_coverage": "complete",
            }
        else:
            answers[name] = {"type": "noul", "noul": 0.0, "input_coverage": "complete"}
            if kind == "span":
                spans[name] = []
    return {
        "model": MODEL,
        "answers": answers,
        "spans": spans,
        "usage": {"input_tokens": 7, "output_tokens": 0},
    }


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/health", "/healthz", "/ready"):
            self.send_json({"status": "ok"})
        elif self.path == "/v1/systemone/models":
            self.send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL,
                            "question_types": ["choice", "noul", "span"],
                            "presets": ["pii"],
                        }
                    ],
                }
            )
        elif self.path == "/v1/models":
            self.send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": CHAT_MODEL,
                            "object": "model",
                            "created": 1,
                            "owned_by": "fixture",
                        }
                    ],
                }
            )
        else:
            self.send_json({"error": {"message": "unexpected fixture path"}}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/systemone":
            entries = body.get("states")
            requests = entries.values() if entries is not None else [body]
            for request in requests:
                emit("decision", questions=sorted(request["questions"]))
            if entries is None:
                self.send_json(decision_answer(body))
            else:
                self.send_json(
                    {
                        "model": MODEL,
                        "states": {k: decision_answer(v) for k, v in entries.items()},
                        "usage": {"input_tokens": 7, "output_tokens": 0},
                    }
                )
        elif self.path.endswith("/chat/completions"):
            self.chat(body)
        else:
            self.send_json({"error": {"message": "unexpected fixture path"}}, 404)

    def chat(self, body):
        messages = body["messages"]
        prompt = json.dumps([m["content"] for m in messages if m["role"] == "user"])
        case = next(
            (name for name in COMMANDS if f"listener-case-{name}" in prompt), None
        )
        if case is None:
            self.reply(body, {"content": "Router fixture ready."}, "stop")
            return
        results = [m["content"] for m in messages if m["role"] == "tool"]
        if results:
            emit("tool_result", case=case, results=results)
            self.reply(body, {"content": "Listener fixture complete."}, "stop")
            return
        tools = [
            t["function"]["name"]
            for t in body.get("tools", [])
            if t.get("type") == "function"
        ]
        shell = next((name for name in tools if name.lower() == "bash"), None)
        if shell is None:
            emit("missing_bash", names=tools)
            self.send_json(
                {"error": {"message": "fixture needs Copilot Bash tool"}}, 400
            )
            return
        emit("tool_call", case=case, name=shell)
        call = {
            "id": f"call_listener_{case}",
            "type": "function",
            "function": {
                "name": shell,
                "arguments": json.dumps(
                    {
                        "command": COMMANDS[case],
                        "description": "Print a synthetic listener marker",
                    }
                ),
            },
        }
        self.reply(body, {"tool_calls": [call]}, "tool_calls")

    def reply(self, body, message, finish):
        common = {
            "id": "chatcmpl-listener-fixture",
            "created": 1,
            "model": body.get("model", CHAT_MODEL),
        }
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        if not body.get("stream"):
            self.send_json(
                {
                    **common,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", **message},
                            "finish_reason": finish,
                        }
                    ],
                    "usage": usage,
                }
            )
            return
        if "tool_calls" in message:
            message["tool_calls"][0]["index"] = 0
        chunks = [
            {
                **common,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", **message},
                        "finish_reason": None,
                    }
                ],
            },
            {
                **common,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            },
            {
                **common,
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": usage,
            },
        ]
        data = (
            "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks).encode()
            + b"data: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8181), Handler).serve_forever()
