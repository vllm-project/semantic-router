"""A gateway that answers model names it doesn't serve, as a vLLM-SR Router
with `unserved_models: {policy: route}` does: a request for a model it doesn't
list is answered as its route target, and the answer names the model that
answered (its `model` field and `x-vsr-selected-model`), not the one asked for."""

import json

INFERENCE_PATHS = ("/v1/chat/completions", "/v1/responses", "/v1/messages")


class UnservedRoute:
    """ASGI middleware: listed models answer as themselves; any other name is
    answered by route_to, whose answers name answered_by."""

    def __init__(self, app, listed: tuple[str, ...], route_to: str, answered_by: str):
        self.app = app
        self.listed = set(listed)
        self.route_to = route_to
        self.answered_by = answered_by or route_to

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in INFERENCE_PATHS
        ):
            await self.app(scope, receive, send)
            return
        body = await _read_body(receive)
        routed = False
        try:
            payload = json.loads(body)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("model"), str):
            if payload["model"] not in self.listed:
                payload["model"] = self.route_to
                body = json.dumps(payload).encode()
            routed = payload["model"] == self.route_to
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        if not routed:
            await self.app(scope, replay, send)
            return
        await self.app(scope, replay, _AnsweredBy(send, self.answered_by))


async def _read_body(receive) -> bytes:
    chunks = []
    while True:
        message = await receive()
        chunks.append(message.get("body", b""))
        if not message.get("more_body"):
            return b"".join(chunks)


class _AnsweredBy:
    """Names answered_by in an answer: the header always, and the JSON body's
    top-level model; a stream passes through with the header."""

    def __init__(self, send, answered_by: str):
        self.send = send
        self.answered_by = answered_by
        self.start = None
        self.chunks: list[bytes] = []

    async def __call__(self, message):
        if message["type"] == "http.response.start":
            headers = [
                (name, value)
                for name, value in message.get("headers", [])
                if name.lower() != b"x-vsr-selected-model"
            ]
            headers.append((b"x-vsr-selected-model", self.answered_by.encode()))
            self.start = {**message, "headers": headers}
            if not _is_json(headers):
                await self.send(self.start)
                self.start = None
            return
        if message["type"] != "http.response.body" or self.start is None:
            await self.send(message)
            return
        self.chunks.append(message.get("body", b""))
        if message.get("more_body"):
            return
        body = b"".join(self.chunks)
        try:
            payload = json.loads(body)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("model"), str):
            payload["model"] = self.answered_by
            body = json.dumps(payload).encode()
        headers = [
            (name, value)
            for name, value in self.start["headers"]
            if name.lower() != b"content-length"
        ]
        headers.append((b"content-length", str(len(body)).encode()))
        await self.send({**self.start, "headers": headers})
        await self.send({"type": "http.response.body", "body": body})


def _is_json(headers) -> bool:
    for name, value in headers:
        if name.lower() == b"content-type":
            return value.split(b";")[0].strip().lower() == b"application/json"
    return False
