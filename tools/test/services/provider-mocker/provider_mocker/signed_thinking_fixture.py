"""Claude models that sign their thinking and refuse another model's.

A Messages request marked with MARKER is answered with a thinking block the
model signs and then text. Claude-Fable-5-2 at the gateway answers a request
whose history holds a thinking block another model signed with HTTP 500 and an
empty body, and so does this fixture, for every model. The answer's text counts
the model's own thinking blocks the history carried back.
"""

from collections.abc import Iterator

from fastapi.responses import Response

from .messages_wire import sse

MARKER = "__mock_signed_thinking__"
THINKING = "Checking the answer."


def signature(model: str) -> str:
    return "mock-signature-" + model


def history_signatures(body: dict) -> list[str]:
    found = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "thinking":
                found.append(block.get("signature") or "")
            elif block.get("type") == "redacted_thinking":
                found.append(block.get("data") or "")
    return found


def refuses(body: dict) -> bool:
    own = signature(body["model"])
    return any(found != own for found in history_signatures(body))


def empty_500() -> Response:
    return Response(status_code=500, content=b"")


def buffered_reply(body: dict) -> dict:
    own = signature(body["model"])
    kept = sum(1 for found in history_signatures(body) if found == own)
    return {
        "id": "msg_mock_signed_thinking",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [
            {"type": "thinking", "thinking": THINKING, "signature": own},
            {"type": "text", "text": f"thinking verified: {kept} own block(s)"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 6, "output_tokens": 3},
    }


def streamed_reply(body: dict) -> Iterator[str]:
    reply = buffered_reply(body)
    thinking, text = reply["content"]
    start = {
        **reply,
        "content": [],
        "stop_reason": None,
        "usage": {**reply["usage"], "output_tokens": 0},
    }
    yield sse("message_start", {"type": "message_start", "message": start})
    yield sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
    )
    for delta in (
        {"type": "thinking_delta", "thinking": thinking["thinking"]},
        {"type": "signature_delta", "signature": thinking["signature"]},
    ):
        yield sse(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": delta},
        )
    yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
    )
    yield sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": text["text"]},
        },
    )
    yield sse("content_block_stop", {"type": "content_block_stop", "index": 1})
    yield sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": reply["usage"],
        },
    )
    yield sse("message_stop", {"type": "message_stop"})
