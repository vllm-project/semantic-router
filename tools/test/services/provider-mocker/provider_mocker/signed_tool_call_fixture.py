"""A gateway that carries Gemini's thought signature in its tool-call ids.

A request marked with MARKER is answered with a tool call whose id is
SIGNED_ID, "call_" and a signature-shaped payload in 441 characters, with the
base64 characters "+", "/" and "=" that clients rewrite; with LONG_MARKER as
well, the id is LONG_SIGNED_ID, the signature of a longer thought in 4,101
characters. A later request of the conversation must send the call and its
result back under that very id: any other id has lost the signature, and the
gateway answers with its 400. The payload is a fixed pattern, not a real
signature.

With EXTRA_CONTENT_MARKER as well, the fixture stands for Gemini's own Chat API:
the id is EXTRA_CONTENT_ID and the signature is in the call's extra_content,
which must come back unchanged. The id says nothing there, so the call may come
back under another one, such as the "toolu_" id a Messages client holds, as long
as the result names the same.
"""

import json
from collections.abc import Iterator

from fastapi.responses import JSONResponse

from .chat_request import ChatRequest
from .chat_wire import build_chat_usage, chat_contains
from .provider_boundary import invalid_request_response

MARKER = "__mock_signed_tool_call__"
LONG_MARKER = "__mock_long_signature__"
EXTRA_CONTENT_MARKER = "__mock_extra_content__"
SIGNED_ID = "call_" + ("CiQBjz1rX+9yT/v2" * 28)[:434] + "=="
LONG_SIGNED_ID = "call_" + ("CiQBjz1rX+9yT/v2" * 256)[:4094] + "=="
EXTRA_CONTENT_ID = "call_5051723961708335007"
EXTRA_CONTENT = {"google": {"thought_signature": "CiQBjz1rX+9yT/v2=="}}
ANSWER = "signature verified"
MISSING_SIGNATURE = (
    "Generate one or more content (text prompts) completions by VertexGenAI returned "
    "BadRequest. Reason: Function call is missing a thought_signature in functionCall "
    "parts. This is required for tools to work correctly, and missing thought_signature "
    "may lead to degraded model performance."
)


def signed_id(req: ChatRequest) -> str:
    if chat_contains(req, EXTRA_CONTENT_MARKER):
        return EXTRA_CONTENT_ID
    return LONG_SIGNED_ID if chat_contains(req, LONG_MARKER) else SIGNED_ID


def follow_up(req: ChatRequest) -> bool:
    return any(message.role == "tool" for message in req.messages)


def signatures_intact(req: ChatRequest) -> bool:
    """Every tool call and result carries the signed id. With the signature in
    extra_content every call carries that object instead, and every result names
    a call."""
    calls: set[str | None] = set()
    results: set[str | None] = set()
    extra_content = _extra_content(req).get("extra_content")
    for message in req.messages:
        for call in message.tool_calls or []:
            if call.get("extra_content") != extra_content:
                return False
            calls.add(call.get("id"))
        if message.role == "tool":
            results.add(message.tool_call_id)
    if extra_content is None:
        return calls | results == {signed_id(req)}
    return bool(calls) and None not in calls and results <= calls


def missing_signature_response() -> JSONResponse:
    return invalid_request_response(MISSING_SIGNATURE)


def _extra_content(req: ChatRequest) -> dict:
    if chat_contains(req, EXTRA_CONTENT_MARKER):
        return {"extra_content": EXTRA_CONTENT}
    return {}


def _tool_call(req: ChatRequest) -> dict:
    name = "read"
    for tool in req.tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            name = function["name"]
            break
    return {
        "id": signed_id(req),
        "type": "function",
        **_extra_content(req),
        "function": {"name": name, "arguments": '{"path":"deal.md"}'},
    }


def buffered_reply(req: ChatRequest, created_ts: int) -> dict:
    message: dict = {"role": "assistant", "content": ANSWER}
    finish_reason = "stop"
    if not follow_up(req):
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call(req)],
        }
        finish_reason = "tool_calls"
    return {
        "id": "chatcmpl-mock-signed-1",
        "object": "chat.completion",
        "created": created_ts,
        "model": req.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": build_chat_usage(req, ANSWER),
    }


def streamed_reply(req: ChatRequest, created_ts: int) -> Iterator[str]:
    base = {
        "id": "chatcmpl-mock-signed-1",
        "object": "chat.completion.chunk",
        "created": created_ts,
        "model": req.model,
    }

    def chunk(delta: dict, finish_reason: str | None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return "data: " + json.dumps({**base, "choices": [choice]}) + "\n\n"

    if follow_up(req):
        yield chunk({"role": "assistant", "content": ANSWER}, None)
        yield chunk({}, "stop")
    else:
        yield chunk(
            {"role": "assistant", "tool_calls": [{"index": 0, **_tool_call(req)}]}, None
        )
        yield chunk({}, "tool_calls")
    yield "data: " + json.dumps(
        {**base, "choices": [], "usage": build_chat_usage(req, ANSWER)}
    ) + "\n\n"
    yield "data: [DONE]\n\n"
