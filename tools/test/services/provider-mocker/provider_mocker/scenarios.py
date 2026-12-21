"""Named deterministic behaviors, orthogonal to the native wire codecs."""

from fastapi.responses import StreamingResponse

from . import held_stream, looper
from .agent import agent_message
from .chat_wire import (
    build_chat_response,
    build_chat_stream_chunk,
    build_chat_usage,
    chat_contains,
    generate_chat_stream,
)
from .demo_fixtures import hallucination_text, toolcall_message
from .memory import MemoryScenario
from .provider_boundary import SESSION_HEADER


def generate_tool_message_stream(req, message, usage, created):
    """A scenario's tool-call answer as a Chat Completions stream."""
    response_id = "cmpl-mock-scenario-tool"
    calls = [
        {"index": index, **call} for index, call in enumerate(message["tool_calls"])
    ]
    yield build_chat_stream_chunk(
        req, response_id, created, {"role": "assistant", "tool_calls": calls}, None
    )
    yield build_chat_stream_chunk(req, response_id, created, {}, "tool_calls", usage)
    yield "data: [DONE]\n\n"


def scenario_response(req, content, created, usage=None, hold_session=None):
    usage = usage or build_chat_usage(req, content)
    response = build_chat_response(req, content, usage, created)
    if req.stream:
        chunks = generate_chat_stream(req, response, content, usage, created)
        if hold_session is not None and chat_contains(req, held_stream.MARKER):
            chunks = held_stream.hold(hold_session, chunks)
        return StreamingResponse(chunks, media_type="text/event-stream")
    return response


async def respond_to_scenario(request, req, created):
    settings = request.app.state.settings
    if settings.scenario == "default":
        return None
    if settings.scenario == "looper":
        return await looper.respond(request, req)
    if settings.scenario == "memory":
        content = MemoryScenario().content([m.model_dump() for m in req.messages])
        count = len(content.split())
        usage = {
            "prompt_tokens": count,
            "completion_tokens": count,
            "total_tokens": count * 2,
            "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        return scenario_response(req, content, created, usage)
    if settings.scenario == "cli":
        session = request.headers.get(SESSION_HEADER, "")
        return scenario_response(req, "ok", created, hold_session=session)
    if settings.scenario == "hallucination":
        return scenario_response(
            req,
            hallucination_text(req.messages),
            created,
            {"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
        )
    if settings.scenario in ("toolcall", "agent"):
        answer = agent_message if settings.scenario == "agent" else toolcall_message
        message, finish, (prompt, completion) = answer(req)
        usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if req.stream and message.get("tool_calls"):
            return StreamingResponse(
                generate_tool_message_stream(req, message, usage, created),
                media_type="text/event-stream",
            )
        if req.stream:
            return scenario_response(req, message.get("content") or "", created, usage)
        response = build_chat_response(
            req, message.get("content") or "", usage, created
        )
        response["choices"][0].update(message=message, finish_reason=finish)
        return response
    raise ValueError(f"unknown fixture scenario: {settings.scenario}")
