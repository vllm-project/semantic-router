from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from . import (
    held_stream,
    ollama_fixture,
    openrouter_fixture,
    signed_tool_call_fixture,
    stall_after_role,
    vllm_fixture,
    workflow_chat,
)
from .chat_request import ChatRequest, build_chat_content
from .chat_wire import (
    build_chat_custom_tool_response,
    build_chat_response,
    build_chat_usage,
    chat_contains,
    chat_has_tool_result,
    chat_requests_mock_tool,
    generate_chat_custom_tool_kind_stream,
    generate_chat_custom_tool_stream,
    generate_chat_midstream_error,
    generate_chat_stream,
    generate_chat_tool_stream,
    mock_chat_tool_response,
)
from .fault_schedule import (
    apply_response_fault,
    request_fault,
)
from .provider_boundary import (
    SESSION_HEADER,
    invalid_request_response,
    parse_provider_request,
)
from .scenarios import respond_to_scenario
from .settings import apply_fixture_delay
from .shadow_control import ShadowControl

router = APIRouter()

CUSTOM_TOOL_KIND_STREAM_MARKERS = {
    "__mock_custom_kind_custom_to_function__": "custom_to_function",
    "__mock_custom_kind_custom_to_untyped_function__": "custom_to_untyped_function",
    "__mock_custom_kind_function_to_custom__": "function_to_custom",
    "__mock_custom_kind_valid_custom__": "valid_custom",
}


_chat_control = workflow_chat.ChatControlHelpers(
    chat_contains=chat_contains,
    chat_has_tool_result=chat_has_tool_result,
    chat_requests_mock_tool=chat_requests_mock_tool,
    build_chat_usage=build_chat_usage,
    build_chat_response=build_chat_response,
    mock_chat_tool_response=mock_chat_tool_response,
    generate_chat_stream=generate_chat_stream,
    generate_chat_tool_stream=generate_chat_tool_stream,
)


def mock_chat_control_response(
    req: ChatRequest,
    created_ts: int,
    *,
    complete: bool = True,
) -> Response | dict[str, Any] | None:
    return workflow_chat.mock_chat_control_response(
        req=req, created_ts=created_ts, helpers=_chat_control, complete=complete
    )


def extract_mock_header_delay(req: ChatRequest) -> float:
    for message in req.messages:
        if isinstance(message.content, str):
            m = re.search(r"__mock_header_delay_(\d+(?:\.\d+)?)s?__", message.content)
            if m:
                return float(m.group(1))
    return 0.0


def extract_mock_frame_stall(req: ChatRequest) -> float:
    for message in req.messages:
        if isinstance(message.content, str):
            m = re.search(r"__mock_frame_stall_(\d+(?:\.\d+)?)s?__", message.content)
            if m:
                return float(m.group(1))
    return 0.0


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> Response | dict[str, Any]:
    raw_body = await request.body()
    body, error_response = await parse_provider_request(
        request, "openai_chat_completions"
    )
    if error_response is not None:
        return error_response
    assert body is not None
    session_id = request.headers.get(SESSION_HEADER) or "__global__"
    request.app.state.request_store.record(
        session_id, body, request.headers, raw_body, request.url.path
    )
    try:
        req = ChatRequest.model_validate(body)
    except ValidationError as error:
        detail = error.errors(include_url=False)[0]
        field = ".".join(str(part) for part in detail.get("loc", ())) or None
        return invalid_request_response(detail["msg"], field)

    execution = request_fault(request)
    fault = execution.fault if execution is not None else None
    if fault is not None:
        if fault.delay and fault.delay > 0:
            await asyncio.sleep(fault.delay)
        if fault.status is not None:
            return apply_response_fault(
                response=JSONResponse(
                    status_code=fault.status,
                    content={
                        "error": {
                            "message": f"fault schedule injected {fault.status}",
                            "type": "fault_schedule_injected",
                            "param": None,
                            "code": f"fault_{fault.status}",
                        }
                    },
                ),
                fault=fault,
                execution=execution,
                provider_model=req.model,
            )

    return apply_response_fault(
        response=await _chat_reply(request=request, req=req),
        fault=fault,
        execution=execution,
        provider_model=req.model,
    )


async def _chat_reply(
    *, request: Request, req: ChatRequest
) -> Response | dict[str, Any]:
    is_complete = not chat_contains(req, "__mock_incomplete_stream__")

    await apply_fixture_delay()
    created_ts = int(time.time())
    delay = extract_mock_header_delay(req)
    if delay > 0:
        await asyncio.sleep(delay)
    scenario_response = await respond_to_scenario(request, req, created_ts)
    if scenario_response is not None:
        return scenario_response
    if stall_after_role.stalls(req):
        return StreamingResponse(
            stall_after_role.stalled_reply(req, created_ts),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
    if chat_contains(req, signed_tool_call_fixture.MARKER):
        if signed_tool_call_fixture.follow_up(
            req
        ) and not signed_tool_call_fixture.signatures_intact(req):
            return signed_tool_call_fixture.missing_signature_response()
        if req.stream:
            return StreamingResponse(
                signed_tool_call_fixture.streamed_reply(req, created_ts),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )
        return signed_tool_call_fixture.buffered_reply(req, created_ts)
    if chat_contains(req, openrouter_fixture.MARKER) or chat_contains(
        req, openrouter_fixture.REASONING_MARKER
    ):
        if (
            openrouter_fixture.reasoning_turn(req)
            and any(message.role == "tool" for message in req.messages)
            and not openrouter_fixture.reasoning_follow_up_valid(req)
        ):
            return invalid_request_response(
                "OpenRouter reasoning continuity blocks were lost or changed",
                "messages.reasoning_details",
            )
        if req.stream:
            return StreamingResponse(
                openrouter_fixture.streamed_reply(req, created_ts),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        return openrouter_fixture.buffered_reply(req, created_ts)
    vllm_reasoning = vllm_fixture.reasoning_answer_reply(req, created_ts)
    if vllm_reasoning is not None:
        return vllm_reasoning
    vllm_error = vllm_fixture.error_reply(req, created_ts)
    if vllm_error is not None:
        return vllm_error
    vllm_stop = vllm_fixture.matched_stop(req)
    if vllm_stop and chat_contains(req, vllm_fixture.MARKER):
        if req.stream:
            return StreamingResponse(
                vllm_fixture.streamed_reply(req, created_ts, vllm_stop),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        return vllm_fixture.buffered_reply(req, created_ts, vllm_stop)
    if req.tools and chat_contains(req, ollama_fixture.MARKER):
        if req.stream:
            return StreamingResponse(
                ollama_fixture.streamed_tool_call(req, created_ts),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        return ollama_fixture.buffered_tool_call(req, created_ts)
    if (
        req.stream
        and req.tools
        and any(
            tool.get("type") == "custom"
            and isinstance(tool.get("custom"), dict)
            and tool["custom"].get("name") == "apply_patch"
            for tool in req.tools
        )
    ):
        for marker, variant in CUSTOM_TOOL_KIND_STREAM_MARKERS.items():
            if chat_contains(req, marker):
                return StreamingResponse(
                    generate_chat_custom_tool_kind_stream(req, created_ts, variant),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                )
    if req.tools and chat_contains(req, "__mock_responses_custom_tool__"):
        if req.stream:
            return StreamingResponse(
                generate_chat_custom_tool_stream(req, created_ts, complete=is_complete),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        return build_chat_custom_tool_response(req, created_ts)
    control_response = mock_chat_control_response(
        req=req, created_ts=created_ts, complete=is_complete
    )
    if control_response is not None:
        return control_response

    shadow_control: ShadowControl | None = request.app.state.shadow_control
    if shadow_control is not None:
        shadow_response = await shadow_control.respond(
            model=req.model, request_id=request.headers.get("x-request-id", "")
        )
        if shadow_response is not None:
            return shadow_response
        content = f"Hello from {req.model}."
    else:
        content = build_chat_content(req)
    usage = build_chat_usage(req, content)
    response = build_chat_response(req, content, usage, created_ts)
    if not req.stream:
        return response

    if chat_contains(req, "__mock_midstream_error__"):
        return StreamingResponse(
            generate_chat_midstream_error(req, response, created_ts),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    stall_sec = extract_mock_frame_stall(req)
    chunks = generate_chat_stream(
        req,
        response,
        content,
        usage,
        created_ts,
        complete=is_complete,
        stall_seconds=stall_sec,
    )
    if chat_contains(req, held_stream.MARKER):
        chunks = held_stream.hold(request.headers.get(SESSION_HEADER, ""), chunks)
    return StreamingResponse(
        chunks,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
