"""Deterministic ensemble outcomes and dispatch observations."""

import asyncio
import json
from collections.abc import AsyncIterator, Iterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import held_stream
from .chat_wire import (
    build_chat_stream_chunk,
    chat_contains,
    chat_requests_mock_tool,
    generate_chat_tool_stream,
)
from .provider_boundary import SESSION_HEADER

router = APIRouter()

PACED_STREAM_MARKER = "__LOOPER_STREAM_PACED__"
OUTPUT_CONTRACT_MARKER = "__LOOPER_OUTPUT_CONTRACT_PROBE__"
REMOM_OUTPUT_CONTRACT_MARKER = "__LOOPER_REMOM_OUTPUT_CONTRACT_PROBE__"
PACED_DELAY_SECONDS = 0.25

RESPONSES = {
    "ratings-model-a": ("answer-from-ratings-model-a", 3, 2),
    "ratings-model-b": ("answer-from-ratings-model-b", 7, 4),
    "confidence-model-low": ("private-low-confidence-candidate", 5, 2),
    "confidence-model-high": ("selected-high-confidence-answer", 7, 3),
    "fusion-panel-valid": ("usable-fusion-panel-answer", 11, 3),
    "fusion-fallback-target": ("fusion-quorum-fallback-answer", 13, 5),
    "fusion-fallback-tiny-window": ("fusion-tiny-window-dispatched", 13, 5),
    "workflows-worker": ("workflows-worker-answer", 7, 2),
    "workflows-final": ("workflows-streamed-final-answer", 9, 4),
}

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
}


@router.get("/test/calls")
async def calls(request: Request):
    return {"calls": dict(request.app.state.dispatch_counts)}


@router.post("/test/reset")
async def reset(request: Request):
    request.app.state.dispatch_counts.clear()
    return {"status": "reset"}


def judge_content(prompt: str) -> str:
    if "return only valid JSON" in prompt:
        return json.dumps(
            {
                "consensus": ["unexpected analysis"],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
                "blind_spots": [],
            }
        )
    if OUTPUT_CONTRACT_MARKER in prompt or REMOM_OUTPUT_CONTRACT_MARKER in prompt:
        return "B"
    if "Reference Responses:" in prompt and "Original Problem:" in prompt:
        return "remom-synthesized-answer"
    for marker, answer in (
        ("Compare the panel responses", "fusion-one-call-answer"),
        ("Synthesize a final answer directly", "fusion-none-answer"),
        ("Structured analysis:", "fusion-separate-answer"),
    ):
        if marker in prompt:
            return answer
    return "unexpected-fusion-synthesized-answer"


def _stream_include_usage(req) -> bool:
    stream_options = (req.model_extra or {}).get("stream_options")
    return (
        isinstance(stream_options, dict) and stream_options.get("include_usage") is True
    )


def _build_text_stream_chunks(
    req, response_id: str, content: str, usage: dict | None
) -> list[str]:
    step = max(1, (len(content) + 3) // 4)
    deltas = [content[i : i + step] for i in range(0, len(content), step)]
    chunks = [
        build_chat_stream_chunk(
            req,
            response_id,
            1,
            {"role": "assistant", "content": delta} if idx == 0 else {"content": delta},
            None,
        )
        for idx, delta in enumerate(deltas)
    ]
    chunks.append(build_chat_stream_chunk(req, response_id, 1, {}, "stop", usage))
    chunks.append("data: [DONE]\n\n")
    return chunks


async def _paced_looper_stream(
    chunks: list[str], delay_seconds: float
) -> AsyncIterator[str]:
    for idx, chunk in enumerate(chunks):
        # Sleep before subsequent content chunks so the first non-empty delta
        # arrives immediately (low TTFT) while stream completion trails visibly.
        if idx > 0 and '"content":' in chunk:
            await asyncio.sleep(delay_seconds)
        yield chunk


async def respond(request: Request, req):
    model = req.model
    counts = request.app.state.dispatch_counts
    counts[model] = counts.get(model, 0) + 1
    if model in {"fusion-panel-fail", "fusion-fallback-broken"}:
        detail = "panel" if model == "fusion-panel-fail" else "fallback"
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"synthetic {detail} failure"}},
        )
    if model == "fusion-panel-slow":
        await asyncio.sleep(6)
        content, prompt_tokens, completion_tokens = "too late", 9, 2
    elif model == "fusion-judge":
        prompt = req.messages[-1].content if req.messages else ""
        content, prompt_tokens, completion_tokens = judge_content(prompt), 17, 5
    elif model == "fusion-panel-empty":
        content, prompt_tokens, completion_tokens = "", 13, 0
    elif model in RESPONSES:
        content, prompt_tokens, completion_tokens = RESPONSES[model]
    else:
        return JSONResponse(
            status_code=400, content={"error": {"message": "unknown model"}}
        )

    response_id = "chatcmpl-looper-e2e-" + model
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }

    if req.stream:
        if chat_requests_mock_tool(req):
            return StreamingResponse(
                generate_chat_tool_stream(req, 1),
                media_type="text/event-stream",
                headers=SSE_HEADERS,
            )
        stream_usage = usage if _stream_include_usage(req) else None
        chunks = _build_text_stream_chunks(req, response_id, content, stream_usage)
        stream: Iterator[str] | AsyncIterator[str]
        if chat_contains(req, held_stream.MARKER):
            stream = held_stream.hold(
                request.headers.get(SESSION_HEADER, ""), iter(chunks)
            )
        elif chat_contains(req, PACED_STREAM_MARKER):
            stream = _paced_looper_stream(chunks, PACED_DELAY_SECONDS)
        else:
            stream = iter(chunks)
        return StreamingResponse(
            stream, media_type="text/event-stream", headers=SSE_HEADERS
        )

    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "finish_reason": "stop",
    }
    if model.startswith("confidence-model-"):
        choice["logprobs"] = {
            "content": [
                {
                    "token": "answer",
                    "logprob": -2.0 if model.endswith("low") else -0.1,
                    "top_logprobs": [],
                }
            ]
        }
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [] if model == "fusion-panel-empty" else [choice],
        "usage": usage,
    }
