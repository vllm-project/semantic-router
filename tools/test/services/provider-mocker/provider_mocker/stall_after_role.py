"""A model whose stream opens with its role and then sends nothing.

A streamed Chat request for STALL_MODEL gets one chunk with the assistant's
role and empty content, as an overloaded model server sends before its first
token, and then nothing for STALL_SECONDS. A Router that keys its first-byte
timeout on the answer's first content, not the first byte, moves such a
request to its next model before the client receives anything.
"""

import asyncio
import json
from collections.abc import AsyncIterator

from .chat_request import ChatRequest

STALL_MODEL = "mock-stall-after-role"
STALL_SECONDS = 60.0


def stalls(req: ChatRequest) -> bool:
    return bool(req.stream) and req.model == STALL_MODEL


async def stalled_reply(req: ChatRequest, created_ts: int) -> AsyncIterator[str]:
    chunk = {
        "id": "chatcmpl-mock-stall-1",
        "object": "chat.completion.chunk",
        "created": created_ts,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    }
    yield "data: " + json.dumps(chunk) + "\n\n"
    await asyncio.sleep(STALL_SECONDS)
