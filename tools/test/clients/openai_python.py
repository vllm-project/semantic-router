"""Run one client matrix case with the pinned OpenAI Python client.

Reads the case from stdin and writes what the client received to stdout.
"""

from __future__ import annotations

import json
import platform
import sys
from typing import Any

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletion

# The Router listener takes no key; the client wants one to send.
API_KEY = "client-matrix-replay"
CLIENT_SECONDS = 30.0


def completion(client: OpenAI, case: dict[str, Any]) -> ChatCompletion:
    if case["operation"] != "streamed-tool-call":
        return client.chat.completions.create(model=case["model"], **case["request"])
    with client.chat.completions.stream(
        model=case["model"], **case["request"]
    ) as stream:
        for _event in stream:
            pass
        return stream.get_final_completion()


def observe(case: dict[str, Any]) -> dict[str, Any]:
    observation: dict[str, Any] = {
        "client_version": openai.__version__,
        "runtime": f"python {platform.python_version()}",
    }
    client = OpenAI(
        api_key=API_KEY,
        base_url=case["base_url"],
        max_retries=0,
        timeout=CLIENT_SECONDS,
    )
    try:
        choice = completion(client, case).choices[0]
    except openai.OpenAIError as error:
        observation["error"] = {
            "class": type(error).__name__,
            "status": getattr(error, "status_code", None),
            "code": getattr(error, "code", None),
            "message": str(getattr(error, "message", error)),
        }
        return observation
    observation.update(
        content=choice.message.content,
        finish_reason=choice.finish_reason,
        tool_calls=[
            {
                "id": call.id,
                "name": call.function.name,
                "arguments": call.function.arguments,
            }
            for call in choice.message.tool_calls or []
        ],
    )
    return observation


if __name__ == "__main__":
    json.dump(observe(json.load(sys.stdin)), sys.stdout)
