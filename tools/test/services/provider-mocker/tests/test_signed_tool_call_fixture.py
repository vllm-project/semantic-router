"""The signed tool-call fixture answers as a gateway carrying Gemini's thought
signature in its tool-call ids does."""

import httpx
import pytest
from provider_mocker.app import create_app
from provider_mocker.settings import Settings
from provider_mocker.signed_tool_call_fixture import ANSWER, MARKER, SIGNED_ID

TOOLS = [
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
]


def follow_up(call_id: str) -> list[dict]:
    return [
        {"role": "user", "content": f"Price the deal. {MARKER}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": "list price 120"},
    ]


@pytest.mark.parametrize("streamed", [False, True])
async def test_only_the_signed_id_carries_the_call_back(streamed):
    assert len(SIGNED_ID) == 441
    assert {"+", "/", "="} <= set(SIGNED_ID)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Settings())),
        base_url="http://fixture",
    ) as client:
        first = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "tools": TOOLS,
                "stream": streamed,
                "messages": [{"role": "user", "content": f"Price the deal. {MARKER}"}],
            },
        )
        assert first.status_code == 200
        assert SIGNED_ID in first.text

        kept = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "tools": TOOLS,
                "stream": streamed,
                "messages": follow_up(SIGNED_ID),
            },
        )
        assert kept.status_code == 200
        assert ANSWER in kept.text

        rewritten = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "tools": TOOLS,
                "stream": streamed,
                "messages": follow_up(SIGNED_ID[:64]),
            },
        )
        assert rewritten.status_code == 400
        assert "missing a thought_signature" in rewritten.json()["error"]["message"]
