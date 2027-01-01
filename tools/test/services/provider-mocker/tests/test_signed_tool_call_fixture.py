"""The signed tool-call fixture answers as a gateway carrying Gemini's thought
signature in its tool-call ids does."""

import httpx
import pytest
from provider_mocker.app import create_app
from provider_mocker.settings import Settings
from provider_mocker.signed_tool_call_fixture import (
    ANSWER,
    EXTRA_CONTENT,
    EXTRA_CONTENT_ID,
    EXTRA_CONTENT_MARKER,
    LONG_MARKER,
    LONG_SIGNED_ID,
    MARKER,
    SIGNED_ID,
)

TOOLS = [
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
]
VARIANTS = [(MARKER, SIGNED_ID), (f"{MARKER} {LONG_MARKER}", LONG_SIGNED_ID)]


def follow_up(markers: str, call_id: str) -> list[dict]:
    return [
        {"role": "user", "content": f"Price the deal. {markers}"},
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


def test_the_signed_ids_have_the_gateways_shape():
    assert len(SIGNED_ID) == 441
    assert len(LONG_SIGNED_ID) == 4101
    for signed in (SIGNED_ID, LONG_SIGNED_ID):
        assert signed.startswith("call_")
        assert {"+", "/", "="} <= set(signed)


@pytest.mark.parametrize(("markers", "signed"), VARIANTS)
@pytest.mark.parametrize("streamed", [False, True])
async def test_only_the_signed_id_carries_the_call_back(streamed, markers, signed):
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
                "messages": [{"role": "user", "content": f"Price the deal. {markers}"}],
            },
        )
        assert first.status_code == 200
        assert signed in first.text

        kept = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "tools": TOOLS,
                "stream": streamed,
                "messages": follow_up(markers, signed),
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
                "messages": follow_up(markers, signed[:64]),
            },
        )
        assert rewritten.status_code == 400
        assert "missing a thought_signature" in rewritten.json()["error"]["message"]


@pytest.mark.parametrize("streamed", [False, True])
async def test_extra_content_must_come_back_with_the_call(streamed):
    markers = f"{MARKER} {EXTRA_CONTENT_MARKER}"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Settings())),
        base_url="http://fixture",
    ) as client:

        async def send(messages: list[dict]) -> httpx.Response:
            return await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "tools": TOOLS,
                    "stream": streamed,
                    "messages": messages,
                },
            )

        first = await send([{"role": "user", "content": f"Price the deal. {markers}"}])
        assert first.status_code == 200
        assert EXTRA_CONTENT_ID in first.text
        assert EXTRA_CONTENT["google"]["thought_signature"] in first.text

        # The id a Chat client holds, and one the Router gives a Messages client.
        for call_id in (EXTRA_CONTENT_ID, "toolu_4f1c0d6a92be7385fe014c2d"):
            history = follow_up(markers, call_id)
            assert (await send(history)).status_code == 400
            history[1]["tool_calls"][0]["extra_content"] = EXTRA_CONTENT
            kept = await send(history)
            assert kept.status_code == 200
            assert ANSWER in kept.text
            history[2]["tool_call_id"] = "call_of_nobody"
            assert (await send(history)).status_code == 400
            history[1]["tool_calls"][0]["id"] = history[2]["tool_call_id"] = None
            assert (await send(history)).status_code == 400
