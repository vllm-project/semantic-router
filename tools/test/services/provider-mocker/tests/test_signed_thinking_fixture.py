"""The signed-thinking fixture answers as Claude models at the gateway do."""

import httpx
import pytest
from provider_mocker.app import create_app
from provider_mocker.settings import Settings
from provider_mocker.signed_thinking_fixture import MARKER, THINKING, signature


def turn(model: str, thinking_signature: str | None, stream: bool) -> dict:
    messages = [{"role": "user", "content": f"Price the deal. {MARKER}"}]
    if thinking_signature is not None:
        messages += [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": THINKING,
                        "signature": thinking_signature,
                    },
                    {"type": "text", "text": "The price is 120."},
                ],
            },
            {"role": "user", "content": "That's wrong."},
        ]
    return {"model": model, "max_tokens": 64, "stream": stream, "messages": messages}


@pytest.mark.parametrize("stream", [False, True])
async def test_a_model_signs_its_thinking_and_refuses_another_models(stream):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Settings())),
        base_url="http://fixture",
    ) as client:
        first = await client.post("/v1/messages", json=turn("opus", None, stream))
        assert first.status_code == 200
        assert signature("opus") in first.text
        assert "thinking verified: 0 own block(s)" in first.text

        own = await client.post(
            "/v1/messages", json=turn("opus", signature("opus"), stream)
        )
        assert own.status_code == 200
        assert "thinking verified: 1 own block(s)" in own.text

        foreign = await client.post(
            "/v1/messages", json=turn("fable", signature("opus"), stream)
        )
        assert foreign.status_code == 500
        assert foreign.content == b""
