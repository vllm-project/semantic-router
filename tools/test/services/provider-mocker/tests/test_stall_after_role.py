"""The stalling model opens its stream with its role and then sends nothing."""

import json

import httpx
import pytest
from provider_mocker import stall_after_role
from provider_mocker.app import create_app
from provider_mocker.settings import Settings


async def chat(stream: bool, model: str) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Settings())),
        base_url="http://fixture",
    ) as client:
        return await client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "stream": stream,
                "messages": [{"role": "user", "content": "Say hello."}],
            },
        )


async def test_a_stream_for_the_stalling_model_sends_only_its_role(monkeypatch):
    monkeypatch.setattr(stall_after_role, "STALL_SECONDS", 0.05)
    response = await chat(True, stall_after_role.STALL_MODEL)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert len(events) == 1
    delta = json.loads(events[0].removeprefix("data: "))["choices"][0]["delta"]
    assert delta == {"role": "assistant", "content": ""}


@pytest.mark.parametrize(
    ("stream", "model"),
    [(False, stall_after_role.STALL_MODEL), (True, "fallback-model")],
)
async def test_other_requests_are_answered(stream, model):
    response = await chat(stream, model)
    assert response.status_code == 200
    assert "[DONE]" in response.text if stream else response.json()["choices"]
