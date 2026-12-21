"""A gateway that answers names it doesn't serve with a model of its own."""

import httpx
import pytest
from provider_mocker.app import create_app
from provider_mocker.settings import Settings

LISTED = ("vllm-sr/auto", "vllm-sr/d3-mini")


def gateway(**extra):
    settings = Settings(
        scenario="toolcall",
        listed_models=LISTED,
        unserved_route="vllm-sr/auto",
        routed_answered_by="deepseek/deepseek-v4.1-flash",
        **extra,
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings)),
        base_url="http://fixture",
    )


async def test_a_keyed_gateway_wants_its_key_to_list_models_too():
    async with gateway(expected_authorization="sk-gateway") as client:
        for headers in ({}, {"Authorization": "Bearer not-the-key"}):
            assert (await client.get("/v1/models", headers=headers)).status_code == 401
        listed = await client.get(
            "/v1/models", headers={"Authorization": "Bearer sk-gateway"}
        )
        assert listed.status_code == 200
        assert (await client.get("/health")).status_code == 200


def chat(model, **extra):
    return {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply only with OK."}],
        **extra,
    }


async def test_the_model_list_is_the_gateways_own():
    async with gateway() as client:
        listed = (await client.get("/v1/models")).json()["data"]
    assert [model["id"] for model in listed] == list(LISTED)


@pytest.mark.parametrize("model", ["google/gemma-4-26B-A4B-it", "vllm-sr/auto"])
async def test_an_unserved_name_and_the_route_target_answer_as_the_gateways_model(
    model,
):
    async with gateway() as client:
        response = await client.post("/v1/chat/completions", json=chat(model))
    assert response.status_code == 200
    assert response.json()["model"] == "deepseek/deepseek-v4.1-flash"
    assert response.headers["x-vsr-selected-model"] == "deepseek/deepseek-v4.1-flash"
    assert int(response.headers["content-length"]) == len(response.content)


async def test_a_listed_model_answers_as_itself():
    async with gateway() as client:
        response = await client.post(
            "/v1/chat/completions", json=chat("vllm-sr/d3-mini")
        )
    assert response.json()["model"] == "vllm-sr/d3-mini"
    assert "x-vsr-selected-model" not in response.headers


async def test_messages_and_streams_name_the_answering_model():
    async with gateway() as client:
        messages = await client.post(
            "/v1/messages",
            json=chat("qwen/qwen3.6-35b-a3b"),
            headers={"anthropic-version": "2023-06-01"},
        )
        stream = await client.post(
            "/v1/chat/completions", json=chat("qwen/qwen3.6-35b-a3b", stream=True)
        )
    assert messages.json()["model"] == "deepseek/deepseek-v4.1-flash"
    assert stream.status_code == 200 and "data:" in stream.text
    assert stream.headers["x-vsr-selected-model"] == "deepseek/deepseek-v4.1-flash"


def test_the_route_target_must_be_listed(monkeypatch):
    monkeypatch.setenv("PROVIDER_MOCKER_LISTED_MODELS", "vllm-sr/d3-mini")
    monkeypatch.setenv("PROVIDER_MOCKER_UNSERVED_ROUTE", "vllm-sr/auto")
    with pytest.raises(ValueError, match="must be one of"):
        Settings.from_env()
