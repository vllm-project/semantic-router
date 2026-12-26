"""Scenario acceptance boundaries migrated from separate backend servers."""

import asyncio
import hashlib
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from provider_mocker.app import create_app
from provider_mocker.memory import MemoryScenario
from provider_mocker.settings import Settings


def client_for(scenario, **kwargs):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app(Settings(scenario=scenario, **kwargs))
        ),
        base_url="http://fixture",
    )


def body(content, model="test-model", **kwargs):
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        **kwargs,
    }


async def test_memory_echo_includes_injected_context_and_model():
    async with client_for("memory", model="memory-fixture") as client:
        request = body("What is my dog's name?", model="memory-fixture")
        request["messages"].insert(
            0, {"role": "system", "content": "Memory context: dog's name is Max"}
        )
        response = await client.post("/v1/chat/completions", json=request)
        assert response.status_code == 200
        assert (
            response.json()["choices"][0]["message"]["content"]
            == "[system]: Memory context: dog's name is Max\n[user]: What is my dog's name?"
        )
        assert response.json()["model"] == "memory-fixture"
        assert (await client.get("/v1/models")).json()["data"][0][
            "id"
        ] == "memory-fixture"


def test_memory_extraction_ignores_system_examples_and_deduplicates():
    content = MemoryScenario().content(
        [
            {
                "role": "system",
                "content": "You are a memory extraction system. Example: budget is $5000 at MIT",
            },
            {"role": "user", "content": "My dog Max is a golden retriever"},
        ]
    )
    assert json.loads(content) == [
        {"type": "semantic", "content": "User's dog's name is Max, a golden retriever"}
    ]


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Which hotel?", "Which hotel? (context: trip to Japan budget $5000)"),
        (
            "Explain a detailed method for allocating computational resources efficiently",
            "Explain a detailed method for allocating computational resources efficiently",
        ),
    ],
)
def test_memory_rewrite_only_adds_relevant_context(query, expected):
    content = MemoryScenario().content(
        [
            {"role": "system", "content": "You are a query rewriter"},
            {
                "role": "user",
                "content": "History:\n[user]: trip to Japan\n[user]: budget $5000\nQuery: "
                + query
                + "\nRewritten query:",
            },
        ]
    )
    assert content == expected


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("Compare the panel responses", "fusion-one-call-answer"),
        ("Synthesize a final answer directly", "fusion-none-answer"),
        ("Structured analysis:", "fusion-separate-answer"),
        (
            "Original Problem: test\nReference Responses:\nReference 1: candidate",
            "remom-synthesized-answer",
        ),
    ],
)
async def test_looper_judge_branches_and_observation(prompt, expected):
    async with client_for("looper") as client:
        response = await client.post(
            "/v1/chat/completions", json=body(prompt, "fusion-judge")
        )
        assert response.json()["choices"][0]["message"]["content"] == expected
        assert response.json()["usage"]["total_tokens"] == 22
        assert (await client.get("/test/calls")).json() == {
            "calls": {"fusion-judge": 1}
        }
        assert (await client.post("/test/reset")).status_code == 200
        assert (await client.get("/test/calls")).json() == {"calls": {}}


async def test_looper_failure_empty_slow_and_confidence(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("provider_mocker.looper.asyncio.sleep", sleep)
    async with client_for("looper") as client:
        for model in ("fusion-panel-fail", "fusion-fallback-broken"):
            assert (
                await client.post("/v1/chat/completions", json=body("test", model))
            ).status_code == 502
        empty = await client.post(
            "/v1/chat/completions", json=body("test", "fusion-panel-empty")
        )
        assert (
            empty.json()["choices"] == []
            and empty.json()["usage"]["total_tokens"] == 13
        )
        slow = await client.post(
            "/v1/chat/completions", json=body("test", "fusion-panel-slow")
        )
        assert slow.json()["choices"][0]["message"]["content"] == "too late"
        sleep.assert_awaited_once_with(6)
        for model, expected in (
            ("confidence-model-low", -2.0),
            ("confidence-model-high", -0.1),
        ):
            response = await client.post(
                "/v1/chat/completions", json=body("test", model)
            )
            assert (
                response.json()["choices"][0]["logprobs"]["content"][0]["logprob"]
                == expected
            )
        assert len((await client.get("/test/calls")).json()["calls"]) == 6


def _parse_sse_chunks(text: str) -> list[dict]:
    frames = [
        line.removeprefix("data: ")
        for line in text.splitlines()
        if line.startswith("data: ")
    ]
    assert frames[-1] == "[DONE]"
    return [json.loads(item) for item in frames[:-1]]


async def test_looper_judge_streaming_and_output_contract(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("provider_mocker.looper.asyncio.sleep", sleep)
    async with client_for("looper") as client:
        without_usage = await client.post(
            "/v1/chat/completions",
            json=body(
                "Synthesize a final answer directly", "fusion-judge", stream=True
            ),
        )
        assert without_usage.headers["content-type"].startswith("text/event-stream")
        chunks = _parse_sse_chunks(without_usage.text)
        assert all(c["model"] == "fusion-judge" and "usage" not in c for c in chunks)
        assert (
            "".join(
                ch["delta"].get("content", "") for c in chunks for ch in c["choices"]
            )
            == "fusion-none-answer"
        )
        sleep.assert_not_awaited()

        paced = await client.post(
            "/v1/chat/completions",
            json=body(
                "__LOOPER_STREAM_PACED__ Synthesize a final answer directly",
                "fusion-judge",
                stream=True,
                stream_options={"include_usage": True},
            ),
        )
        usage_chunks = [
            c["usage"] for c in _parse_sse_chunks(paced.text) if "usage" in c
        ]
        assert usage_chunks == [
            {"prompt_tokens": 17, "completion_tokens": 5, "total_tokens": 22}
        ]
        assert sleep.await_count == 3

        tool_resp = await client.post(
            "/v1/chat/completions",
            json=body(
                "__mock_tool_call__ Synthesize a final answer directly",
                "fusion-judge",
                stream=True,
                tools=[{"type": "function", "function": {"name": "lookup_weather"}}],
            ),
        )
        assert any(
            ch.get("finish_reason") == "tool_calls"
            for c in _parse_sse_chunks(tool_resp.text)
            for ch in c["choices"]
        )

        contract = await client.post(
            "/v1/chat/completions",
            json=body(
                "__LOOPER_OUTPUT_CONTRACT_PROBE__ Synthesize a final answer directly",
                "fusion-judge",
            ),
        )
        assert contract.json()["choices"][0]["message"]["content"] == "B"

        held_session = "looper-held-unit"
        await client.post(f"/debug/held-stream/{held_session}/release")
        held_resp = await client.post(
            "/v1/chat/completions",
            json=body(
                "__mock_held_stream__ Synthesize a final answer directly",
                "fusion-judge",
                stream=True,
            ),
            headers={"x-vsr-test-session-id": held_session},
        )
        assert (
            "".join(
                ch["delta"].get("content", "")
                for c in _parse_sse_chunks(held_resp.text)
                for ch in c["choices"]
            )
            == "fusion-none-answer"
        )
        assert (await client.get(f"/debug/held-stream/{held_session}")).json()[
            "state"
        ] == "released"


@pytest.mark.parametrize(
    "path",
    [
        "/v1/chat/completions",
        "/v1beta/openai/chat/completions",
        "/v1/provider/chat/completions",
        "/v1/chat/chat/completions",
        "/compatible-mode/v1/chat/completions?api-version=test",
        "/compat%69ble-mode/v1/chat/completions?flag=&q=a%2Fb+z&q=%252F",
    ],
)
async def test_cli_auth_canary_and_prefixed_paths(path, capsys):
    async with client_for("cli", expected_authorization="canary") as client:
        request = body("hello")
        assert (await client.post(path, json=request)).status_code == 401
        assert capsys.readouterr().out == ""
        response = await client.post(
            path, json=request, headers={"Authorization": "Bearer canary"}
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "ok"
        output = capsys.readouterr().out
        assert output.splitlines() == ["authorization-canary-received", path]
        assert "Bearer canary" not in output


async def test_observation_reports_path_and_credential_digest():
    session = {"x-vsr-test-session-id": "provider-path"}
    async with client_for("cli") as client:
        response = await client.post(
            "/provider/v1/chat/completions",
            json=body("hello"),
            headers={**session, "Authorization": "Bearer canary"},
        )
        assert response.status_code == 200
        observed = (await client.get("/debug/last-request", headers=session)).json()
        assert observed["path"] == "/provider/v1/chat/completions"
        assert (
            observed["authorization_sha256"]
            == hashlib.sha256(b"Bearer canary").hexdigest()
        )
        assert "Bearer canary" not in json.dumps(observed)


async def test_demo_toolcall_roundtrip_and_creative_bypass():
    async with client_for("toolcall") as client:
        request = body(
            "Eiffel tower",
            tools=[{"type": "function", "function": {"name": "web_search"}}],
        )
        first = (await client.post("/v1/chat/completions", json=request)).json()
        tool = first["choices"][0]["message"]["tool_calls"][0]
        assert tool["function"]["name"] == "web_search"
        assert first["choices"][0]["finish_reason"] == "tool_calls"
        request["messages"] += [
            first["choices"][0]["message"],
            {
                "role": "tool",
                "tool_call_id": tool["id"],
                "content": "completed in 1889",
            },
        ]
        second = (await client.post("/v1/chat/completions", json=request)).json()
        assert "1887" in second["choices"][0]["message"]["content"]
        creative = (
            await client.post(
                "/v1/chat/completions",
                json=body("write a haiku", tools=request["tools"]),
            )
        ).json()
        assert "tool_calls" not in creative["choices"][0]["message"]
        assert "Bits flow like water" in creative["choices"][0]["message"]["content"]


async def test_demo_toolcall_streams_its_tool_call_and_the_answer_after_it():
    async with client_for("toolcall") as client:
        request = body(
            "What time is it? Use the tool.",
            tools=[{"type": "function", "function": {"name": "get_time"}}],
        )
        request["stream"] = True
        first = await client.post("/v1/chat/completions", json=request)
        chunks = [
            json.loads(line[6:])
            for line in first.text.splitlines()
            if line.startswith("data: {")
        ]
        call = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
        assert call["function"]["name"] == "web_search" and call["index"] == 0
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert first.text.rstrip().endswith("data: [DONE]")
        request["messages"] += [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {key: value for key, value in call.items() if key != "index"}
                ],
            },
            {"role": "tool", "tool_call_id": call["id"], "content": "12:00"},
        ]
        second = await client.post("/v1/chat/completions", json=request)
        assert '"finish_reason":"stop"' in second.text
        assert second.text.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize(
    "prompt,fragment", [("eiffel", "1887"), ("grounded fact", "1889")]
)
async def test_hallucination_keywords(prompt, fragment):
    async with client_for("hallucination") as client:
        response = await client.post("/v1/chat/completions", json=body(prompt))
        assert fragment in response.json()["choices"][0]["message"]["content"]


def test_unknown_scenario_rejected(monkeypatch):
    monkeypatch.setenv("PROVIDER_MOCKER_SCENARIO", "typo")
    with pytest.raises(ValueError, match="unknown PROVIDER_MOCKER_SCENARIO"):
        create_app()


async def test_forbidden_headers_fail_the_request_before_the_fixture_answers():
    async with client_for(
        "default", forbidden_headers=("x-vsr-delegated-credential",)
    ) as client:
        request = body("hello")
        leaked = await client.post(
            "/v1/chat/completions",
            json=request,
            headers={"x-vsr-delegated-credential": "gw-key"},
        )
        assert leaked.status_code == 400
        assert "x-vsr-delegated-credential" in leaked.json()["error"]["message"]
        clean = await client.post("/v1/chat/completions", json=request)
        assert clean.status_code == 200


async def test_cli_holds_a_marked_stream_until_released():
    async with client_for("cli") as client:
        request = body("__mock_held_stream__ hello", stream=True)
        headers = {"x-vsr-test-session-id": "cli-held"}
        answer = asyncio.ensure_future(
            client.post("/provider/v1/chat/completions", json=request, headers=headers)
        )
        state = ""
        for _ in range(100):
            state = (await client.get("/debug/held-stream/cli-held")).json()["state"]
            if state == "holding":
                break
            await asyncio.sleep(0.01)
        assert state == "holding"
        assert not answer.done()
        await client.post("/debug/held-stream/cli-held/release")
        response = await answer
        assert response.text.endswith("data: [DONE]\n\n")
        state = (await client.get("/debug/held-stream/cli-held")).json()["state"]
        assert state == "released"
