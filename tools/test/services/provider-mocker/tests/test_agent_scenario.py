"""The agent scenario: a harness check's tool round trip with no model behind it."""

import json

import httpx
from provider_mocker.app import create_app
from provider_mocker.settings import Settings

BASH = {
    "type": "function",
    "function": {
        "name": "Bash",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "number"},
            },
            "required": ["command", "timeout"],
        },
    },
}


def agent():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Settings(scenario="agent"))),
        base_url="http://fixture",
    )


async def test_a_shell_command_is_run_with_the_harness_tool_and_its_result_answered():
    asked = "Run the shell command `cat vsr-check.txt` and reply with its output only."
    async with agent() as client:
        first = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": asked}],
                "tools": [BASH],
            },
        )
        call = first.json()["choices"][0]["message"]["tool_calls"][0]
        assert call["function"]["name"] == "Bash"
        assert json.loads(call["function"]["arguments"]) == {
            "command": "cat vsr-check.txt",
            "timeout": 30000,
        }
        second = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [
                    {"role": "user", "content": asked},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "vsr-token-42",
                    },
                ],
                "tools": [BASH],
            },
        )
    assert second.json()["choices"][0]["message"]["content"] == "vsr-token-42"


async def test_a_probe_calls_its_tool_and_a_plain_request_gets_a_reply():
    tool = {
        "type": "function",
        "function": {"name": "get_time", "parameters": {"type": "object"}},
    }
    async with agent() as client:
        probe = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [
                    {"role": "user", "content": "What time is it? Use the tool."}
                ],
                "tools": [tool],
                "stream": True,
            },
        )
        plain = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "Reply only with OK."}],
            },
        )
        prompt = await client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "Draft a clause."}],
            },
        )
    assert '"name": "get_time"' in probe.text or '"name":"get_time"' in probe.text
    assert plain.json()["choices"][0]["message"]["content"] == "OK"
    assert "mock answer" in prompt.json()["choices"][0]["message"]["content"]
