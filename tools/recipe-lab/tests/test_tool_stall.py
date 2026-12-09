"""Check the experiment marker through chat history and recipe replay."""

import json
import subprocess
import sys
from pathlib import Path

from recipe_lab.adapters.tool_stall import KEY, WINDOW, annotate_chat, stalled
from recipe_lab.search.rule_replay import select


def pair(index, output="no match", tool="bash"):
    call = {
        "id": str(index),
        "function": {
            "name": tool,
            "arguments": json.dumps({"command": f"grep pattern file{index % 3}"}),
        },
    }
    return [
        {"role": "assistant", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": str(index),
            "content": [{"type": "text", "text": output}],
        },
    ]


def test_escalation_is_once_per_streak_and_retries_are_stable():
    messages = [item for i in range(WINDOW) for item in pair(i)]
    assert not stalled(messages[:-2])
    request = {"messages": messages, "metadata": {"run": "one"}}
    tagged = annotate_chat(request)
    assert tagged == annotate_chat(tagged)
    assert tagged["metadata"] == {"run": "one", KEY: "true"}
    assert request["metadata"] == {"run": "one"}
    assert not stalled(messages + pair(WINDOW))
    assert stalled(messages + pair(WINDOW, "new evidence") + messages)
    assert not stalled(messages[:-2] + pair(10, tool="edit"))
    assert not stalled(
        messages[:-2] + [{"role": "user", "content": "new task"}] + pair(10)
    )
    assert annotate_chat({"messages": [], "metadata": {KEY: "true"}}) == {
        "messages": []
    }


def test_only_completed_matching_calls_count():
    messages = [item for i in range(WINDOW) for item in pair(i)]
    assert not stalled(messages[:-1])
    messages[-1]["tool_call_id"] = "unknown"
    assert not stalled(messages)
    messages[-1]["tool_call_id"] = str(WINDOW - 1)
    messages[0]["tool_calls"][0]["function"]["arguments"] = '{"command":"different"}'
    assert not stalled(messages)


def test_replay_reads_recorded_metadata_match():
    recipe = {
        "decisions": [
            {
                "name": "strong",
                "priority": 2,
                "rules": {
                    "operator": "OR",
                    "conditions": [{"type": "metadata", "name": KEY}],
                },
            },
            {"name": "fast", "priority": 1},
        ]
    }
    for matches, expected in [([KEY], "strong"), ([], "fast")]:
        row = {"signals": {"metadata": matches}}
        assert select(recipe, row, require_decidable=True)["name"] == expected


def test_dsh_replay_reports_only_a_following_request(tmp_path):
    events = []
    for step in range(1, WINDOW + 2):
        events.extend(
            [
                {"type": "status", "phase": "step_start", "step": step},
                {
                    "type": "tool_call",
                    "tool": "bash",
                    "callId": str(step),
                    "input": {"command": "pwd"},
                },
                {"type": "tool_result", "callId": str(step), "result": "same"},
            ]
        )
    log = tmp_path / "stdout.jsonl"
    log.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    script = (
        Path(__file__).parents[1] / "examples/agent-signal-ablation/replay_stalls.py"
    )
    output = subprocess.check_output([sys.executable, str(script), str(log)])
    assert json.loads(output)["after_steps"] == [WINDOW]
