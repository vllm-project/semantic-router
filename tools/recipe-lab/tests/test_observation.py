"""Private payloads enter probes only. Shadow answers cannot enter policy evidence."""

import json
import os

import pytest
from recipe_lab.evidence import semantic_shadow as shadow
from recipe_lab.evidence import signal_evidence, stream_progress


def test_aborted_stream_is_not_a_zero_cost_or_a_completed_generation():
    row = {
        "id": "r",
        "request_id": "a",
        "selected_model": "large",
        "decision": "lane",
        "streaming": True,
        "lifecycle_state": "aborted",
        "terminal_reason": "client_canceled",
        "request_body": "secret",
        "cost_accounting": {
            "generation": {"output_limit": 50, "truncated": True, "no_answer": True}
        },
        "route_diagnostics": {
            "stage_timings": {
                "upstream": {
                    "start_ms": 20,
                    "duration_ms": 130,
                    "first_event_ms": 25,
                    "first_reasoning_ms": 30,
                    "hold_keepalives": 2,
                }
            }
        },
    }
    other = {
        **row,
        "id": "s",
        "completion_tokens": 30,
        "lifecycle_state": "completed",
        "terminal_reason": "done",
        "route_diagnostics": {
            "stage_timings": {
                "upstream": {
                    "start_ms": 20,
                    "duration_ms": 250,
                    "first_event_ms": 21,
                    "first_reasoning_ms": 22,
                    "first_answer_ms": 180,
                    "first_live_release_ms": 181,
                }
            }
        },
    }
    result = stream_progress.report(
        [
            row,
            other,
            {**row, "id": "t", "route_diagnostics": {}},
            {**other, "from_cache": True},
            {**other, "selected_model": "other"},
        ],
        "large",
        100,
        90,
    )
    assert result["usage"] == {"unknown": 2, "complete": 1}
    assert result["unreconciled_tokens"] == 60
    assert result["waits"] == {"unknown": 1, "late_answer": 1, "no_answer_by_limit": 1}
    assert result["requests"][0]["upstream"]["first_reasoning_ms"] == 10
    assert result["requests"][0]["generation"] == {"output_limit": 50}
    assert "secret" not in json.dumps(result)
    assert (
        stream_progress.report([row], "large", 200)["reported_completion_tokens"]
        is None
    )
    with pytest.raises(ValueError, match="duplicate"):
        stream_progress.report([row, row], "large", 100)


class Fake:
    model = "example"

    def __init__(self):
        self.sent = []

    def ask(self, state, questions):
        self.sent.append((state, set(questions)))
        if "result" in questions:
            return {"result": {"choice": "failure", "probabilities": {"failure": 0.91}}}
        if "feedback" in questions:
            raise TimeoutError()
        return {"role": {"choice": "work", "confidence": 0.4}}


def test_only_complete_eligible_fallback_prompts_are_observed():
    payload = {
        "protocol": "openai",
        "request": {"messages": [{"role": "user", "content": "private"}]},
    }
    row = {"decision": "work", "request_id": "a"}

    def skip(_):
        pytest.fail("no tool probe")

    for change in ({"decision": "hard"}, {"tool_window": {"action": "hold"}}):
        assert (
            shadow.probe({**row, **change}, payload, "work", 200, skip)[0]
            == "protected"
        )
    assert (
        shadow.probe(
            row, {**payload, "request_class_header": "auxiliary"}, "work", 200, skip
        )[0]
        == "protected"
    )
    assert shadow.probe(row, payload, "work", 3, skip)[0] == "over_limit"
    assert (
        shadow.probe({**row, "prompt_truncated": True}, payload, "work", 200, skip)[0]
        == "incomplete"
    )
    assert shadow.probe(row, payload, "work", 200, skip)[1][1] == ("role",)
    assert shadow.choice({"choice": "bogus"}, shadow.RESULT, 0) == "unknown"


@pytest.mark.skipif(
    not os.environ.get("RECIPE_LAB_TOOL_PROGRESS_BIN"), reason="native helper not built"
)
def test_native_shadow_uses_one_paired_result_and_no_future_messages(tmp_path):
    base = [
        {"role": "system", "content": "hidden"},
        {"role": "user", "content": "private"},
    ]

    def tool(result, args='{"key":"x"}', call_id="c"):
        fn = {"name": "lookup", "arguments": args}
        call = {"id": "c", "type": "function", "function": fn}
        return [
            *base,
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "content": result, "tool_call_id": call_id},
        ]

    cases = [
        base,
        [
            *base,
            {"role": "assistant", "content": "previous", "reasoning_content": "hidden"},
            {"role": "user", "content": "please redo"},
        ],
        tool("unexpected mismatch in value"),
        tool("1 failed in 0.1s"),
        tool("unexpected mismatch", args="{}"),
        tool("1 passed in 0.1s"),
        tool("unexpected " + "x" * 1200),
        tool("unexpected mismatch", call_id="orphan"),
    ]
    rows = []
    prefixes = []
    schema = {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
    }
    fn = {"name": "lookup", "parameters": schema}
    for i, messages in enumerate(cases, 1):
        rows.append({"request_id": str(i), "decision": "work"})
        prefixes.append(
            {
                "request_id": str(i),
                "session": str(i),
                "sequence": 1,
                "split": "dev",
                "request": {
                    "model": "auto",
                    "messages": messages,
                    "tools": [{"type": "function", "function": fn}],
                },
            }
        )
    packet = tmp_path / "packet"
    stream = tmp_path / "requests"
    packet.write_text(
        json.dumps({"schema": signal_evidence.SCHEMA, "requests": rows, "split": "dev"})
    )

    def run(client):
        stream.write_text("".join(json.dumps(x) + "\n" for x in prefixes))
        return shadow.analyze(
            packet,
            stream,
            os.environ["RECIPE_LAB_TOOL_PROGRESS_BIN"],
            "auto",
            "work",
            client=client,
            minimum=0.7,
        )

    dry = run(None)
    assert dry["calls"] == 0 and dry["unknown_rate"] is None
    fake = Fake()
    result = run(fake)
    assert result["calls"] == 3, result["requests"]
    assert result["labels"] == {
        "role.unknown": 2,
        "feedback.unknown": 1,
        "result.failure": 1,
    }
    assert result["counts"]["would_review"] == 1 and result["counts"]["errors"] == 1
    assert "private" not in fake.sent[-1][0] and "hidden" not in str(fake.sent)
    assert "previous" in fake.sent[1][0] and "mismatch" in fake.sent[-1][0]
    assert "private" not in json.dumps(result) and "mismatch" not in json.dumps(result)
    prefixes[-1]["split"] = "test"
    with pytest.raises(ValueError, match="development"):
        run(fake)
    assert len(fake.sent) == 3
