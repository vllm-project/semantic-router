"""Exercise the shipped recipe through SR, with no provider or model."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_lab.run.turn_control import Feedback, run_turns


def prefixes(session, steps):
    messages = [{"role": "user", "content": "Check the record."}]
    schema = {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
    }
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": schema}}]
    for i, (key, result) in enumerate(steps, 1):
        if key == "new-instruction":
            messages.append({"role": "user", "content": result})
        else:
            args = {} if key is None else {"key": key}
            fn = {"name": "lookup", "arguments": json.dumps(args)}
            call = {"id": str(i), "type": "function", "function": fn}
            messages += [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": str(i), "content": result},
            ]
        yield json.dumps(
            {
                "session": session,
                "sequence": i,
                "protocol": "openai",
                "request": {
                    "model": "vllm-sr/auto",
                    "messages": messages,
                    "tools": tools,
                },
            }
        )


def replay(config, cases):
    entries = []
    for index, case in enumerate(cases, 1):
        entries.extend(prefixes(index, case))
    return replay_entries(config, entries)


def replay_entries(config, entries):
    entries = [json.dumps({"public": "vllm-sr/auto", "configs": [config]}), *entries]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "result"
        proc = subprocess.run(
            [os.environ["RECIPE_LAB_TOOL_REPLAY_BIN"], "-output", str(output)],
            input="\n".join(entries) + "\n",
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
        if proc.returncode:
            raise AssertionError(proc.stderr[-1500:])
        return [
            json.loads(line)["routes"][0] for line in output.read_text().splitlines()
        ]


@unittest.skipUnless(
    os.environ.get("RECIPE_LAB_TOOL_REPLAY_BIN"), "native replay not built"
)
class ToolRoutingTest(unittest.TestCase):
    def test_caller_feedback_to_native_recipe(self):
        config = yaml.safe_load(
            (Path(__file__).parents[1] / "examples/tool-takeover.yaml").read_bytes()
        )
        responses = iter(
            [
                Feedback("repeated_text", True),
                Feedback("continue"),
                Feedback("ready", verified_checkpoint="checked"),
                Feedback("submitted"),
            ]
        )
        entries = []
        sessions = {}

        def execute(turn):
            session = sessions.setdefault(turn.request_class, len(sessions) + 1)
            record = json.loads(next(prefixes(session, [("key", "result")])))
            if turn.request_class:
                record["request_class_header"] = turn.request_class
            if turn.action == "finalize":
                record["sequence"] = 2
            entries.append(json.dumps(record))
            return next(responses)

        status = run_turns(execute, steps=4, seconds=90, reserve_steps=2)
        self.assertEqual(status, "submitted")
        rows = replay_entries(config, entries)
        self.assertEqual(
            [r["decision"] for r in rows], ["work", "recover", "finish", "finish"]
        )

    def test_operation_cycle_in_example(self):
        config = yaml.safe_load(
            (Path(__file__).parents[1] / "examples/tool-takeover.yaml").read_bytes()
        )
        cycle = [(key, f"observation {i}") for i, key in enumerate("abababab")]
        ordinary = [(key, "observed") for key in "abcadef"]
        rows = replay(config, [cycle, ordinary])
        self.assertEqual(
            [r["decision"] for r in rows],
            ["work"] * 5 + ["repeat", "repeat", "work"] + ["work"] * 7,
        )

    def test_correction_progress_and_blocked_results(self):
        config = yaml.safe_load(
            (Path(__file__).parents[1] / "examples/tool-takeover.yaml").read_bytes()
        )
        invalid = (None, "invalid arguments")
        fail = ("test", "1 failed in 0.1s")
        ok = ("test", "1 passed in 0.1s")
        blocked = ("resource", 'Error: {"error":{"status":"PERMISSION_DENIED"}}')
        cases = [
            ([invalid, ok], ["correct", "work"]),
            (
                [invalid, ("new-instruction", "Give me an overview.")],
                ["correct", "work"],
            ),
            ([invalid, fail, ok], ["correct", "hard", "work"]),
            ([("explore", "[exit code: 1]")], ["work"]),
            ([blocked, blocked], ["blocked", "blocked"]),
            ([fail, ("other", "record found"), ok], ["hard", "hard", "work"]),
            ([fail, ("other", "1 passed in 0.1s"), ok], ["hard", "hard", "work"]),
        ]
        rows = iter(replay(config, [case for case, _ in cases]))
        for case, expected in cases:
            with self.subTest(case=case):
                results = [next(rows) for _ in case]
                self.assertEqual([r["decision"] for r in results], expected, results)
        self.assertIsNone(next(rows, None))
