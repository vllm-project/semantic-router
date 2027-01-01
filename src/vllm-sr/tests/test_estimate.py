"""Independent observe estimator, plugin labels, and export boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from cli.estimate.behavior import ForecastEstimator, score_exported_head
from cli.estimate.catalog import catalog, spec_by_name
from cli.estimate.export import export_observe
from cli.estimate.labels import (
    acquire_labels,
    labels_from_plugin_batch,
    labels_from_replay_record,
    tool_features_from_replay_record,
)
from cli.estimate.predictor import ObserveEstimator
from cli.estimate.remaining import (
    remaining_labels_from_replay,
    remaining_steps_from_history,
)
from cli.main import main

CODEX_BATCH = {
    "harness": "codex",
    "session_id": "sess-codex",
    "events": [
        {
            "tool_call_id": "call_1",
            "tool": "Bash",
            "status": "succeeded",
            "started_at": "2026-12-22T12:00:00.000Z",
            "ended_at": "2026-12-22T12:00:01.250Z",
        }
    ],
}
CLAUDE_BATCH = {
    "harness": "claude-code",
    "session_id": "sess-claude",
    "events": [
        {
            "tool_call_id": "toolu_1",
            "tool": "Read",
            "status": "succeeded",
            "started_at": "2026-12-22T12:00:00.000Z",
            "ended_at": "2026-12-22T12:00:00.080Z",
        }
    ],
}


def _llm_rows(n: int = 40) -> list[dict]:
    rows = []
    for index in range(n):
        long = index >= n // 2
        rows.append(
            {
                "session_id": f"s{index}",
                "harness": "codex" if index % 2 == 0 else "claude",
                "model": "m",
                "request_class": "agent",
                "completion_tokens": 200 if long else 20,
                "duration_ms": 800 if long else 120,
                "prompt_tokens": 1000 if long else 200,
                "prompt_chars": 4000 if long else 800,
                "n_messages": 8 if long else 2,
                "n_tool_results": 3 if long else 0,
                "turn_index": 1 if long else 0,
                "in_tool_loop": long,
                "prev_completion": 180 if long else None,
            }
        )
    return rows


def test_plugin_batches_yield_tool_labels_without_private_fields():
    labels = labels_from_plugin_batch(CODEX_BATCH) + labels_from_plugin_batch(
        CLAUDE_BATCH
    )
    assert [row["exec_ms"] for row in labels] == [1250.0, 80.0]
    assert labels[0]["harness"] == "codex"
    assert labels[1]["harness"] == "claude"
    dumped = json.dumps(labels)
    assert "command" not in dumped
    assert "tool_input" not in dumped


def test_collector_wrapped_plugin_events_are_accepted():
    wrapped = {
        "received_at": "2026-12-22T12:00:02.000Z",
        "path": "/api/v1/observability/tool-events",
        "body": CODEX_BATCH,
    }
    labels = labels_from_plugin_batch(wrapped)
    assert len(labels) == 1
    assert labels[0]["exec_ms"] == 1250.0
    assert labels[0]["harness"] == "codex"


def test_plugin_labels_reject_tool_input_or_output():
    leaked = {
        "harness": "codex",
        "session_id": "sess",
        "events": [{**CODEX_BATCH["events"][0], "tool_input": {"command": "secret"}}],
    }
    with pytest.raises(ValueError, match="tool_input"):
        labels_from_plugin_batch(leaked)


def test_replay_record_reads_nested_agent_and_selected_model():
    label = labels_from_replay_record(
        {
            "id": "rec-1",
            "session_id": "sess-codex",
            "agent": {
                "harness": "codex",
                "request_class": "agent",
            },
            "selected_model": "backend-a",
            "prompt_tokens": 10,
            "completion_tokens": 32,
            "duration_ms": 400,
        }
    )
    assert label is not None
    assert label["harness"] == "codex"
    assert label["model"] == "backend-a"
    assert label["request_class"] == "agent"
    estimator = ObserveEstimator().fit(
        [
            {
                **label,
                "prompt_chars": 40,
                "n_messages": 2,
                "n_tool_results": 0,
                "turn_index": 0,
            }
        ]
        * 4
    )
    estimate = estimator.predict(label)
    assert estimate["mode"] == "observe"
    assert estimate["expected_output_length"] is None


def test_refit_clears_previous_regressors():
    estimator = ObserveEstimator().fit(_llm_rows())
    assert estimator.length_model is not None or estimator.length_table
    estimator.fit(_llm_rows(4))
    assert estimator.length_model is None
    assert estimator.length_p90_model is None
    assert estimator.llm_time_model is None
    estimate = estimator.predict(_llm_rows(4)[0])
    assert estimate["output_length"] >= 0


DEFAULT_REPLAY = {
    "id": "rec-default",
    "session_id": "sess-codex",
    "agent": {"harness": "codex", "request_class": "main"},
    "selected_model": "backend-a",
    "prompt_tokens": 100,
    "cached_prompt_tokens": 40,
    "completion_tokens": 24,
    "duration_ms": 300,
    "turn_index": 1,
    "turn_kind": "tool",
    "reasoning_effort": "low",
    "tool_trace": {
        "tool_names": ["exec_command"],
        "offered_tools": ["exec_command", "write_stdin"],
        "steps": [
            {
                "type": "assistant_tool_call",
                "source": "request",
                "role": "assistant",
                "tool_name": "exec_command",
                "tool_call_id": "call_1",
            },
            {
                "type": "client_tool_result",
                "source": "request",
                "role": "tool",
                "tool_call_id": "call_1",
                "status": "succeeded",
            },
        ],
    },
}

RAW_REPLAY = {
    **DEFAULT_REPLAY,
    "id": "rec-raw",
    "prompt": "run pwd",
    "tool_trace": {
        "tool_names": ["exec_command"],
        "offered_tools": ["exec_command", "write_stdin"],
        "steps": [
            {
                "type": "user_input",
                "source": "request",
                "role": "user",
                "text": "run pwd",
            },
            {
                "type": "assistant_tool_call",
                "source": "stream",
                "role": "assistant",
                "tool_name": "exec_command",
                "tool_call_id": "call_1",
                "arguments": '{"cmd":"pwd","workdir":"/tmp/work"}',
                "raw_arguments": '{"cmd":"pwd","workdir":"/tmp/work"}',
            },
            {
                "type": "client_tool_result",
                "source": "request",
                "role": "tool",
                "tool_call_id": "call_1",
                "status": "succeeded",
                "output": " /tmp/work\n",
            },
        ],
    },
}


def test_default_replay_keeps_structure_without_raw_text():
    label = labels_from_replay_record(DEFAULT_REPLAY)
    assert label is not None
    assert label["turn_index"] == 1
    assert label["turn_kind"] == "tool"
    assert label["reasoning_effort"] == "low"
    assert label["in_tool_loop"] is True
    assert label["last_tool_name"] == "exec_command"
    assert label["n_offered_tools"] == 2
    assert label["n_tool_results"] == 1
    assert label.get("had_tool_call") is None
    assert label.get("last_len") is None
    assert label.get("cmd_chars") is None
    dumped = json.dumps(label)
    assert "arguments" not in dumped
    assert "run pwd" not in dumped
    assert tool_features_from_replay_record(DEFAULT_REPLAY) == []


def test_raw_replay_derives_text_and_command_sizes_without_keeping_text():
    label = labels_from_replay_record(RAW_REPLAY)
    assert label is not None
    assert label["user_len"] == len("run pwd")
    assert label["last_tool_chars"] == len(" /tmp/work\n")
    assert label["n_messages"] >= 2
    assert label.get("had_tool_call") is True
    dumped = json.dumps(label)
    assert "run pwd" not in dumped
    assert "pwd" not in dumped
    assert "/tmp/work" not in dumped
    features = tool_features_from_replay_record(RAW_REPLAY)
    assert len(features) == 1
    assert features[0]["cmd_chars"] == len("pwd")
    assert features[0]["tool_call_id"] == "call_1"
    feature_dump = json.dumps(features)
    assert "pwd" not in feature_dump
    assert "arguments" not in feature_dump
    payload = acquire_labels([RAW_REPLAY], [CODEX_BATCH])
    assert payload["tool"][0]["exec_ms"] == 1250.0
    assert payload["tool"][0]["cmd_chars"] == len("pwd")
    assert "pwd" not in json.dumps(payload["tool"])


def test_replay_and_plugin_labels_join_on_session():
    payload = acquire_labels(
        [
            {
                "session_id": "sess-codex",
                "model": "m",
                "prompt_tokens": 10,
                "completion_tokens": 32,
                "duration_ms": 400,
            }
        ],
        [CODEX_BATCH],
    )
    assert payload["plugin_timed_tool_labels"] == 1
    assert payload["joined"][0]["completion_tokens"] == 32
    assert payload["joined"][0]["plugin_tool_ms"] == 1250.0


def test_observe_export_does_not_write_live_expected_length():
    estimator = ObserveEstimator().fit(_llm_rows())
    estimate = estimator.predict(_llm_rows()[0])
    exported = export_observe(estimate)
    assert estimate["mode"] == "observe"
    assert exported["mode"] == "observe"
    assert exported["expected_output_length"] is None
    assert exported["output_length"] == estimate["output_length"]


def test_estimate_labels_command_reads_plugin_events(tmp_path: Path):
    replay = tmp_path / "replay.json"
    plugin = tmp_path / "plugin.json"
    replay.write_text(
        json.dumps(
            [
                {
                    "session_id": "sess-codex",
                    "completion_tokens": 16,
                    "duration_ms": 90,
                    "model": "m",
                }
            ]
        ),
        encoding="utf-8",
    )
    plugin.write_text(json.dumps(CODEX_BATCH), encoding="utf-8")
    result = CliRunner().invoke(
        main,
        ["estimate", "labels", "--replay", str(replay), "--plugin-events", str(plugin)],
    )
    assert result.exit_code == 0, result.output
    assert "llm=1" in result.output
    assert "timed_tool=1" in result.output
    assert "remaining=1" in result.output


def test_catalog_answers_predict_algorithm_apply_and_use():
    names = [row["name"] for row in catalog()]
    assert "remaining_turns" in names
    assert "remaining_steps" in names
    turns = spec_by_name("remaining_turns")
    steps = spec_by_name("remaining_steps")
    assert turns["horizon"] == "task"
    assert steps["horizon"] == "instruction"
    assert turns["consumer"] == "protection_cache_economics"
    assert steps["consumer"] == "session_policy"
    assert spec_by_name("next_tool")["apply"] == "never"
    assert spec_by_name("remaining_tokens")["apply"] == "never"
    for row in catalog():
        assert row["predicts"]
        assert row["algorithm"]
        assert row["apply"]
        assert row["use"]


def test_remaining_labels_keep_turns_steps_and_subagents_separate():
    labels = remaining_labels_from_replay(
        [
            {
                "id": "a1",
                "session_id": "sess",
                "turn_index": 0,
                "completion_tokens": 10,
                "timestamp": "2026-12-22T12:00:00Z",
            },
            {
                "id": "a2",
                "session_id": "sess",
                "turn_index": 0,
                "completion_tokens": 20,
                "timestamp": "2026-12-22T12:00:01Z",
            },
            {
                "id": "a3",
                "session_id": "sess",
                "turn_index": 1,
                "completion_tokens": 5,
                "timestamp": "2026-12-22T12:00:02Z",
            },
            {
                "id": "b1",
                "session_id": "sess",
                "agent_id": "child-1",
                "turn_index": 0,
                "completion_tokens": 7,
                "timestamp": "2026-12-22T12:00:03Z",
            },
        ]
    )
    by_id = {row["record_id"]: row for row in labels}
    assert by_id["a1"]["remaining_steps"] == 2
    assert by_id["a1"]["remaining_turns"] == 1
    assert by_id["a1"]["remaining_tokens"] == 30
    assert by_id["a3"]["remaining_steps"] == 1
    assert by_id["a3"]["remaining_turns"] == 0
    assert by_id["b1"]["scope"] == "subagent"
    assert by_id["a1"]["scope"] == "main"
    assert remaining_steps_from_history([]) == 5
    assert remaining_steps_from_history([9, 9, 9, 9]) == (5 * 4 + 36) / 8
    assert remaining_steps_from_history([1, 1, 1, 40]) == (5 * 4 + 4) / 8
    assert remaining_steps_from_history([2, 2, 8, 8], spent=3) == (2 * 4 + 5 * 2) / 6


def test_remaining_estimator_stays_observe_and_derives_tokens():
    replay = [
        {
            "id": "a1",
            "session_id": "sess",
            "category": "coding",
            "turn_index": 0,
            "completion_tokens": 10,
        },
        {
            "id": "a2",
            "session_id": "sess",
            "category": "coding",
            "turn_index": 1,
            "completion_tokens": 4,
        },
    ]
    labels = remaining_labels_from_replay(replay)
    llm = [
        {
            **row,
            "record_id": row["id"],
            "prompt_tokens": 20,
            "harness": "codex",
            "model": "backend-a",
        }
        for row in replay
    ]
    estimate = (
        ForecastEstimator()
        .fit(llm, remaining_rows=labels)
        .predict(
            {**llm[0], **labels[0]},
            instruction_request_counts=[2, 2],
            next_output_tokens=100,
        )
    )
    assert estimate["mode"] == "observe"
    assert estimate["remaining_steps"] == remaining_steps_from_history([2, 2])
    assert estimate["remaining_tokens"] == estimate["remaining_steps"] * 100


def test_forecast_estimator_exports_gbm_heads_that_match_python_scores():
    rows = []
    remaining = []
    for index in range(40):
        rows.append(
            {
                "record_id": f"r{index}",
                "session_id": f"s{index}",
                "harness": "codex" if index % 2 == 0 else "claude",
                "model": "m",
                "request_class": "agent",
                "completion_tokens": 40 + index,
                "prompt_tokens": 100 + index,
                "duration_ms": 200 + index,
                "turn_index": index % 3,
                "had_tool_call": index % 2 == 0,
                "in_tool_loop": index % 2 == 0,
            }
        )
        remaining.append(
            {
                "record_id": f"r{index}",
                "remaining_steps": 1 + (index % 5),
                "remaining_turns": index % 4,
                "category": "coding",
            }
        )
    estimator = ForecastEstimator().fit(rows, remaining_rows=remaining)
    model = estimator.export_model()
    assert "next_output_tokens" in model["heads"]
    features = __import__(
        "cli.estimate.features", fromlist=["feature_row"]
    ).feature_row(rows[0], estimator.maps)
    exported = score_exported_head(model["heads"]["next_output_tokens"], features)
    predicted = estimator.predict(rows[0])["output_length"]
    assert abs(exported - predicted) < 1.0


def test_estimate_catalog_command_prints_the_four_questions():
    result = CliRunner().invoke(main, ["estimate", "catalog"])
    assert result.exit_code == 0, result.output
    assert "remaining_turns" in result.output
    assert "predicts:" in result.output
    assert "algorithm:" in result.output
    assert "apply:" in result.output
    assert "use:" in result.output
