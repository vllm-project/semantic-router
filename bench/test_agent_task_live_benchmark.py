import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from http import HTTPStatus
from pathlib import Path

import pytest

HALF_SCORE = 0.5
MEAN_SCORE = 0.75
MISSING_HEADER_COUNT = 2
MIN_LONG_HORIZON_TASKS = 28
MIN_LONG_HORIZON_TURNS = 163


@pytest.mark.parametrize(
    ("suite", "task_count", "turn_count", "fingerprint"),
    [
        (
            "smoke",
            4,
            12,
            "d146d1d1e4da82451e81f6f23047e3a829c2e0e54db3d190300c871084fdcb18",
        ),
        (
            "long-horizon",
            28,
            163,
            "8e484ba43ad72d8417b3991170b9edc6b7e6febc5d9faa7f1021096f99ef14d4",
        ),
        (
            "all",
            32,
            175,
            "e21241f01dda73b7796b5e33e31a7e1119bcbd6fab977d1e7d9f045a75954904",
        ),
    ],
)
def test_native_task_and_protocol_snapshots(
    suite: str, task_count: int, turn_count: int, fingerprint: str
) -> None:
    bench = load_benchmark_module()
    tasks = bench.task_specs(suite=suite)
    assert len(tasks) == task_count
    assert sum(len(task.turns) for task in tasks) == turn_count
    assert all(
        sum(bool(turn.expected_terms) for turn in task.turns) == 1 for task in tasks
    )
    snapshot = [
        {
            "task": asdict(task),
            "messages": [
                bench.build_messages(task=task, turn_index=index)
                for index in range(len(task.turns))
            ],
            "chat_bodies": [
                bench.build_body(
                    args=bench.parse_args(["--suite", suite]),
                    task=task,
                    turn_index=index,
                    previous_response_id="",
                )
                for index in range(len(task.turns))
            ],
            "responses": [
                bench.responses_turn_items(
                    task=task, turn_index=index, include_history=True
                )
                for index in range(len(task.turns))
            ],
        }
        for task in tasks
    ]
    payload = json.dumps(
        snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    assert hashlib.sha256(payload.encode()).hexdigest() == fingerprint


@pytest.mark.parametrize(
    ("content", "terms", "score", "missing"),
    [
        ("anything", (), None, []),
        ("", ("one", "two"), 0.0, ["one", "two"]),
        ("PREFIX-ONE-suffix", ("one", "two"), 0.5, ["two"]),
        ("oNe TWO", ("one", "two"), 1.0, []),
        ("A B C", ("a", "b", "c", "d", "e", "f", "g"), 0.4286, ["d", "e", "f", "g"]),
    ],
)
def test_native_grading_keeps_substrings_and_four_decimal_credit(
    content: str,
    terms: tuple[str, ...],
    score: float | None,
    missing: list[str],
) -> None:
    bench = load_benchmark_module()
    assert bench.score_answer(content=content, expected_terms=terms) == (score, missing)


def load_benchmark_module():
    path = Path(__file__).with_name("agent_task_live_benchmark.py")
    spec = importlib.util.spec_from_file_location("agent_task_live_benchmark", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_score_answer_reports_missing_terms():
    bench = load_benchmark_module()

    score, missing = bench.score_answer(
        "ROOT_CAUSE=mutable-default",
        ("ROOT_CAUSE=mutable-default", "FIX=default-factory"),
    )

    assert score == HALF_SCORE
    assert missing == ["FIX=default-factory"]


def test_scored_turn_messages_include_exact_matching_instruction():
    bench = load_benchmark_module()
    task = bench.task_specs("smoke")[0]

    messages = bench.build_messages(task, 2)

    assert "Scoring uses exact substring matching" in messages[-1]["content"]
    assert "ROOT_CAUSE=mutable-default" in messages[-1]["content"]
    assert "FIX=default-factory" in messages[-1]["content"]


def test_chat_request_uses_full_history_without_responses_fields():
    bench = load_benchmark_module()
    args = bench.parse_args(["--protocol", "chat"])
    task = bench.task_specs("smoke")[0]

    body = bench.build_body(args, task, 1, "resp_previous")

    assert body["messages"][0] == {
        "role": "system",
        "content": bench.SYSTEM_INSTRUCTIONS,
    }
    assert task.turns[0].prompt in [
        message.get("content") for message in body["messages"]
    ]
    assert body["max_tokens"] == args.max_tokens
    assert "input" not in body
    assert "instructions" not in body
    assert "max_output_tokens" not in body
    assert "previous_response_id" not in body


def test_responses_full_history_request_uses_native_items():
    bench = load_benchmark_module()
    args = bench.parse_args(
        ["--protocol", "responses", "--continuation-mode", "full-history"]
    )
    task = bench.task_specs("smoke")[0]

    body = bench.build_body(args, task, 1, "resp_previous")

    assert body["instructions"] == bench.SYSTEM_INSTRUCTIONS
    assert body["input"][0] == {
        "type": "message",
        "role": "user",
        "content": task.turns[0].prompt,
    }
    assert [item["type"] for item in body["input"][-3:]] == [
        "function_call",
        "function_call_output",
        "message",
    ]
    assert body["max_output_tokens"] == args.max_tokens
    assert "messages" not in body
    assert "max_tokens" not in body
    assert "previous_response_id" not in body


def test_responses_lineage_sends_only_new_turn_and_previous_response_id():
    bench = load_benchmark_module()
    args = bench.parse_args(
        [
            "--protocol",
            "responses",
            "--continuation-mode",
            "previous-response-id",
        ]
    )
    task = bench.task_specs("smoke")[0]

    body = bench.build_body(args, task, 1, "resp_previous")

    assert body["previous_response_id"] == "resp_previous"
    assert body["instructions"] == bench.SYSTEM_INSTRUCTIONS
    assert task.turns[0].prompt not in json.dumps(body["input"])
    assert [item["type"] for item in body["input"]] == [
        "function_call",
        "function_call_output",
        "message",
    ]


def test_chat_rejects_previous_response_id_continuation():
    bench = load_benchmark_module()

    with pytest.raises(SystemExit):
        bench.parse_args(
            ["--protocol", "chat", "--continuation-mode", "previous-response-id"]
        )


def test_protocol_selects_the_native_endpoint():
    bench = load_benchmark_module()

    assert (
        bench.request_url("http://router.example/v1/", "chat")
        == "http://router.example/v1/chat/completions"
    )
    assert (
        bench.request_url("http://router.example/v1/", "responses")
        == "http://router.example/v1/responses"
    )


def test_responses_fixture_parses_text_usage_and_completion_status():
    bench = load_benchmark_module()
    response = {
        "id": "resp_1",
        "model": "model-b",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "first"},
                    {"type": "output_text", "text": "second"},
                ],
            }
        ],
        "usage": {
            "input_tokens": 21,
            "output_tokens": 8,
            "input_tokens_details": {"cached_tokens": 13},
            "output_tokens_details": {"reasoning_tokens": 5},
        },
    }

    assert bench.response_content(response) == "first\nsecond"
    assert bench.usage_value(response, "prompt_tokens", "input_tokens") == 21
    assert bench.usage_value(response, "completion_tokens", "output_tokens") == 8
    assert bench.cached_tokens(response) == 13
    assert bench.reasoning_tokens(response) == 5
    assert bench.finish_reason(response) == "completed"


def test_responses_lineage_dry_run_is_byte_stable(tmp_path):
    bench = load_benchmark_module()
    args = bench.parse_args(
        [
            "--protocol",
            "responses",
            "--continuation-mode",
            "previous-response-id",
            "--dry-run",
        ]
    )
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first_rows, first_summary = bench.run_tasks(args)
    second_rows, second_summary = bench.run_tasks(args)
    bench.write_outputs(first_rows, first_summary, first_dir)
    bench.write_outputs(second_rows, second_summary, second_dir)

    assert first_rows == second_rows
    assert first_summary == second_summary
    assert first_summary["protocols"] == {"responses": len(first_rows)}
    assert first_summary["continuation_modes"] == {
        "previous-response-id": len(first_rows)
    }
    assert first_rows[0]["previous_response_id_sent"] is False
    assert first_rows[1]["previous_response_id_sent"] is True
    assert first_rows[1]["previous_response_id"] == first_rows[0]["response_id"]
    for filename in ("turns.csv", "turns.jsonl", "summary.json", "summary.md"):
        assert (first_dir / filename).read_bytes() == (
            second_dir / filename
        ).read_bytes()


def test_dry_run_completes_all_tasks(tmp_path):
    bench = load_benchmark_module()
    args = bench.parse_args([])
    args.dry_run = True
    args.output_dir = tmp_path
    args.min_success_rate = 1.0
    args.min_task_score = 1.0
    args.max_tool_loop_violations = 0
    args.max_context_portability_violations = 0
    args.require_router_diagnostics = True
    args.require_router_header = [
        "x-vsr-selected-model",
        "x-vsr-selected-decision",
        "x-vsr-replay-id",
    ]

    rows, summary = bench.run_tasks(args)
    bench.write_outputs(rows, summary, tmp_path)
    failures = bench.validate_summary(args, summary)

    assert len(rows) == len(bench.task_specs()) * 3
    assert summary["success_rate"] == 1.0
    assert summary["task_score_mean"] == 1.0
    assert summary["task_success_rate"] == 1.0
    assert summary["task_instances"] == len(bench.task_specs())
    assert summary["task_exact_success_rate"] == 1.0
    assert summary["missing_router_header_counts"]["x-vsr-replay-id"] == 0
    assert summary["missing_router_header_counts"]["session_phase"] == 0
    assert summary["missing_router_header_counts"]["confidence"] == 0
    assert summary["missing_router_header_counts"]["context_tokens"] == 0
    assert summary["invalid_router_header_counts"]["session_phase"] == 0
    assert summary["invalid_router_header_counts"]["confidence"] == 0
    assert summary["invalid_router_header_counts"]["context_tokens"] == 0
    assert failures == []
    bench.attach_validation_failures(summary, failures)
    bench.write_outputs(rows, summary, tmp_path / "validated")
    written = json.loads((tmp_path / "validated" / "summary.json").read_text())
    assert written["validation_failures"] == []
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "turns.csv").exists()
    assert (tmp_path / "turns.jsonl").exists()
    assert (tmp_path / "summary.md").exists()


def test_long_horizon_suite_repetitions_expand_task_instances():
    bench = load_benchmark_module()
    args = bench.parse_args(["--suite", "long-horizon", "--task-repetitions", "2"])
    args.dry_run = True

    rows, summary = bench.run_tasks(args)
    expected_tasks = len(bench.task_specs("long-horizon"))

    expected_turns = sum(len(task.turns) for task in bench.task_specs("long-horizon"))

    assert len(rows) == expected_turns * 2
    assert summary["task_count"] == expected_tasks
    assert summary["task_names"] == sorted(
        task.name for task in bench.task_specs("long-horizon")
    )
    assert summary["task_instances"] == expected_tasks * 2
    assert summary["scored_task_count"] == expected_tasks
    assert summary["scored_task_names"] == summary["task_names"]
    assert summary["task_success_rate"] == 1.0
    assert rows[0]["task_suite"] == "long-horizon"
    assert rows[0]["task_repetition"] == 0
    assert rows[-1]["task_repetition"] == 1


def test_long_horizon_suite_covers_real_agent_workflows():
    bench = load_benchmark_module()
    tasks = bench.task_specs("long-horizon")
    task_names = {task.name for task in tasks}
    total_turns = sum(len(task.turns) for task in tasks)
    phase_names = {turn.phase for task in tasks for turn in task.turns}

    assert {
        "code-review-followup",
        "research-synthesis",
        "maintainer-handoff",
        "test-fix-iteration",
        "codebase-refactor-planning",
        "research-artifact-review",
        "tool-error-recovery-loop",
        "paper-evidence-audit",
        "multi-agent-delegation",
        "issue-pr-maintenance-loop",
        "configuration-contract-review",
        "repo-bisect-debug",
        "dependency-upgrade-regression",
        "literature-data-extraction",
        "stale-pr-rebase-triage",
        "benchmark-regression-root-cause",
        "paper-figure-quality-review",
        "feature-implementation-loop",
        "research-claim-grounding-loop",
        "tool-timeout-retry-loop",
        "ci-patch-review-loop",
        "paper-rebuttal-revision-loop",
    } <= task_names
    assert len(tasks) >= MIN_LONG_HORIZON_TASKS
    assert total_turns >= MIN_LONG_HORIZON_TURNS
    assert {
        "tool_loop",
        "provider_state",
        "topic_drift",
        "idle_boundary",
    } <= phase_names


def test_summary_tracks_quality_and_continuity_violations():
    bench = load_benchmark_module()
    rows = [
        {
            "task": "a",
            "success": True,
            "status": 200,
            "latency_ms": 10.0,
            "answer_score": 1.0,
            "scored_turn": True,
            "model_switched": False,
            "tool_loop_switch_violation": False,
            "context_portability_violation": False,
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "phase": "final",
            "selected_model": "m1",
            "missing_terms": "",
            "answer_excerpt": "",
        },
        {
            "task": "b",
            "success": True,
            "status": 200,
            "latency_ms": 20.0,
            "answer_score": 0.5,
            "scored_turn": True,
            "model_switched": True,
            "tool_loop_switch_violation": True,
            "context_portability_violation": False,
            "prompt_tokens": 12,
            "completion_tokens": 3,
            "cached_tokens": 0,
            "phase": "tool_loop",
            "selected_model": "m2",
            "missing_terms": "FIX=default-factory",
            "answer_excerpt": "ROOT_CAUSE=mutable-default",
        },
    ]

    summary = bench.summarize(rows, elapsed_seconds=2.0, label="router")

    assert summary["task_score_mean"] == MEAN_SCORE
    assert summary["task_exact_successes"] == 1
    assert summary["task_names"] == ["a", "b"]
    assert summary["scored_task_names"] == ["a", "b"]
    assert summary["tool_loop_switch_violations"] == 1
    assert summary["model_switches"] == 1
    assert (
        summary["missing_router_header_counts"]["x-vsr-selected-model"]
        == MISSING_HEADER_COUNT
    )
    assert summary["failed_tasks"] == [("b", "FIX=default-factory")]

    args = bench.parse_args(["--require-router-header", "x-vsr-selected-model"])
    assert bench.validate_summary(args, summary) == [
        "missing_router_header x-vsr-selected-model: 2 successful requests"
    ]


def test_router_diagnostics_validate_header_values():
    bench = load_benchmark_module()
    rows = [
        {
            "task": "a",
            "success": True,
            "status": 200,
            "latency_ms": 10.0,
            "answer_score": 1.0,
            "scored_turn": True,
            "model_switched": False,
            "tool_loop_switch_violation": False,
            "context_portability_violation": False,
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "phase": "final",
            "selected_model": "m1",
            "missing_terms": "",
            "answer_excerpt": "",
            "x-vsr-selected-model": "m1",
            "x-vsr-selected-decision": "agentic",
            "session_phase": "unknown",
            "confidence": "nan",
            "x-vsr-replay-id": "replay-1",
            "context_tokens": "-1",
        }
    ]

    summary = bench.summarize(rows, elapsed_seconds=1.0, label="router")
    args = bench.parse_args(["--require-router-diagnostics"])

    assert summary["invalid_router_header_counts"]["session_phase"] == 1
    assert summary["invalid_router_header_counts"]["confidence"] == 1
    assert summary["invalid_router_header_counts"]["context_tokens"] == 1
    assert bench.validate_summary(args, summary) == [
        "invalid_router_header session_phase: 1 successful requests",
        "invalid_router_header confidence: 1 successful requests",
        "invalid_router_header context_tokens: 1 successful requests",
    ]


def accounting_row(model, cost, routing_ms, finish, reasoning=0):
    return {
        "task": "a",
        "success": True,
        "status": 200,
        "latency_ms": 10.0,
        "answer_score": 1.0,
        "scored_turn": True,
        "model_switched": False,
        "tool_loop_switch_violation": False,
        "context_portability_violation": False,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "cached_tokens": 0,
        "phase": "final",
        "selected_model": model,
        "missing_terms": "",
        "answer_excerpt": "",
        "reasoning_tokens": reasoning,
        "finish_reason": finish,
        "routing_latency_ms": routing_ms,
        "cost": cost,
        "cost_currency": "USD" if cost is not None else "",
    }


def test_summary_reports_cost_routing_latency_and_truncation():
    bench = load_benchmark_module()
    rows = [
        accounting_row("local", cost=0.0, routing_ms=0.4, finish="stop"),
        accounting_row(
            "cloud", cost=0.002, routing_ms=0.6, finish="length", reasoning=120
        ),
        accounting_row("cloud", cost=None, routing_ms=None, finish="stop"),
    ]

    summary = bench.summarize(rows, elapsed_seconds=1.0, label="router")

    assert summary["selected_model_counts"] == {"cloud": 2, "local": 1}
    assert summary["cost"]["total"] == {"USD": 0.002}
    assert summary["cost"]["priced_requests"] == 2
    assert summary["cost"]["unpriced_requests"] == 1
    assert summary["routing_latency_ms"]["p50"] == 0.5
    assert summary["truncated_requests"] == 1
    assert summary["reasoning_tokens"] == 120


@pytest.mark.parametrize(
    ("trace", "latency"),
    [
        ("", None),
        ('session_phase="user_turn"', None),
        ("routing_latency_ms=0", 0.0),
        ("routing_latency_ms=0.25", 0.25),
    ],
)
def test_trace_fields_preserve_normalized_optional_routing_latency(
    trace: str, latency: float | None
) -> None:
    bench = load_benchmark_module()
    task = bench.task_specs()[0]
    result = bench.response_record(
        status=HTTPStatus.OK,
        headers={"x-vsr-trace": trace},
        payload=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        started=0,
    )
    row = bench.row_from_result(
        args=bench.parse_args([]),
        task=task,
        task_index=0,
        task_repetition=0,
        turn_index=0,
        turn=task.turns[0],
        session_id="native-latency",
        result=result,
        previous_selected_model="",
        previous_response_id="",
    )
    assert row["routing_latency_ms"] == latency
    summary = bench.summarize(rows=[row], elapsed_seconds=1.0, label="native-latency")
    assert summary["routing_latency_ms"]["p50"] == latency
    missing = int(latency is None)
    assert summary["missing_router_header_counts"]["routing_latency_ms"] == missing
    required = bench.parse_args(["--require-router-header", "routing_latency_ms"])
    assert bench.validate_summary(required, summary) == (
        ["missing_router_header routing_latency_ms: 1 successful requests"]
        if missing
        else []
    )


def test_cost_summary_counts_priced_requests_per_currency():
    bench = load_benchmark_module()
    euro = accounting_row("eu", cost=0.01, routing_ms=0.5, finish="stop")
    euro["cost_currency"] = "EUR"
    rows = [
        accounting_row("cloud", cost=0.002, routing_ms=0.5, finish="stop"),
        accounting_row("cloud", cost=0.004, routing_ms=0.5, finish="stop"),
        euro,
        accounting_row("local", cost=None, routing_ms=None, finish="stop"),
    ]

    summary = bench.cost_summary(rows)

    assert summary["total"] == {"EUR": 0.01, "USD": 0.006}
    assert summary["priced_requests_by_currency"] == {"EUR": 1, "USD": 2}
    assert summary["mean_per_priced_request"] == {"EUR": 0.01, "USD": 0.003}
    assert summary["unpriced_requests"] == 1


def test_router_metrics_delta_reports_cost_and_mean_routing_latency():
    bench = load_benchmark_module()
    before = bench.parse_metrics_text(
        'llm_model_cost_total{currency="USD",model="cloud"} 0.5\n'
        "llm_model_routing_latency_seconds_sum 1.0\n"
        "llm_model_routing_latency_seconds_count 10\n"
    )
    after = bench.parse_metrics_text(
        'llm_model_cost_total{currency="USD",model="cloud"} 0.75\n'
        'llm_model_routing_latency_seconds_bucket{le="0.005"} 12\n'
        "llm_model_routing_latency_seconds_sum 1.5\n"
        "llm_model_routing_latency_seconds_count 14\n"
    )

    delta = bench.metrics_delta(before, after)

    assert delta["cost_by_model"] == {"cloud": {"USD": 0.25}}
    assert delta["routing_decisions"] == 4
    assert delta["routing_latency_ms_mean"] == 125.0


def test_accounting_headers_must_be_non_negative_numbers():
    bench = load_benchmark_module()

    assert bench.valid_router_header_value("x-vsr-cost", "0.000054")
    assert bench.valid_router_header_value("routing_latency_ms", "0.412")
    assert not bench.valid_router_header_value("x-vsr-cost", "-1")
    assert not bench.valid_router_header_value("routing_latency_ms", "fast")
