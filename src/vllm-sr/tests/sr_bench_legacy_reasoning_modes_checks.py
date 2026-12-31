from __future__ import annotations

import contextlib
import copy
import json
import os
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import requests
from cli.sr_bench import contracts
from cli.sr_bench.canonical import digest
from cli.sr_bench.contracts import (
    DEFAULT_LIMITS,
    MAX_REQUEST_BODY_BYTES,
    SESSION_AWARE,
    encode_request_body,
    plan,
    run_request_body,
)
from cli.sr_bench.engine import Engine
from cli.sr_bench.legacy_mmlu import grade_answer, normalize_records
from cli.sr_bench.legacy_reasoning import (
    CONFIGURATIONS,
    ENVIRONMENT,
    MAX_EXPORT_BYTES,
    inspect_runtime,
)
from cli.sr_bench.legacy_reasoning_explicit_cot import validate_case as validate_xc_case
from cli.sr_bench.legacy_reasoning_export import export_manifest as export_plain
from cli.sr_bench.legacy_reasoning_modes import (
    FIELD,
    export_manifest,
    selection_identity,
)
from cli.sr_bench.report import make_report
from cli.sr_bench.service import PREFIX, Handler, Server
from cli.sr_bench.store import Store
from cli.sr_bench.transport import SESSION_ID_HEADER, effective_request
from cli.vsr_trace import TRACE_HEADER
from sr_bench_legacy_reasoning_native_checks import (
    native_python,
    original_mmlu_rows,
    source_bundle,
    wait_for_run,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("SR_BENCH_NATIVE_REASONING_TESTS") != "1",
    reason="Run make test-sr-bench-legacy-reasoning for the pinned native runtime",
)


def mmlu_rows(count: int, **fields: Any) -> list[dict[str, Any]]:
    return [
        {
            "question_id": index,
            "question": f"MMLU question {index}?",
            "options": ["first", "second", "N/A"],
            "answer": "A",
            "category": "science",
            "cot_content": None,
            **fields,
        }
        for index in range(count)
    ]


def mmlu_bundle(directory: Path, rows: list[dict[str, Any]]) -> Path:
    """The synthetic native sources, with the given rows as the MMLU-Pro source."""
    path = source_bundle(directory=directory)
    data = json.loads(path.read_text())
    (directory / "mmlu.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    data["sources"].append(
        {
            "dataset": "TIGER-Lab/MMLU-Pro",
            "configuration": None,
            "split": "test",
            "revision": "fixture-v1",
            "path": "mmlu.jsonl",
        }
    )
    path.write_text(json.dumps(data))
    return path


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    inspect_runtime()
    rows = [
        {**row, "cot_content": "REFERENCE-EXPLANATION" if index % 2 == 0 else None}
        for index, row in enumerate(mmlu_rows(12))
    ]
    return mmlu_bundle(tmp_path_factory.mktemp("mode-sources"), rows)


class ConditionTarget(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        self.server.request_paths.append(self.path)
        self.server.request_headers.append(
            {key.lower(): value for key, value in self.headers.items()}
        )
        if self.server.fail:
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type",
            "text/event-stream" if body.get("stream") else "application/json",
        )
        if config_hash := self.headers.get("X-VSR-Bench-Expected-Config-Hash"):
            trace = [f"config_hash={json.dumps(config_hash)}"]
            if self.server.child_usage:
                trace.append(
                    f"model_usage={json.dumps(json.dumps(self.server.child_usage))}"
                )
            else:
                trace.append("inference_calls=1")
            self.send_header(TRACE_HEADER, ", ".join(trace))
            self.send_header("x-vsr-selected-model", body["model"])
        self.end_headers()
        finish = "length" if self.server.truncated else "stop"
        usage = self.server.usage
        if not body.get("stream"):
            response = {
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish,
                        "message": {
                            "role": "assistant",
                            "content": self.server.answer,
                            "reasoning_content": "Answer: B",
                        },
                    }
                ],
                "usage": usage,
            }
            self.wfile.write(json.dumps(response).encode())
            return
        events = [
            {
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": "Answer: B"},
                    }
                ],
            },
            {
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": self.server.answer},
                        "finish_reason": finish,
                    }
                ],
            },
        ]
        if usage is not None:
            events.append({"model": body["model"], "choices": [], "usage": usage})
        for event in events:
            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.flush()
        if not self.server.incomplete_stream:
            self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def target() -> Any:
    server = ThreadingHTTPServer(("127.0.0.1", 0), ConditionTarget)
    server.requests = []
    server.request_paths = []
    server.request_headers = []
    server.answer = "Answer: A"
    server.fail = False
    server.truncated = False
    server.incomplete_stream = False
    server.child_usage = None
    server.usage = {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 2, "cache_creation_tokens": 1},
        "completion_tokens_details": {"reasoning_tokens": 1},
    }
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def template(
    target: Any, modes: tuple[str, ...] = ("NR", "NR_REASONING", "XC")
) -> dict[str, Any]:
    profiles = []
    for index, mode in enumerate(modes):
        profile = {
            "id": f"condition-{index}",
            "kind": "mom" if mode == "Router_NR" else "single",
            "model": "Qwen3-fixture",
            "base_url": f"http://127.0.0.1:{target.server_port}/v1",
        }
        if mode == "Router_NR":
            profile["config_hash"] = "fixture-config"
        if mode == "AR":
            profile["request_params"] = {"reasoning_effort": "medium"}
        profiles.append(profile)
    return {
        "version": "sr-bench-1.0",
        "profile": "smoke",
        "cost_policy": "capability_only",
        "targets": profiles,
        "limits": {
            "concurrency": 1,
            "total_timeout_s": 15,
            "idle_timeout_s": 5,
            "max_run_seconds": 180,
            "case_timeout_s": 30,
        },
        FIELD: {
            "version": 1,
            "conditions": [
                {"target_id": profile["id"], "mode": mode}
                for profile, mode in zip(profiles, modes, strict=True)
            ],
        },
    }


@pytest.mark.parametrize("dataset", [*CONFIGURATIONS, "mmlu-pro"])
def test_one_native_selection_preserves_plain_cases_and_formats_xc(
    dataset: str, bundle: Path, target: Any
) -> None:
    compiled = export_manifest(
        manifest=template(target),
        dataset=dataset,
        source_bundle=bundle,
        samples_per_category=1,
    )
    contract = compiled[FIELD]
    if dataset != "mmlu-pro":
        plain = export_plain(
            manifest={},
            dataset=dataset,
            source_bundle=bundle,
            samples_per_category=1,
        )
        assert [
            case
            for case in compiled["cases"]
            if not case["benchmark"].endswith("-explicit-cot")
        ] == plain["cases"]
    xc = contract["conditions"][-1]
    has_cot = any(member["has_cot"] for member in contract["members"][:10])
    assert xc["status"] == ("planned" if has_cot else "skipped")
    assert not target.requests
    if has_cot:
        cases = [
            case
            for case in compiled["cases"]
            if case["benchmark"].endswith("-explicit-cot")
        ]
        observed = native_python(
            source="""
import json,sys
from reasoning.dataset_factory import DatasetFactory
from reasoning.dataset_interface import Question
request=json.load(sys.stdin)
dataset=DatasetFactory.create_dataset(request["dataset"])
print(json.dumps([dataset.format_prompt(Question(**row), "explicit_cot") for row in request["questions"]]))
""",
            payload={
                "dataset": dataset,
                "questions": [case["answer"]["question"] for case in cases],
            },
        )
        assert [case["messages"][0]["content"] for case in cases] == observed
        assert {case["answer"]["plain_case"]["id"] for case in cases} == {
            member["plain_id"] for member in contract["members"]
        }
    assert all(
        "REFERENCE-" not in json.dumps(case["messages"])
        for case in compiled["cases"]
        if not case["benchmark"].endswith("-explicit-cot")
    )


def test_native_aliases_and_control_names(bundle: Path, target: Any) -> None:
    arguments = {
        "manifest": template(target),
        "source_bundle": bundle,
        "samples_per_category": 1,
    }
    assert export_manifest(dataset="gpqa", **arguments) == export_manifest(
        dataset="gpqa-main", **arguments
    )
    for model, parameter, off, on in (
        ("DeepSeek-V3.1", "thinking", False, True),
        ("Qwen3-fixture", "enable_thinking", False, True),
        ("gpt-oss-fixture", "reasoning_effort", "low", "high"),
    ):
        source = template(target)
        for profile in source["targets"]:
            profile["model"] = model
        compiled = export_manifest(
            manifest=source,
            dataset="mmlu-pro",
            source_bundle=bundle,
            samples_per_category=1,
        )
        assert (
            compiled["targets"][0]["request_params"]["chat_template_kwargs"][parameter]
            == off
        )
        assert (
            compiled["targets"][1]["request_params"]["chat_template_kwargs"][parameter]
            == on
        )
        assert compiled[FIELD]["conditions"][2]["controls"] == {}


def only_source_bundle(bundle: Path, dataset: str) -> Path:
    """A bundle over the same files that lists one native source and no other."""
    data = json.loads(bundle.read_text())
    data["sources"] = [item for item in data["sources"] if item["dataset"] == dataset]
    assert len(data["sources"]) == 1
    path = bundle.with_name("only-" + dataset.replace("/", "-") + ".json")
    path.write_text(json.dumps(data))
    return path


def plain_cases_of(compiled: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        case
        for case in compiled["cases"]
        if not case["benchmark"].endswith("-explicit-cot")
    ]


def test_mmlu_alone_exports_original_mmlu_questions(bundle: Path, target: Any) -> None:
    only = only_source_bundle(bundle, "cais/mmlu")
    compiled = export_manifest(
        manifest=template(target),
        dataset="mmlu",
        source_bundle=only,
        samples_per_category=1,
    )
    contract = compiled[FIELD]
    assert contract["selection"]["dataset"] == "mmlu"
    assert [
        (item["dataset"], item["configuration"], item["split"])
        for item in contract["source"]["files"]
    ] == [("cais/mmlu", "all", "test")]
    plain = plain_cases_of(compiled)
    assert {case["benchmark"] for case in plain} == {"legacy-mmlu"}
    rows = {row["question"]: row for row in original_mmlu_rows(4)}
    assert len(plain) == 2
    for case in plain:
        question = case["answer"]
        row = rows[question["question"]]
        assert question["category"] == row["subject"]
        assert question["options"] == row["choices"]
        assert question["correct_answer"] == chr(ord("A") + row["answer"])
        prompt = case["messages"][0]["content"]
        assert question["question"] in prompt
        assert all(choice in prompt for choice in row["choices"])
    # Original MMLU has no explanations, so the first-ten rule skips XC.
    xc = contract["conditions"][-1]
    assert (xc["status"], xc["reason"]) == ("skipped", "native_first_ten_have_no_cot")
    assert len(compiled["execution_cells"]) == 4
    assert len(plain_cases_of(compiled)) == len(compiled["cases"])
    assert not target.requests


def test_mmlu_selects_original_mmlu_not_mmlu_pro_when_both_sources_exist(
    bundle: Path, target: Any
) -> None:
    arguments = {
        "manifest": template(target),
        "source_bundle": bundle,
        "samples_per_category": 1,
    }
    original = export_manifest(dataset="mmlu", **arguments)
    pro = export_manifest(dataset="mmlu-pro", **arguments)
    for compiled, name, source in (
        (original, "mmlu", "cais/mmlu"),
        (pro, "mmlu-pro", "TIGER-Lab/MMLU-Pro"),
    ):
        contract = compiled[FIELD]
        assert contract["selection"]["dataset"] == name
        assert {item["dataset"] for item in contract["source"]["files"]} == {source}
        assert {case["benchmark"] for case in plain_cases_of(compiled)} == {
            "legacy-" + name
        }
    assert all(
        case["answer"]["question"].startswith("Original MMLU item ")
        for case in plain_cases_of(original)
    )
    assert "Original MMLU item" not in json.dumps(pro["cases"])
    assert original["plan_sha256"] != pro["plan_sha256"]
    assert original[FIELD]["selection_sha256"] != pro[FIELD]["selection_sha256"]


def test_original_mmlu_conditions_run_through_the_real_native_bridge(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING")),
        dataset="mmlu",
        source_bundle=only_source_bundle(bundle, "cais/mmlu"),
        categories=["anatomy"],
        samples_per_category=1,
    )
    (case,) = plain_cases_of(compiled)
    target.answer = "Answer: " + case["answer"]["correct_answer"]
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    assert len(target.requests) == 2
    assert all(row["correct"] for row in store.results(run["id"]))
    assert all(request["messages"] == case["messages"] for request in target.requests)
    report = make_report(store, run["id"])
    assert {row["benchmark"] for row in report["benchmarks"]} == {"legacy-mmlu"}
    assert all(
        [item["category"] for item in condition["categories"]] == ["anatomy"]
        for condition in report[FIELD]["conditions"]
    )


def test_native_first_ten_rule_does_not_filter_individual_questions(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    data = json.loads(bundle.read_text())
    entry = next(
        source
        for source in data["sources"]
        if source["dataset"] == "TIGER-Lab/MMLU-Pro"
    )
    rows = [
        json.loads(line)
        for line in (bundle.parent / entry["path"]).read_text().splitlines()
    ]
    for index, row in enumerate(rows):
        row["cot_content"] = "REFERENCE-ONLY-ELEVENTH" if index == 10 else "   "
    source = tmp_path / "mmlu.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    local = tmp_path / "bundle.json"
    local.write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "fixture",
                "sources": [{**entry, "path": source.name}],
            }
        )
    )
    skipped = export_manifest(
        manifest=template(target), dataset="mmlu-pro", source_bundle=local
    )
    assert skipped[FIELD]["conditions"][-1]["reason"] == "native_first_ten_have_no_cot"
    assert len(skipped["execution_cells"]) == 24
    with pytest.raises(ValueError, match="No executable"):
        export_manifest(
            manifest=template(target, ("XC",)), dataset="mmlu-pro", source_bundle=local
        )
    rows[0]["cot_content"] = "REFERENCE-FIRST"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    enabled = export_manifest(
        manifest=template(target), dataset="mmlu-pro", source_bundle=local
    )
    assert len(enabled["execution_cells"]) == 36
    assert enabled[FIELD]["selection_sha256"] != skipped[FIELD]["selection_sha256"]


def test_case_sets_no_condition_uses_do_not_count_against_the_export_limit(
    bundle: Path, target: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This exercises the worker's own bound, so lift the service's request limit
    # that every export is also checked against.
    monkeypatch.setattr(contracts, "MAX_REQUEST_BODY_BYTES", MAX_EXPORT_BYTES)
    entry = next(
        source
        for source in json.loads(bundle.read_text())["sources"]
        if source["dataset"] == "TIGER-Lab/MMLU-Pro"
    )
    text = "word " * (12 * 1024 * 1024 // 5)
    rows = [
        {
            "question_id": index,
            "question": f"{index} {text}",
            "options": ["first", "second", "N/A"],
            "answer": "A",
            "category": "science",
            "cot_content": None,
        }
        for index in range(2)
    ]
    local = tmp_path / "bundle.json"
    local.write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "fixture",
                "sources": [{**entry, "path": "mmlu.jsonl"}],
            }
        )
    )

    def compile_with(*modes: str) -> dict[str, Any]:
        (tmp_path / "mmlu.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        return export_manifest(
            manifest=template(target, modes), dataset="mmlu-pro", source_bundle=local
        )

    # The plain cases take under half of the limit; the explicit ones alone exceed it.
    skipped = compile_with("NR", "XC")
    assert skipped[FIELD]["conditions"][-1]["reason"] == "native_first_ten_have_no_cot"
    rows[0]["cot_content"] = "REFERENCE-FIRST"
    unrequested = compile_with("NR", "NR_REASONING")
    for compiled in (skipped, unrequested):
        assert {case["benchmark"] for case in compiled["cases"]} == {"legacy-mmlu-pro"}
        content = json.dumps(compiled, indent=2, ensure_ascii=False).encode()
        assert len(content) < MAX_EXPORT_BYTES
    with pytest.raises(ValueError, match="exceeds the supported byte limit"):
        compile_with("NR", "XC")


@pytest.mark.parametrize(
    ("modes", "benchmarks"),
    [
        (("NR", "NR_REASONING"), {"legacy-mmlu-pro"}),
        (("XC",), {"legacy-mmlu-pro-explicit-cot"}),
    ],
    ids=["plain-only", "explicit-only"],
)
def test_requested_case_sets_keep_the_members_of_the_full_selection(
    modes: tuple[str, ...], benchmarks: set[str], bundle: Path, target: Any
) -> None:
    full = export_manifest(
        manifest=template(target), dataset="mmlu-pro", source_bundle=bundle
    )
    compiled = export_manifest(
        manifest=template(target, modes), dataset="mmlu-pro", source_bundle=bundle
    )
    assert {case["benchmark"] for case in compiled["cases"]} == benchmarks
    assert compiled[FIELD]["members"] == full[FIELD]["members"]
    assert compiled[FIELD]["selection_sha256"] == full[FIELD]["selection_sha256"]
    by_id = {case["id"]: case for case in full["cases"]}
    assert all(case == by_id[case["id"]] for case in compiled["cases"])


@pytest.mark.parametrize("model", ["unknown-fixture", "gpt-4"])
def test_unrepresentable_native_controls_fail_without_http(
    model: str, bundle: Path, target: Any
) -> None:
    source = template(target)
    for profile in source["targets"]:
        profile["model"] = model
    with pytest.raises(ValueError, match=r"(Unknown model|Unsupported reasoning)"):
        export_manifest(
            manifest=source,
            dataset="mmlu-pro",
            source_bundle=bundle,
            samples_per_category=1,
        )
    assert not target.requests


@pytest.mark.parametrize(
    "default", [{"temperature": 0}, {"max_tokens": DEFAULT_LIMITS["max_output_tokens"]}]
)
def test_explicit_defaults_match_omitted_defaults_across_conditions(
    default: dict[str, Any], bundle: Path, target: Any
) -> None:
    source = template(target, ("NR", "NR_REASONING"))
    source["targets"][0]["request_params"] = dict(default)
    compiled = export_manifest(
        manifest=source,
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    bodies = [
        {**compiled["sampling"], **profile["request_params"]}
        for profile in compiled["targets"]
    ]
    for body in bodies:
        body.pop("chat_template_kwargs")
    expected = {"temperature": 0, "max_tokens": DEFAULT_LIMITS["max_output_tokens"]}
    assert bodies == [expected, expected]
    assert not target.requests


def _run(document: dict[str, Any], store: Store) -> dict[str, Any]:
    engine = Engine(store)
    try:
        run = engine.start(document, request_key="once")
        wait_for_run(store=store, run_id=run["id"])
        assert engine.start(document, request_key="once")["id"] == run["id"]
        return store.get(run["id"])
    finally:
        engine.close()


def repeated_bundle(directory: Path, dataset: str, identical: bool) -> Path:
    if dataset == "hellaswag":
        row = {
            "ind": 7,
            "ctx": "A person opens a door.",
            "endings": ["walks through", "flies away", "vanishes", "turns blue"],
            "label": "0",
            "activity_label": "diy",
        }
        unique = {**row, "ind": 8}
        repeated = {
            **row,
            "ctx": row["ctx"] if identical else "A person opens a window.",
        }
        partitions = [
            ("train", None, [row, unique, repeated]),
            ("validation", None, [repeated]),
        ]
    else:
        row = {
            "Record ID": "7",
            "Question": "Which option is first?",
            "Correct Answer": "first",
            "A": "first",
            "B": "second",
            "Subject": "Physics",
            "Explanation": "The first option is first.",
        }
        unique = {**row, "Record ID": "8"}
        repeated = {
            **row,
            "Question": (
                row["Question"] if identical else "Which option precedes second?"
            ),
        }
        partitions = [("train", "gpqa_main", [row, unique, repeated, repeated])]
    sources = []
    for split, configuration, rows in partitions:
        path = directory / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sources.append(
            {
                "dataset": "hellaswag" if dataset == "hellaswag" else "Idavidrein/gpqa",
                "configuration": configuration,
                "split": split,
                "path": path.name,
                "revision": "repeated-native-fixture-v1",
            }
        )
    bundle_path = directory / "bundle.json"
    bundle_path.write_text(
        json.dumps({"version": 1, "kind": "fixture", "sources": sources})
    )
    return bundle_path


@pytest.mark.parametrize("dataset", ["hellaswag", "gpqa-main"])
@pytest.mark.parametrize("identical", [False, True])
def test_repeated_rows_keep_all_condition_receipts_and_denominators(
    dataset: str, identical: bool, target: Any, tmp_path: Path
) -> None:
    bundle_path = repeated_bundle(
        directory=tmp_path, dataset=dataset, identical=identical
    )
    request = template(target, ("NR", "NR_REASONING", "AR", "XC"))
    compiled = export_manifest(
        manifest=request, dataset=dataset, source_bundle=bundle_path
    )
    assert compiled == export_manifest(
        manifest=request, dataset=dataset, source_bundle=bundle_path
    )
    plain = export_plain(manifest={}, dataset=dataset, source_bundle=bundle_path)
    assert [
        case
        for case in compiled["cases"]
        if not case["benchmark"].endswith("-explicit-cot")
    ] == plain["cases"]
    cases = plain["cases"]
    members = compiled[FIELD]["members"]
    assert len(cases) == len(members) == 4
    assert [member.get("native_question_occurrence", 0) for member in members] == [
        0,
        0,
        1,
        2,
    ]
    assert "native_question_occurrence" not in members[0]
    assert cases[0]["answer"]["question_id"] == cases[2]["answer"]["question_id"]
    assert (cases[0]["answer"] == cases[2]["answer"]) is identical
    assert cases[2]["answer"] == cases[3]["answer"]
    assert len({member["plain_id"] for member in members}) == 4
    assert len({member["xc_id"] for member in members}) == 4
    for case, member in zip(cases, members, strict=True):
        assert case["metadata"].get("native_question_occurrence", 0) == member.get(
            "native_question_occurrence", 0
        )
    for case in compiled["cases"]:
        if case["benchmark"].endswith("-explicit-cot"):
            assert case["metadata"].get("native_question_occurrence", 0) == case[
                "answer"
            ]["plain_case"]["metadata"].get("native_question_occurrence", 0)
    assert not target.requests
    store = Store(tmp_path / "store")
    run = _run(compiled, store)
    assert run["status"] == "completed"
    planned_calls = 12 if dataset == "hellaswag" else 16
    calls = store.calls(run["id"])
    assert (
        len(target.requests)
        == len(calls)
        == len(store.results(run["id"]))
        == planned_calls
    )
    assert {(call["case_id"], call["target_id"]) for call in calls} == {
        (cell["case_id"], cell["target_id"]) for cell in compiled["execution_cells"]
    }
    case_map = {case["id"]: case for case in compiled["cases"]}
    assert Counter(
        json.dumps(call["request"]["effective_body"], sort_keys=True) for call in calls
    ) == Counter(json.dumps(body, sort_keys=True) for body in target.requests)
    assert all(
        call["request"]["messages"] == case_map[call["case_id"]]["messages"]
        for call in calls
    )
    conditions = make_report(store, run["id"])[FIELD]["conditions"]
    for condition in conditions:
        skipped = condition["mode"] == "XC" and dataset == "hellaswag"
        expected = 0 if skipped else 4
        metric = condition["summary"]
        assert metric["total"] == metric["completed"] == metric["correct"] == expected
        assert metric["accuracy"] == (None if skipped else 1)
        assert (
            sum(category["total"] for category in condition["categories"]) == expected
        )
    print(
        json.dumps(
            {
                "repeated_conditions": {
                    "dataset": dataset,
                    "identical": identical,
                    "selected": 4,
                    "occurrences": [
                        member.get("native_question_occurrence", 0)
                        for member in members
                    ],
                    "requests": len(target.requests),
                    "denominators": [
                        condition["summary"]["total"] for condition in conditions
                    ],
                }
            }
        )
    )


def test_repeated_mmlu_id_keeps_both_rows_in_every_condition(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    source = next(
        entry
        for entry in json.loads(bundle.read_text())["sources"]
        if entry["dataset"] == "TIGER-Lab/MMLU-Pro"
    )
    row = {
        "question_id": 7,
        "question": "Which option is first?",
        "options": ["first", "second"],
        "answer": "A",
        "category": "ordering",
        "cot_content": "Use the position of each option.",
    }
    (tmp_path / source["path"]).write_text(
        json.dumps(row)
        + "\n"
        + json.dumps({**row, "question": "Which option is second?", "answer": "B"})
        + "\n"
    )
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps({"version": 1, "kind": "fixture", "sources": [source]}))
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING", "AR", "XC", "Router_NR")),
        dataset="mmlu-pro",
        source_bundle=path,
    )
    first, second = compiled[FIELD]["members"]
    assert first["native_id"] == second["native_id"] == "7"
    assert first["plain_id"] == "legacy-mmlu-pro/7"
    assert first["plain_id"] != second["plain_id"] and first["xc_id"] != second["xc_id"]
    assert "native_question_occurrence" not in first
    assert second["native_question_occurrence"] == 1
    assert not target.requests
    store = Store(tmp_path / "store")
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    results = store.results(run["id"])
    assert len(target.requests) == len(results) == 10
    for condition in make_report(store, run["id"])[FIELD]["conditions"]:
        prefix = "xc_id" if condition["mode"] == "XC" else "plain_id"
        assert {
            result["case_id"]: result["correct"]
            for result in results
            if result["target_id"] == condition["target_id"]
        } == {first[prefix]: True, second[prefix]: False}
        assert condition["summary"]["total"] == 2
        assert condition["summary"]["accuracy"] == 0.5


def test_mmlu_diagnostic_grades_like_the_native_runner_for_every_choice_shape() -> None:
    shapes = [
        ["Yes", "No"],
        ["No", "Yes"],
        ["yes", "no"],
        ["Yes", "No", "N/A"],
        ["True", "False"],
        ["First", "Second", "Third"],
    ]
    responses = [
        "Option A",
        "Answer: A",
        "ANSWER: b.",
        "The correct answer is B.",
        "Yes, that is correct.",
        "I said no earlier.\nYes",
        "No\nb\nc\nd\ne",
        "It is false",
        "I am unsure",
        "",
    ]
    rows = [
        (options, reference, response)
        for options in shapes
        for reference in ("A", "B")
        for response in responses
    ]
    native = native_python(
        source="""
import json,sys
from reasoning.dataset_interface import Question
from reasoning.reasoning_mode_eval import _is_correct_answer
from reasoning.router_reason_bench_multi_dataset import extract_answer
graded = []
for options, reference, response in json.load(sys.stdin):
    question = Question(question_id="1", category="c", question="q", options=options,
                        correct_answer=reference, cot_content=None, metadata=None)
    answer = extract_answer(response=response, question=question)
    graded.append([answer, bool(_is_correct_answer(question=question, predicted_answer=answer))])
print(json.dumps(graded))
""",
        payload=rows,
    )
    for (options, reference, response), expected in zip(rows, native, strict=True):
        case = normalize_records(
            [
                {
                    "question_id": 1,
                    "question": "q",
                    "category": "c",
                    "options": options,
                    "answer": reference,
                }
            ]
        )[0]
        graded = grade_answer(case, response)
        assert [graded["answer"], graded["correct"]] == expected, (
            options,
            reference,
            response,
        )


def test_yes_no_mmlu_record_is_graded_alike_in_every_condition(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    source = next(
        entry
        for entry in json.loads(bundle.read_text())["sources"]
        if entry["dataset"] == "TIGER-Lab/MMLU-Pro"
    )
    rows = [
        {
            "question_id": 1,
            "question": "Is water wet?",
            "options": ["Yes", "No"],
            "answer": "A",
            "category": "science",
            "cot_content": "Think about water.",
        },
        {
            "question_id": 2,
            "question": "Which option is first?",
            "options": ["first", "second", "third"],
            "answer": "A",
            "category": "science",
            "cot_content": "Use the position of each option.",
        },
    ]
    (tmp_path / source["path"]).write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps({"version": 1, "kind": "fixture", "sources": [source]}))
    target.answer = "Option A"
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING", "AR", "XC", "Router_NR")),
        dataset="mmlu-pro",
        source_bundle=path,
    )
    yes_no, ordinary = compiled[FIELD]["members"]
    assert "binary_choices" in next(
        case["metadata"]
        for case in compiled["cases"]
        if case["id"] == yes_no["plain_id"]
    )
    store = Store(tmp_path / "store")
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    results = store.results(run["id"])
    assert len(target.requests) == len(results) == 10
    for condition in make_report(store, run["id"])[FIELD]["conditions"]:
        prefix = "xc_id" if condition["mode"] == "XC" else "plain_id"
        assert {
            result["case_id"]: (result["answer"], result["correct"])
            for result in results
            if result["target_id"] == condition["target_id"]
        } == {yes_no[prefix]: (None, False), ordinary[prefix]: ("A", True)}
        assert condition["summary"]["accuracy"] == 0.5


@pytest.mark.parametrize("location", ["member", "plain", "xc", "paired_plain"])
@pytest.mark.parametrize("occurrence", [None, True, 0, -1, "1", 1.5, 2])
def test_altered_occurrence_is_rejected_before_condition_dispatch(
    location: str, occurrence: Any, target: Any, tmp_path: Path
) -> None:
    bundle_path = repeated_bundle(
        directory=tmp_path, dataset="gpqa-main", identical=True
    )
    compiled = export_manifest(
        manifest=template(target), dataset="gpqa-main", source_bundle=bundle_path
    )
    section = compiled[FIELD]
    member = section["members"][2]
    cases = {case["id"]: case for case in compiled["cases"]}
    plain, xc = cases[member["plain_id"]], cases[member["xc_id"]]
    modified = {
        "member": member,
        "plain": plain["metadata"],
        "xc": xc["metadata"],
        "paired_plain": xc["answer"]["plain_case"]["metadata"],
    }[location]
    if occurrence is None:
        modified.pop("native_question_occurrence")
    else:
        modified["native_question_occurrence"] = occurrence
    member["plain_sha256"], member["xc_sha256"] = digest(plain), digest(xc)
    section["selection_sha256"] = selection_identity(section)
    compiled.pop("plan_sha256")
    if location in {"xc", "paired_plain"}:
        with pytest.raises(ValueError):
            validate_xc_case(
                case=xc, config=compiled["benchmark_options"][xc["benchmark"]]
            )
    engine = Engine(Store(tmp_path / "invalid-store"))
    try:
        with pytest.raises(ValueError, match=r"occurrence|identity|paired plain"):
            engine.start(compiled)
    finally:
        engine.close()
    assert not target.requests


def test_repeated_member_order_is_validated_when_hashes_are_refreshed(
    target: Any, tmp_path: Path
) -> None:
    bundle_path = repeated_bundle(
        directory=tmp_path, dataset="gpqa-main", identical=True
    )
    compiled = export_manifest(
        manifest=template(target), dataset="gpqa-main", source_bundle=bundle_path
    )
    section = compiled[FIELD]
    section["members"][2], section["members"][3] = (
        section["members"][3],
        section["members"][2],
    )
    section["selection_sha256"] = selection_identity(section)
    compiled.pop("plan_sha256")
    engine = Engine(Store(tmp_path / "out-of-order"))
    try:
        with pytest.raises(ValueError, match="occurrence differs from its order"):
            engine.start(compiled)
    finally:
        engine.close()
    assert not target.requests


def test_modes_use_real_native_and_streaming_paths(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    compiled = export_manifest(
        manifest=template(target, ("standard", "reasoning", "AR", "XC", "Router_NR")),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    assert len(target.requests) == 5
    assert all(row["correct"] for row in store.results(run["id"]))
    calls = store.calls(run["id"])
    assert [call["request"]["effective_body"] for call in calls] == target.requests
    assert target.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert target.requests[1]["chat_template_kwargs"] == {"enable_thinking": True}
    assert target.requests[2]["reasoning_effort"] == "medium"
    assert all(
        not ({"reasoning_effort", "chat_template_kwargs"} & request.keys())
        for request in target.requests[3:]
    )
    assert (
        target.requests[0]["messages"]
        == target.requests[1]["messages"]
        == target.requests[2]["messages"]
    )
    report = make_report(store, run["id"])[FIELD]
    for condition in report["conditions"]:
        metric = condition["summary"]
        assert metric["accuracy"] == 1
        assert metric["completion_prompt_ratio"] == pytest.approx(0.3)
        assert metric["reported_reasoning_tokens"] == 1
        assert metric["time_per_completion_token_ms"] > 0
        assert len(condition["categories"]) == 1
    assert len(report["plain_quality_deltas"]) == 2
    assert all(row["accuracy_delta"] == 0 for row in report["plain_quality_deltas"])
    assert make_report(Store(tmp_path), run["id"])[FIELD] == report
    before = len(target.requests)
    native = native_python(
        source="""
import json,sys
from openai import OpenAI
from reasoning.dataset_factory import DatasetFactory
from reasoning.dataset_interface import Question
from reasoning.router_reason_bench_multi_dataset import process_question_single
request=json.load(sys.stdin)
question=Question(**request["question"])
client=OpenAI(base_url=request["url"],api_key="fixture",max_retries=0)
rows=[process_question_single(client=client,model="Qwen3-fixture",question=question,
dataset=DatasetFactory.create_dataset("mmlu-pro"),prompt_mode=mode,max_tokens=4096,
temperature=0,ar_extra_body={"chat_template_kwargs":{"enable_thinking":True}})
for mode in ("NR","AR","XC")]
print(json.dumps([row["is_correct"] for row in rows]))
""",
        payload={
            "url": f"http://127.0.0.1:{target.server_port}/v1",
            "question": next(
                case
                for case in compiled["cases"]
                if case["benchmark"].endswith("-explicit-cot")
            )["answer"]["question"],
        },
    )
    assert native == [True, True, True]
    assert len(target.requests) == before + 3
    assert "chat_template_kwargs" not in target.requests[-1]
    assert target.requests[-1]["messages"] == next(
        call["request"]["effective_body"]["messages"]
        for call in calls
        if call["target_id"] == "condition-3"
    )


def test_one_endpoint_and_model_is_one_comparison_across_target_kinds(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    source = template(target, ("NR", "NR_REASONING"))
    source["targets"][1].update(kind="mom", config_hash="fixture-config")
    compiled = export_manifest(
        manifest=source,
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    conditions = compiled[FIELD]["conditions"]
    assert conditions[0]["group"] == conditions[1]["group"]
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    deltas = make_report(store, run["id"])[FIELD]["plain_quality_deltas"]
    assert [row["target_id"] for row in deltas] == ["condition-1"]


def test_a_trailing_slash_keeps_one_comparison_on_one_chat_endpoint(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    source = template(target, ("NR", "NR_REASONING"))
    source["targets"][1]["base_url"] += "/"
    compiled = export_manifest(
        manifest=source,
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    conditions = compiled[FIELD]["conditions"]
    assert conditions[0]["group"] == conditions[1]["group"]
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    assert set(target.request_paths) == {"/v1/chat/completions"}
    deltas = make_report(store, run["id"])[FIELD]["plain_quality_deltas"]
    assert [row["target_id"] for row in deltas] == ["condition-1"]


@pytest.mark.parametrize(
    ("fault", "expected_accuracy"),
    [
        ("reasoning-only", 0),
        ("ambiguous", 0),
        ("limit", 0),
        ("missing-usage", 1),
        ("zero-output", 1),
        ("http", 0),
        ("stream", 0),
    ],
)
def test_incomplete_output_and_usage_remain_explicit(
    fault: str, expected_accuracy: int, bundle: Path, target: Any, tmp_path: Path
) -> None:
    if fault == "reasoning-only":
        target.answer = ""
    elif fault == "ambiguous":
        target.answer = "Answer: A or B"
    elif fault == "limit":
        target.truncated = True
    elif fault == "missing-usage":
        target.usage = None
    elif fault == "zero-output":
        target.usage["completion_tokens"] = 0
    elif fault == "http":
        target.fail = True
    elif fault == "stream":
        target.incomplete_stream = True
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING")),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=2,
    )
    store = Store(tmp_path)
    run = _run(compiled, store)
    report = make_report(store, run["id"])[FIELD]
    assert all(row["summary"]["total"] == 2 for row in report["conditions"])
    assert report["conditions"][0]["summary"]["accuracy"] == expected_accuracy
    assert len(target.requests) == (1 if fault in {"http", "stream"} else 4)
    if fault in {"limit", "missing-usage", "zero-output", "http", "stream"}:
        assert (
            report["conditions"][0]["summary"]["time_per_completion_token_ms"] is None
        )
    assert all(
        call["reasoning"] == "Answer: B"
        for call in store.calls(run["id"])
        if call.get("reasoning")
    )


@pytest.mark.parametrize(
    "change",
    [
        "profile",
        "cell",
        "prompt",
        "member",
        "skip",
        "source",
        "selection",
        "settings",
        "declaration",
    ],
)
def test_frozen_condition_changes_fail_before_dispatch(
    change: str, bundle: Path, target: Any
) -> None:
    compiled = export_manifest(
        manifest=template(target),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    altered = copy.deepcopy(compiled)
    if change == "profile":
        altered["targets"][0]["request_params"] = {"reasoning_effort": "high"}
    elif change == "cell":
        altered["execution_cells"][0]["target_id"] = "condition-1"
    elif change == "prompt":
        altered["cases"][0]["messages"][0]["content"] = "Changed"
    elif change == "member":
        altered[FIELD]["members"][0]["native_sha256"] = "f" * 64
    elif change == "skip":
        altered[FIELD]["conditions"][-1]["reason"] = "different"
    elif change == "settings":
        altered["targets"][0]["session_mode"] = "session_aware"
        altered[FIELD]["conditions"][0]["target"]["session_mode"] = "session_aware"
    elif change == "declaration":
        # Sent as JSON, each condition's copy is no longer the plan's own target.
        altered = json.loads(json.dumps(altered))
        for item in altered[FIELD]["conditions"]:
            item["target"]["session_mode"] = "session_aware"
    elif change == "source":
        altered[FIELD]["source"]["files"][0]["sha256"] = "f" * 64
        altered[FIELD]["selection_sha256"] = selection_identity(altered[FIELD])
    else:
        altered[FIELD]["selection"]["categories"] = ["different"]
        altered[FIELD]["selection_sha256"] = selection_identity(altered[FIELD])
    with pytest.raises(ValueError):
        plan(altered)
    assert not target.requests


@pytest.mark.parametrize("change", ["prompt", "reference", "native-question"])
def test_plain_only_mmlu_edits_with_refreshed_hashes_fail_before_dispatch(
    change: str, bundle: Path, target: Any
) -> None:
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING")),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    altered = copy.deepcopy(compiled)
    case = altered["cases"][0]
    if change == "prompt":
        case["messages"][0]["content"] += "\nA sentence the dataset never had."
    elif change == "reference":
        case["answer"] = "B" if case["answer"] == "A" else "A"
    else:
        case["metadata"].setdefault("native_question", {})["question"] = "Other?"
    member = next(
        item for item in altered[FIELD]["members"] if item["plain_id"] == case["id"]
    )
    member["plain_sha256"] = digest(case)
    with pytest.raises(ValueError, match=r"native question|CoT eligibility"):
        plan(altered)
    assert not target.requests


def test_plain_mmlu_requests_never_carry_the_source_explanation_or_stored_identity(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING")),
        dataset="mmlu-pro",
        source_bundle=bundle,
    )
    assert "REFERENCE-EXPLANATION" not in json.dumps(compiled)
    hashes = {
        case["metadata"]["native_question"]["explanation_sha256"]
        for case in compiled["cases"]
    }
    assert hashes
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "completed", store.results(run["id"])
    assert target.requests
    sent = json.dumps(target.requests)
    assert "REFERENCE-EXPLANATION" not in sent
    assert not any(value in sent for value in hashes)


def test_native_grader_failure_keeps_unattempted_conditions_in_denominators(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    target.answer = "Answer: AB"
    compiled = export_manifest(
        manifest=template(target),
        dataset="commonsenseqa",
        source_bundle=bundle,
        samples_per_category=2,
    )
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "failed"
    assert len(target.requests) == 1
    conditions = make_report(store, run["id"])[FIELD]["conditions"]
    assert [row["summary"]["total"] for row in conditions] == [2, 2, 0]
    assert [row["summary"]["accuracy"] for row in conditions] == [0, 0, None]
    assert conditions[-1]["skip_reason"] == "native_first_ten_have_no_cot"
    assert all(row["summary"]["completion_prompt_ratio"] is None for row in conditions)
    logs = list((tmp_path / "runs" / run["id"]).glob("*/harness.log"))
    assert len(logs) == 1 and "TypeError" in logs[0].read_text()


def test_skipped_targets_still_require_valid_frozen_profiles(
    bundle: Path, target: Any
) -> None:
    compiled = export_manifest(
        manifest=template(target),
        dataset="arc",
        source_bundle=bundle,
        samples_per_category=1,
    )
    assert compiled[FIELD]["conditions"][-1]["status"] == "skipped"
    compiled[FIELD]["conditions"][-1]["target"]["api_key"] = "forbidden-fixture-key"
    with pytest.raises(ValueError, match="raw credentials"):
        plan(compiled)
    assert not target.requests


def test_validation_uses_actual_frozen_template_kwargs(
    bundle: Path, target: Any
) -> None:
    source = template(target)
    source["sampling"] = {"chat_template_kwargs": {"date_string": "fixture-date"}}
    compiled = export_manifest(
        manifest=source,
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    altered = copy.deepcopy(compiled)
    for profile in (
        altered["targets"][0],
        altered[FIELD]["conditions"][0]["target"],
    ):
        profile["request_params"]["chat_template_kwargs"].pop("date_string", None)
    with pytest.raises(ValueError, match="non-reasoning"):
        plan(altered)
    assert not target.requests


def shared_nested_kwargs_template(
    target: Any, modes: tuple[str, ...]
) -> dict[str, Any]:
    """A template whose shared sampling and AR control both use chat_template_kwargs."""
    source = template(target, modes)
    source["sampling"] = {"chat_template_kwargs": {"date_string": "fixture-date"}}
    source["targets"][-1]["request_params"] = {
        "chat_template_kwargs": {"enable_thinking": True}
    }
    return source


@pytest.mark.parametrize("modes", [("NR", "AR"), ("AR",)])
def test_ar_keeps_the_shared_nested_template_kwargs(
    modes: tuple[str, ...], bundle: Path, target: Any
) -> None:
    # The runtime replaces a shared object with a target's own, so an AR control
    # declared there must carry what the other conditions still send.
    compiled = export_manifest(
        manifest=shared_nested_kwargs_template(target, modes),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    messages = [{"role": "user", "content": "probe"}]
    sent = [
        effective_request(profile, messages, compiled["sampling"])[
            "chat_template_kwargs"
        ]
        for profile in compiled["targets"]
    ]
    assert sent == [
        {"date_string": "fixture-date", "enable_thinking": mode == "AR"}
        for mode in modes
    ]
    assert not target.requests


def test_validation_uses_actual_frozen_ar_template_kwargs(
    bundle: Path, target: Any
) -> None:
    compiled = export_manifest(
        manifest=shared_nested_kwargs_template(target, ("NR", "AR")),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    altered = copy.deepcopy(compiled)
    for profile in (
        altered["targets"][1],
        altered[FIELD]["conditions"][1]["target"],
    ):
        profile["request_params"]["chat_template_kwargs"].pop("date_string", None)
    with pytest.raises(ValueError, match="non-reasoning"):
        plan(altered)
    assert not target.requests


@pytest.mark.parametrize("session_mode", [None, "session_aware"])
def test_condition_and_category_reports_preserve_the_wire_session_mode(
    session_mode: str | None, bundle: Path, target: Any, tmp_path: Path
) -> None:
    source = template(target, ("NR",))
    if session_mode is not None:
        source["targets"][0]["session_mode"] = session_mode
    compiled = export_manifest(
        manifest=source,
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=2,
    )
    store = Store(tmp_path)
    run = _run(compiled, store)
    assert run["status"] == "completed"
    calls = store.calls(run["id"])
    assert len(calls) == len(target.request_headers) == 2
    for call, headers in zip(calls, target.request_headers, strict=True):
        if session_mode == "session_aware":
            assert call["session_id"]
            assert headers[SESSION_ID_HEADER] == call["session_id"]
        else:
            assert "session_id" not in call
            assert SESSION_ID_HEADER not in headers
    report = make_report(store, run["id"])
    condition = report[FIELD]["conditions"][0]
    for metric in (
        report["summary"]["targets"][0],
        condition["summary"],
        condition["categories"][0],
    ):
        assert metric["continuity"]["session_mode"] == (session_mode or "stateless")


def test_endpoint_token_ratio_is_not_router_child_usage(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    target.child_usage = {
        "version": 1,
        "complete": True,
        "calls": [
            {"model": model, "usage": {"prompt_tokens": 20, "completion_tokens": 3}}
            for model in ("first-model", "second-model")
        ],
    }
    compiled = export_manifest(
        manifest=template(target, ("Router_NR",)),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    store = Store(tmp_path)
    run = _run(compiled, store)
    report = make_report(store, run["id"])
    assert report["summary"]["targets"][0]["tokens"]["input_tokens"] == 40
    row = report[FIELD]["conditions"][0]["summary"]
    assert row["avg_prompt_tokens"] == 10
    assert row["avg_completion_tokens"] == 3
    assert row["completion_prompt_ratio"] == pytest.approx(0.3)
    assert len(target.requests) == 1


def test_real_cli_exports_runs_reports_and_reopens_store(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    source = tmp_path / "template.json"
    source.write_text(json.dumps(template(target, ("NR", "NR_REASONING", "XC"))))
    frozen = tmp_path / "conditions.json"
    export_command = [
        sys.executable,
        "-m",
        "cli.sr_bench.legacy_reasoning_modes",
        "--dataset",
        "mmlu-pro",
        "--source-bundle",
        str(bundle),
        "--manifest",
        str(source),
        "--output",
        str(frozen),
        "--samples-per-category",
        "1",
    ]
    exported = subprocess.run(
        export_command, capture_output=True, text=True, check=True
    )
    assert json.loads(exported.stdout)["model_requests"] == 0
    assert frozen.stat().st_mode & 0o777 == 0o600
    before = frozen.read_bytes()
    repeated = subprocess.run(
        export_command, capture_output=True, text=True, check=False
    )
    assert repeated.returncode != 0 and frozen.read_bytes() == before
    store = Store(tmp_path / "store")
    server = Server(("127.0.0.1", 0), store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    command = [
        sys.executable,
        "-m",
        "cli.main",
        "benchmark",
        "--url",
        f"http://127.0.0.1:{server.server_port}",
        "--store",
        str(store.root),
        "--no-autostart",
    ]
    try:
        experiment = json.loads(
            subprocess.run(
                [*command, "experiment", "create", "Reasoning conditions"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        document = json.loads(frozen.read_text())
        document["experiment"] = {"id": experiment["id"], "role": "baseline"}
        frozen.write_text(json.dumps(document))
        reviewed = tmp_path / "reviewed.json"
        planned = subprocess.run(
            [
                *command,
                "plan",
                "--manifest",
                str(frozen),
                "--output",
                str(reviewed),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(planned.stdout)["total"] == 3
        run_command = [
            *command,
            "run",
            "--manifest",
            str(reviewed),
            "--idempotency-key",
            "mode-once",
        ]
        result = json.loads(
            subprocess.run(
                run_command, capture_output=True, text=True, check=True
            ).stdout
        )
        run_id = result["run_id"]
        assert len(target.requests) == 3
        subprocess.run(run_command, capture_output=True, text=True, check=True)
        report = json.loads(
            subprocess.run(
                [*command, "report", run_id],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        assert report[FIELD] == result[FIELD]
        # The plain and the explicit-CoT cases share one recorded native runtime.
        assert set(report["provenance"]["runner"]["harnesses"]) == {ENVIRONMENT}
        summary = json.loads(
            subprocess.run(
                [*command, "runs"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        assert FIELD in json.dumps(summary)
        assert len(target.requests) == 3
        assert store.get(run_id)["manifest"]["experiment"]["id"] == experiment["id"]
    finally:
        server.shutdown()
        server.server_close()
        server.engine.close()
        thread.join(timeout=2)
    assert make_report(Store(store.root), run_id)[FIELD] == report[FIELD]
    print(
        json.dumps(
            {
                "cli_http_store": {
                    "conditions": 3,
                    "requests": len(target.requests),
                    "persisted_selection": report[FIELD]["selection_sha256"],
                    "completion_prompt_ratios": [
                        row["summary"]["completion_prompt_ratio"]
                        for row in report[FIELD]["conditions"]
                    ],
                }
            }
        )
    )


def export_conditions(
    sources: Path, source_template: Path, destination: Path
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "cli.sr_bench.legacy_reasoning_modes",
        "--dataset",
        "mmlu-pro",
        "--source-bundle",
        str(sources),
        "--manifest",
        str(source_template),
        "--output",
        str(destination),
    ]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def test_a_plain_only_export_with_long_explanations_runs_through_the_service(
    target: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Together the explanations exceed what the service reads. A plain case never
    # sends one, so the plan must not carry them.
    (tmp_path / "sources").mkdir()
    sources = mmlu_bundle(
        tmp_path / "sources", mmlu_rows(16, cot_content="e" * 600 * 1024)
    )
    source_template = tmp_path / "template.json"
    source_template.write_text(json.dumps(template(target, ("NR", "NR_REASONING"))))
    frozen = tmp_path / "conditions.json"
    exported = export_conditions(sources, source_template, frozen)
    assert exported.returncode == 0, exported.stderr
    sizes: list[int] = []
    read_body = Handler._body

    def record(self: Handler) -> dict[str, Any]:
        sizes.append(int(self.headers["Content-Length"]))
        return read_body(self)

    monkeypatch.setattr(Handler, "_body", record)
    store = Store(tmp_path / "store")
    server = Server(("127.0.0.1", 0), store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "cli.main",
                "benchmark",
                "--url",
                f"http://127.0.0.1:{server.server_port}",
                "--store",
                str(store.root),
                "--no-autostart",
                "run",
                "--manifest",
                str(frozen),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        server.engine.close()
        thread.join(timeout=2)
    assert run.returncode == 0, run.stderr
    assert len(target.requests) == 32
    # The export measures exactly the request the service reads.
    body = run_request_body(json.loads(frozen.read_text()))
    assert sizes == [len(encode_request_body(body))]
    assert sizes[0] <= MAX_REQUEST_BODY_BYTES


def test_an_export_the_service_would_reject_fails_before_it_is_written(
    target: Any, tmp_path: Path
) -> None:
    # The prompts themselves are too large to submit, so none can be left out.
    (tmp_path / "sources").mkdir()
    sources = mmlu_bundle(
        tmp_path / "sources", mmlu_rows(4, question="Q" * 1200 * 1024)
    )
    source_template = tmp_path / "template.json"
    source_template.write_text(json.dumps(template(target, ("NR", "NR_REASONING"))))
    frozen = tmp_path / "conditions.json"
    exported = export_conditions(sources, source_template, frozen)
    assert exported.returncode != 0
    assert "8 MiB" in exported.stderr
    assert not frozen.exists()


def registered_targets(
    compiled: dict[str, Any], settings: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """What an operator registers: each planned target with settings the plan never carried."""
    return [
        {
            **item,
            "api_key_env": "FIXTURE_SERVICE_KEY",
            "prices": {
                item["model"]: {
                    "input": 1,
                    "cached_input": 0.1,
                    "cache_write": 2,
                    "output": 3,
                }
            },
            **(settings or {}).get(item["id"], {}),
        }
        for item in compiled["targets"]
    ]


@contextlib.contextmanager
def registry_service(
    root: Path, compiled: dict[str, Any], registered: list[dict[str, Any]]
) -> Iterator[tuple[Server, str, dict[str, str]]]:
    """A service whose operator registered these targets and the plan's harness options."""
    (root / "targets.json").write_text(json.dumps(registered))
    (root / "benchmark-options.json").write_text(
        json.dumps(compiled["benchmark_options"])
    )
    server = Server(("127.0.0.1", 0), Store(root), "fixture-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            server,
            f"http://127.0.0.1:{server.server_port}{PREFIX}",
            {
                "Authorization": "Bearer fixture-token",
                "X-SR-Bench-Actor-ID": "alice",
                "X-SR-Bench-Actor-Role": "write",
            },
        )
    finally:
        server.shutdown()
        server.server_close()
        server.engine.close()
        thread.join(timeout=2)


def test_registered_targets_with_more_settings_than_the_frozen_plan_run_through_the_service(
    bundle: Path, target: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The service runs the target its operator registered. That target adds a
    # credential reference, prices and a session mode the exported plan never carried.
    monkeypatch.setenv("FIXTURE_SERVICE_KEY", "fixture-key")
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING")),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    registered = registered_targets(
        compiled,
        {item["id"]: {"session_mode": SESSION_AWARE} for item in compiled["targets"]},
    )
    with registry_service(tmp_path, compiled, registered) as (server, url, headers):
        review = requests.post(
            url + "/plans", headers=headers, json={"manifest": compiled}, timeout=30
        )
        assert review.status_code == 200, review.text
        frozen = review.json()["manifest"]
        assert frozen["targets"] == registered
        assert [item["target"] for item in frozen[FIELD]["conditions"]] == registered
        started = requests.post(
            url + "/runs",
            headers=headers,
            json={"manifest": frozen, "idempotency_key": "registered"},
            timeout=30,
        )
        assert started.status_code == 201, started.text
        run_id = started.json()["id"]
        wait_for_run(store=server.store, run_id=run_id)
        report = make_report(server.store, run_id)[FIELD]
    assert len(target.requests) == 2
    assert {item["authorization"] for item in target.request_headers} == {
        "Bearer fixture-key"
    }
    assert all(SESSION_ID_HEADER in item for item in target.request_headers)
    for condition in report["conditions"]:
        assert condition["categories"][0]["continuity"]["session_mode"] == SESSION_AWARE


def test_a_skipped_condition_is_not_held_to_the_registered_settings(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    # The skipped explicit-CoT condition never runs, so the service never resolves
    # it, and what it declared is not compared with what was registered for others.
    compiled = export_manifest(
        manifest=template(target),
        dataset="arc",
        source_bundle=bundle,
        samples_per_category=1,
    )
    skipped = compiled[FIELD]["conditions"][-1]
    assert skipped["status"] == "skipped"
    registered = registered_targets(
        compiled,
        {item["id"]: {"session_mode": SESSION_AWARE} for item in compiled["targets"]},
    )
    with registry_service(tmp_path, compiled, registered) as (_, url, headers):
        review = requests.post(
            url + "/plans", headers=headers, json={"manifest": compiled}, timeout=30
        )
    assert review.status_code == 200, review.text
    conditions = review.json()["manifest"][FIELD]["conditions"]
    assert [item["target"] for item in conditions[:-1]] == registered
    assert conditions[-1] == skipped


def test_registered_targets_on_one_endpoint_must_still_share_their_session_mode(
    bundle: Path, target: Any, tmp_path: Path
) -> None:
    # Neither exported condition declares a session mode, so they look matched.
    # The targets that would run are not, and the comparison would not be.
    compiled = export_manifest(
        manifest=template(target, ("NR", "NR_REASONING")),
        dataset="mmlu-pro",
        source_bundle=bundle,
        samples_per_category=1,
    )
    registered = registered_targets(
        compiled, {"condition-1": {"session_mode": SESSION_AWARE}}
    )
    with registry_service(tmp_path, compiled, registered) as (_, url, headers):
        review = requests.post(
            url + "/plans", headers=headers, json={"manifest": compiled}, timeout=30
        )
    assert review.status_code == 400
    assert "must share session_mode" in review.json()["error"]
    assert not target.requests
