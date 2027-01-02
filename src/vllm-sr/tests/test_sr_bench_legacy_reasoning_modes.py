from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cli.sr_bench.adapters import get_adapter
from cli.sr_bench.candidate_plans import candidate_manifest, validate_candidate_protocol
from cli.sr_bench.canonical import digest
from cli.sr_bench.contracts import BENCHMARK_WEIGHTS, catalog
from cli.sr_bench.legacy_reasoning import CONFIGURATIONS
from cli.sr_bench.legacy_reasoning_explicit_cot import PROTOCOL as XC_PROTOCOL
from cli.sr_bench.legacy_reasoning_explicit_cot import mmlu_plain_case
from cli.sr_bench.legacy_reasoning_mode_report import make_condition_report
from cli.sr_bench.legacy_reasoning_modes import (
    FIELD,
    PROTOCOL,
    _template,
    _validate_member,
    canonical_mode,
    export_manifest,
    native_dataset,
    reasoning_controls,
    selection_identity,
)
from cli.sr_bench.recovery import recovery_plan
from cli.sr_bench.report import ComparisonValidator
from cli.sr_bench.store import Store, run_summary
from test_sr_bench_replay import record


def template(mode: str = "NR") -> dict[str, Any]:
    return {
        "version": "sr-bench-1.0",
        "cost_policy": "capability_only",
        "targets": [
            {
                "id": "off",
                "kind": "single",
                "model": "Qwen3-fixture",
                "base_url": "http://127.0.0.1:1/v1",
            }
        ],
        FIELD: {"version": 1, "conditions": [{"target_id": "off", "mode": mode}]},
    }


def condition_pair(mode: str = "NR_REASONING", **peer: Any) -> dict[str, Any]:
    """Two conditions on one endpoint and model; `mode` and `peer` are the second's."""
    source = template("NR")
    source["targets"].append({**source["targets"][0], "id": "on", **peer})
    source[FIELD]["conditions"].append({"target_id": "on", "mode": mode})
    return source


def test_explicit_cot_catalog_keeps_both_plain_protocols() -> None:
    entries = {item["id"]: item for item in catalog()["benchmarks"]}
    for name in (*CONFIGURATIONS, "mmlu-pro"):
        identity = f"legacy-{name}-explicit-cot"
        assert entries[identity]["adapter_version"] == XC_PROTOCOL
        assert identity not in BENCHMARK_WEIGHTS
    assert len(BENCHMARK_WEIGHTS) == 9
    assert get_adapter("legacy-mmlu-pro").version == "bench-mmlu-pro-plain-v1"
    assert get_adapter("legacy-mmlu").version == "bench-reasoning-plain-v1"
    assert get_adapter("legacy-arc").version == "bench-reasoning-plain-v1"
    assert "legacy-math-explicit-cot" not in entries
    assert "legacy-openmathreasoning-explicit-cot" not in entries


def test_mode_catalog_does_not_import_the_optional_runtime() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from cli.sr_bench.contracts import catalog; catalog(); "
            "assert not {'reasoning','datasets','pandas','openai'} & sys.modules.keys()",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_native_mode_checks_require_explicit_collection(
    pytestconfig: pytest.Config,
) -> None:
    suite = Path(__file__).with_name("sr_bench_legacy_reasoning_modes_checks.py")
    assert suite.is_file()
    assert not any(
        suite.match(pattern) for pattern in pytestconfig.getini("python_files")
    )


def test_selection_identity_only_extends_repeated_members() -> None:
    section = {
        "source": {"kind": "fixture"},
        "selection": {"dataset": "hellaswag"},
        "members": [
            {"native_id": "shared", "native_sha256": "a" * 64},
            {"native_id": "unique", "native_sha256": "b" * 64},
        ],
    }
    original = digest(
        [
            section["source"],
            section["selection"],
            [
                [member["native_id"], member["native_sha256"]]
                for member in section["members"]
            ],
        ]
    )
    assert selection_identity(section) == original
    section["members"].append(
        {
            **section["members"][0],
            "native_question_occurrence": 1,
        }
    )
    first_repeat = selection_identity(section)
    section["members"][-1]["native_question_occurrence"] = 2
    assert selection_identity(section) != first_repeat


@pytest.mark.parametrize("metadata", [None, []])
def test_invalid_paired_occurrence_metadata_is_rejected(metadata: Any) -> None:
    section = {
        "selection": {"dataset": "gpqa-main"},
        "source": {},
        "source_revision": "a" * 40,
        "requirements_sha256": "b" * 64,
    }
    plain = {"id": "plain", "metadata": metadata}
    member = {
        "plain_id": "plain",
        "plain_sha256": digest(plain),
        "native_question_occurrence": 1,
    }
    benchmark = "legacy-gpqa-main-explicit-cot"
    case = {
        "benchmark": benchmark,
        "metadata": {"native_question_occurrence": 1},
        "answer": {"plain_case": plain},
    }
    with pytest.raises(ValueError, match="paired plain"):
        _validate_member(
            case=case,
            member=member,
            section=section,
            options={benchmark: section},
            explicit=True,
        )


NATIVE_QUESTION: dict[str, Any] = {
    "question_id": "7",
    "category": "science",
    "question": "Which option is first?",
    "options": ["first", "second", "N/A"],
    "correct_answer": "A",
    "cot_content": "Count from the top.",
    "metadata": None,
}


def mmlu_plain(occurrence: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """A plain MMLU-Pro case and its member, as the compiler freezes them."""
    case = mmlu_plain_case(copy.deepcopy(NATIVE_QUESTION), occurrence)
    member: dict[str, Any] = {
        "native_id": "7",
        "native_sha256": digest(case["metadata"]["native_question"]),
        "has_cot": True,
    }
    if occurrence:
        member["native_question_occurrence"] = occurrence
    return case, member


def validate_mmlu_plain(case: dict[str, Any], member: dict[str, Any]) -> None:
    section = {
        "selection": {"dataset": "mmlu-pro"},
        "source": {},
        "source_revision": "a" * 40,
        "requirements_sha256": "b" * 64,
    }
    _validate_member(
        case=case,
        member=member,
        section=section,
        options={case["benchmark"]: section},
        explicit=False,
    )


@pytest.mark.parametrize("occurrence", [0, 1])
def test_a_plain_mmlu_case_matches_its_native_question(occurrence: int) -> None:
    validate_mmlu_plain(*mmlu_plain(occurrence))


def test_a_plain_mmlu_case_leaves_the_source_explanation_out_of_the_plan() -> None:
    case, _ = mmlu_plain()
    assert NATIVE_QUESTION["cot_content"] not in json.dumps(case)
    # What it keeps is enough to rebuild the case it validates.
    assert mmlu_plain_case(case["metadata"]["native_question"], 0) == case


@pytest.mark.parametrize(
    "other",
    [{"cot_content": "A different explanation."}, {"metadata": {"src": "elsewhere"}}],
    ids=["cot-content", "metadata"],
)
def test_the_frozen_digest_still_covers_an_explanation_the_case_omits(
    other: dict[str, Any],
) -> None:
    case, member = mmlu_plain()
    member["native_sha256"] = digest(
        mmlu_plain_case({**NATIVE_QUESTION, **other}, 0)["metadata"]["native_question"]
    )
    with pytest.raises(ValueError, match=r"native question|CoT eligibility"):
        validate_mmlu_plain(case, member)


@pytest.mark.parametrize(
    "edit",
    [
        lambda case, member: case["messages"][0].update(content="Question: Other?"),
        lambda case, member: case.update(answer="B"),
        lambda case, member: case["metadata"].update(stratum="history"),
        lambda case, member: case["metadata"].update(choice_count=2),
        lambda case, member: (
            case["metadata"]
            .setdefault("native_question", dict(NATIVE_QUESTION))
            .update(question="Other?")
        ),
        lambda case, member: case["metadata"].pop("native_question", None),
        lambda case, member: member.update(has_cot=False),
    ],
    ids=[
        "prompt",
        "reference",
        "category",
        "choice-count",
        "native-question",
        "no-native-question",
        "cot-eligibility",
    ],
)
def test_a_plain_mmlu_case_that_differs_from_its_native_question_is_rejected(
    edit: Any,
) -> None:
    case, member = mmlu_plain()
    edit(case, member)
    with pytest.raises(ValueError, match=r"native question|CoT eligibility"):
        validate_mmlu_plain(case, member)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("NR", "NR"),
        ("standard", "NR"),
        ("NR_REASONING", "NR_REASONING"),
        ("reasoning", "NR_REASONING"),
        ("AR", "AR"),
        ("XC", "XC"),
        ("Router_NR", "Router_NR"),
    ],
)
def test_requested_modes_have_explicit_aliases(requested: str, expected: str) -> None:
    assert canonical_mode(requested) == expected


@pytest.mark.parametrize("mode", ["cot", "ar", "", None, True, ["NR"]])
def test_unknown_modes_are_not_silently_plain(mode: Any) -> None:
    with pytest.raises(ValueError, match="reasoning mode"):
        canonical_mode(mode)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("mmlu", "mmlu"),
        ("MMLU", "mmlu"),
        ("mmlu-pro", "mmlu-pro"),
        ("MMLU-Pro", "mmlu-pro"),
        ("gpqa", "gpqa-main"),
        ("gpqa-main", "gpqa-main"),
        ("arc", "arc"),
    ],
)
def test_requested_datasets_keep_mmlu_and_mmlu_pro_apart(
    requested: str, expected: str
) -> None:
    assert native_dataset(requested) == expected


@pytest.mark.parametrize(
    "params",
    [
        {"reasoning": True},
        {"chat_template_kwargs": []},
        {"chat_template_kwargs": {"enable_thinking": "false"}},
        {"chat_template_kwargs": {"thinking": 0}},
        {"chat_template_kwargs": {"reasoning_effort": True}},
        {"chat_template_kwargs": {"reasoning_effort": "unlimited"}},
        {
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": True,
            }
        },
        {
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ],
)
def test_invalid_or_conflicting_controls_fail(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        reasoning_controls(params)


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, {}),
        ({"reasoning_effort": "high"}, {"reasoning_effort": "high"}),
        (
            {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}},
            {"chat_template_kwargs": {"enable_thinking": False}},
        ),
        (
            {"chat_template_kwargs": {"thinking": True, "date_string": "fixture"}},
            {"chat_template_kwargs": {"thinking": True}},
        ),
        (
            {"chat_template_kwargs": {"reasoning_effort": "low"}},
            {"chat_template_kwargs": {"reasoning_effort": "low"}},
        ),
    ],
)
def test_controls_preserve_false_and_effort_levels(
    params: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert reasoning_controls(params) == expected


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"profile": "standard"}, "holdout"),
        ({"mode": "preview"}, "live"),
        ({"cases": []}, "template"),
        ({"execution_cells": []}, "template"),
        ({"sampling": {"reasoning_effort": "low"}}, "target"),
        (
            {
                FIELD: {
                    "version": 1,
                    "conditions": [{"target_id": "off", "mode": "cot"}],
                }
            },
            "reasoning mode",
        ),
        (
            {
                FIELD: {
                    "version": 1,
                    "conditions": [
                        {"target_id": "off", "mode": "NR"},
                        {"target_id": "off", "mode": "standard"},
                    ],
                }
            },
            "duplicate",
        ),
        (condition_pair(session_mode="session_aware"), "must share session_mode"),
        (condition_pair("NR", kind="mom", config_hash="a" * 64), "duplicate"),
        (
            {"targets": [{**template()["targets"][0], "base_url": None}]},
            "base_url",
        ),
    ],
)
def test_invalid_compiler_controls_fail_before_source_or_runtime(
    updates: dict[str, Any], message: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=message):
        export_manifest(
            manifest={**template(), **updates},
            dataset="gsm8k",
            source_bundle=tmp_path / "missing.json",
        )


@pytest.mark.parametrize(
    ("setting", "first", "second"),
    [
        ("session_mode", None, "session_aware"),
        ("max_inference_calls", 1, 3),
        ("max_inference_calls", None, 1),
        ("expected_response_model", None, "Qwen3-served"),
        (
            "native_limits",
            None,
            {"Qwen3-fixture": {"context_window": 4096, "max_output_tokens": 1024}},
        ),
    ],
)
def test_conditions_on_one_endpoint_must_share_execution_settings(
    setting: str, first: Any, second: Any
) -> None:
    source = condition_pair(**{setting: second})
    if first is not None:
        source["targets"][0][setting] = first
    with pytest.raises(ValueError, match=f"must share {setting}"):
        _template(source)


def test_a_default_session_mode_matches_an_omitted_one() -> None:
    stateless, omitted = _template(condition_pair(session_mode="stateless"))
    assert stateless["group"] == omitted["group"]


def test_conditions_on_other_endpoints_may_use_other_execution_settings() -> None:
    stateless, aware = _template(
        condition_pair(session_mode="session_aware", base_url="http://127.0.0.1:2/v1")
    )
    assert stateless["group"] != aware["group"]


@pytest.mark.parametrize(
    "peer",
    [
        {"kind": "mom", "config_hash": "a" * 64},
        {"config_hash": "a" * 64},
        {"kind": "mom"},
    ],
)
def test_a_mode_cannot_repeat_on_one_endpoint_and_model_whatever_the_target_kind(
    peer: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _template(condition_pair("NR", **peer))


@pytest.mark.parametrize("mode", ["NR_REASONING", "Router_NR"])
def test_target_kind_and_config_hash_do_not_split_an_endpoint_and_model(
    mode: str,
) -> None:
    first, second = _template(condition_pair(mode, kind="mom", config_hash="a" * 64))
    assert first["group"] == second["group"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:1/v1/", "http://127.0.0.1:1/v1//"])
def test_a_trailing_slash_does_not_make_another_endpoint(url: str) -> None:
    first, second = _template(condition_pair("NR_REASONING", base_url=url))
    assert first["group"] == second["group"]
    with pytest.raises(ValueError, match="duplicate"):
        _template(condition_pair("NR", base_url=url))


def endpoint_pair(mode: str, first: str, second: str) -> dict[str, Any]:
    source = condition_pair(mode, base_url=second)
    source["targets"][0]["base_url"] = first
    return source


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("http://host/v1", "http://host:80/v1"),
        ("https://host/v1", "https://host:443/v1/"),
        ("http://host/v1", "HTTP://HOST/v1"),
        ("http://[::1]/v1", "http://[::1]:80/v1"),
    ],
)
def test_spellings_of_one_endpoint_share_a_group(first: str, second: str) -> None:
    one, other = _template(endpoint_pair("NR_REASONING", first, second))
    assert one["group"] == other["group"]
    with pytest.raises(ValueError, match="duplicate"):
        _template(endpoint_pair("NR", first, second))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("http://host/v1", "http://host:8080/v1"),
        ("http://host/v1", "https://host/v1"),
        ("https://host/v1", "https://host:80/v1"),
        ("http://host/v1", "http://other/v1"),
        ("http://host/v1", "http://host/v2"),
        ("http://host/V1", "http://host/v1"),
    ],
)
def test_different_endpoints_do_not_share_a_group(first: str, second: str) -> None:
    one, other = _template(endpoint_pair("NR", first, second))
    assert one["group"] != other["group"]


@pytest.mark.parametrize("seed", [True, -1, 2**32])
def test_mode_export_retains_native_seed_bounds(seed: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        export_manifest(
            manifest=template(),
            dataset="gsm8k",
            source_bundle=tmp_path / "missing.json",
            seed=seed,
        )


def test_saved_run_summary_preserves_condition_identity(tmp_path: Path) -> None:
    run = record(Store(tmp_path))
    contract = {"version": 1, "conditions": [], "selection_sha256": "fixture"}
    run["manifest"][FIELD] = contract
    assert run_summary(run)["manifest"][FIELD] == contract


def test_saved_run_summary_counts_condition_members_without_listing_them(
    tmp_path: Path,
) -> None:
    run = record(Store(tmp_path))
    contract = {
        "version": 1,
        "protocol": PROTOCOL,
        "selection_sha256": "fixture",
        "conditions": [{"mode": "NR", "target": {"id": "off"}}],
    }
    member = {"native_id": "7", "plain_id": "plain", "xc_id": "xc", "stratum": "art"}
    run["manifest"][FIELD] = {**contract, "members": [member] * 10_000}
    summary = run_summary(run)["manifest"][FIELD]
    assert summary == {**contract, "member_count": 10_000}
    assert len(run["manifest"][FIELD]["members"]) == 10_000


def test_condition_report_reads_usage_in_one_query_without_call_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    members = []
    for index in range(4):
        case = f"case-{index}"
        members.append({"plain_id": case, "xc_id": "xc-" + case, "stratum": "art"})
        call = store.start_call(
            "run", case, "off", "subject", {"request": {"messages": ["private prompt"]}}
        )
        store.finish_call(
            call,
            "completed",
            {
                "final": "private answer",
                "reasoning": "private reasoning",
                "raw_usage": usage,
                "latency_s": 2.0,
                "output_complete": True,
            },
        )
        store.result("run", case, "off", "completed", {"correct": True})
    section = {
        "selection_sha256": "fixture",
        "members": members,
        "conditions": [
            {
                "requested_mode": "NR",
                "mode": "NR",
                "target": {"id": "off", "model": "Qwen3-fixture"},
                "group": "fixture",
                "status": "planned",
                "reason": None,
                "controls": {},
            }
        ],
    }
    calls, results = store.calls("run", summary=True), store.results("run")
    assert all("raw_usage" not in call for call in calls)
    monkeypatch.setattr(
        Store, "call", lambda *_: pytest.fail("a subject call was read in full")
    )
    statements: list[str] = []
    store.db.set_trace_callback(statements.append)
    report = make_condition_report(store, "run", {FIELD: section}, results, calls)
    store.db.set_trace_callback(None)
    summary = report["conditions"][0]["summary"]
    assert summary["measured_calls"] == summary["reasoning_usage_reported_calls"] == 4
    assert summary["avg_completion_tokens"] == 5
    assert summary["reported_reasoning_tokens"] == 12
    assert sum("FROM calls" in statement for statement in statements) <= 1


def test_candidate_and_comparison_reject_condition_matrices(tmp_path: Path) -> None:
    store = Store(tmp_path)
    run = record(store)
    run["manifest"][FIELD] = {"version": 1}
    with pytest.raises(ValueError, match="reasoning condition"):
        candidate_manifest(run, [])
    with pytest.raises(ValueError, match="reasoning condition"):
        ComparisonValidator(store, run)
    candidate = copy.deepcopy(run["manifest"])
    candidate.pop(FIELD)
    with pytest.raises(ValueError, match="reasoning condition"):
        validate_candidate_protocol(run, candidate)


def test_recovery_rejects_conditions_without_changing_saved_evidence(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path)
    baseline = record(store)
    manifest = {**baseline["manifest"], FIELD: {"version": 1}}
    run, _ = store.create(manifest, "local")
    store.status(run["id"], "failed")
    before = json.dumps(store.get(run["id"]), sort_keys=True)
    with pytest.raises(ValueError, match="reasoning condition"):
        recovery_plan(store, run["id"])
    assert json.dumps(store.get(run["id"]), sort_keys=True) == before
