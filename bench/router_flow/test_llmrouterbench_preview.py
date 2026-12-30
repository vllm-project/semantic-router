"""Offline contracts for the binary and coverage-aware Preview policies."""

from __future__ import annotations

import csv
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest
import yaml

from bench.router_flow import llmrouterbench as lrb
from bench.router_flow import llmrouterbench_preview as runner

HASH = "a" * 64
QWEN = "qwen3-235b-a22b-2507"
GPT = "gpt-5"
CLAUDE = "claude-sonnet-4"
PROMPT = "Résumé 你好"


def question(index=0, models=(GPT, QWEN)):
    return lrb.Query(lrb.Key(42, "fixture", "train", index), PROMPT, models)


def response(**overrides):
    return {
        "config_hash": HASH,
        "requested_model": "vllm-sr/auto",
        "recipe": "default",
        "selected_model": QWEN,
        "selection_status": "selected",
        "routing_decision": "local_standard",
        "selection_method": "single",
        "signal_values": {"systemone:depth": 0},
        "original_text": PROMPT,
        "recommended_models": [GPT],
        **overrides,
    }


@pytest.fixture
def endpoint():
    """A real loopback transport with scripted HTTP responses, no inference."""
    calls, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((self.path, self.headers, json.loads(body)))
            code, payload, headers = replies.pop(0)
            self.send_response(code)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield SimpleNamespace(port=server.server_port, calls=calls, replies=replies)
        finally:
            server.shutdown()
            thread.join()


def test_recipe_uses_frozen_d3_lite_and_exact_candidate_ids():
    path = Path(__file__).parent / "configs" / "llmrouterbench_d3_lite.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    catalog = config["global"]["model_catalog"]
    deployment = catalog["system"]["decision_model"]["deployment"]
    assert catalog["deployments"][deployment] == {
        "provider": "model_runtime",
        "artifact": "vllm-sr/d3-lite",
        "revision": "a8d25a91ef75552803f7009d25b7bd435991abd9",
        "device": "cpu",
    }
    providers = config["providers"]
    assert providers["defaults"]["model"] == QWEN
    assert {m["name"]: m["provider_model_id"] for m in providers["models"]} == {
        GPT: GPT,
        QWEN: QWEN,
    }
    [recipe] = config["recipes"]
    assert recipe["name"] == "default"
    assert config["entrypoints"] == [
        {"model_names": [runner.ENTRYPOINT], "recipe": recipe["name"]}
    ]
    [signal] = recipe["signals"]["systemone"]
    assert signal["name"] == "depth"
    assert signal["question"]["type"] == "noul"
    assert signal["predicate"] == {"gte": 0.6}
    deep, standard = recipe["decisions"]
    assert deep["rules"]["on_unknown"] == "fail_request"
    assert deep["rules"]["conditions"] == [{"type": "systemone", "name": "depth"}]
    assert "rules" not in standard
    assert deep["modelRefs"] == [{"model": GPT}]
    assert standard["modelRefs"] == [{"model": QWEN}]
    assert {deep["name"]: GPT, standard["name"]: QWEN} == runner.ROUTES


def test_coverage_recipe_gates_both_binary_decisions_and_isolates_singletons():
    configs = Path(__file__).parent / "configs"
    base = yaml.safe_load(
        (configs / "llmrouterbench_d3_lite.yaml").read_text(encoding="utf-8")
    )
    path = configs / "llmrouterbench_d3_lite_coverage.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["global"] == base["global"]
    assert config["providers"]["defaults"] == base["providers"]["defaults"]
    assert {
        m["name"]: m["provider_model_id"] for m in config["providers"]["models"]
    } == {
        GPT: GPT,
        QWEN: QWEN,
        CLAUDE: CLAUDE,
    }
    [binary], [recipe] = base["recipes"], config["recipes"]
    assert recipe["name"] == "d3-lite-coverage"
    assert config["entrypoints"] == [
        {"model_names": ["vllm-sr/auto"], "recipe": recipe["name"]}
    ]
    assert recipe["signals"]["systemone"] == binary["signals"]["systemone"]
    assert {
        m["name"]: (m["key"], m["predicate"]) for m in recipe["signals"]["metadata"]
    } == {
        tag: ("lrb_candidates", {"equals": tag})
        for tag in ("pair", "gpt_only", "qwen_only", "claude_only")
    }
    decisions = {d["name"]: d for d in recipe["decisions"]}
    # Removing the pair guard on either branch can steal a singleton even
    # when its depth alone would select a different model.
    for original in binary["decisions"]:
        decision = decisions.pop(original["name"])
        assert decision["modelRefs"] == original["modelRefs"]
        assert decision["tier"] == original["tier"]
        rules = original.get("rules", {})
        assert decision["rules"]["operator"] == "AND"
        assert decision["rules"].get("on_unknown") == rules.get("on_unknown")
        assert decision["rules"]["conditions"] == [
            {"type": "metadata", "name": "pair"},
            *rules.get("conditions", []),
        ]
    for name, model in (
        ("gpt_only", GPT),
        ("qwen_only", QWEN),
        ("claude_only", CLAUDE),
    ):
        decision = decisions.pop(name)
        assert decision["modelRefs"] == [{"model": model}]
        assert decision["rules"] == {
            "operator": "AND",
            "conditions": [{"type": "metadata", "name": name}],
        }
    assert not decisions


def test_preview_http_to_export_keeps_native_choices_and_only_sends_prompt(
    endpoint, tmp_path, monkeypatch, capsys
):
    plan, results = tmp_path / "requests.jsonl", tmp_path / "results.jsonl"
    questions = [question(i) for i in range(3)]
    lrb.prepare(questions, plan)
    # Even if the source has extra fields they must never be sent or exported.
    rows = [json.loads(line) for line in plan.read_text(encoding="utf-8").splitlines()]
    rows[0]["request"].update(model=GPT, score=0.75, answer="private")
    rows[0]["request_sha256"] = "stale-plan-value"
    plan.write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "not read past the limit",
        encoding="utf-8",
    )
    deep = response(
        selected_model=GPT,
        routing_decision="cloud_frontier_reasoning",
        signal_values={"systemone:depth": 0.6},
    )
    default = response(selection_status="fallback", selection_method="default")
    del default["routing_decision"]
    endpoint.replies.extend(
        [
            (200, response(), {"X-VSR-Config-Hash": HASH}),
            (200, deep, {}),
            (200, default, {}),
        ]
    )
    monkeypatch.setenv("PREVIEW_TEST_TOKEN", "private-token")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preview",
            "--queries",
            str(plan),
            "--output",
            str(results),
            "--port",
            str(endpoint.port),
            "--limit",
            "3",
            "--config-hash",
            HASH,
            "--token-env",
            "PREVIEW_TEST_TOKEN",
        ],
    )
    runner.main()
    assert len(endpoint.calls) == len(questions)
    for path, headers, payload in endpoint.calls:
        assert path == "/api/v1/routing/preview"
        assert headers["Authorization"] == "Bearer private-token"
        assert headers["X-VSR-Bench-Expected-Config-Hash"] == HASH
        assert headers["Content-Type"] == "application/json"
        assert payload == {
            "model": "vllm-sr/auto",
            "messages": [{"role": "user", "content": PROMPT}],
        }
    receipts = [json.loads(line) for line in results.read_text().splitlines()]
    assert [r["depth"] for r in receipts] == [0, 0.6, 0]
    assert all(
        set(r)
        == {
            *lrb.Key._fields,
            "policy",
            "request_sha256",
            "selection_method",
            "selected_model",
            "selection_status",
            "config_hash",
            "depth",
            "routing_decision",
        }
        for r in receipts
    )
    assert all(r["policy"] == "default" for r in receipts)
    assert [r["selection_method"] for r in receipts] == ["single", "single", "default"]
    assert [r["request_sha256"] for r in receipts] == [
        q.request_sha256() for q in questions
    ]
    counts = lrb.export(questions, results, HASH, tmp_path / "decisions.csv")
    assert counts[42, "fixture"] == {
        (QWEN, "selected"): 1,
        (GPT, "selected"): 1,
        (QWEN, "fallback"): 1,
    }
    summary = capsys.readouterr().out
    assert f"{QWEN} fallback 1" in summary
    assert "private" not in summary and PROMPT not in summary


def test_local_variant_join_never_reaches_preview(endpoint, tmp_path):
    key = lrb.Key(42, "hle", "test", 1494)
    queries = [lrb.Query(key, "a b", (GPT,)), lrb.Query(key, "a  b", (QWEN,))]
    plan, results = tmp_path / "plan", tmp_path / "results"
    lrb.prepare(queries, plan)
    deep = response(
        selected_model=GPT,
        routing_decision="cloud_frontier_reasoning",
        signal_values={"systemone:depth": 0.9},
    )
    endpoint.replies.extend([(200, deep, {}), (200, response(), {})])
    runner.preview(plan, results, config_hash=HASH, port=endpoint.port)
    assert [body for _, _, body in endpoint.calls] == [
        {"model": "vllm-sr/auto", "messages": [{"role": "user", "content": q.prompt}]}
        for q in queries
    ]
    counts = lrb.export(queries, results, HASH, tmp_path / "decisions.csv")
    assert counts[42, "hle"] == {(GPT, "selected"): 1, (QWEN, "selected"): 1}


def coverage_response(tag, model, depth, decision=None, **overrides):
    return response(
        recipe="d3-lite-coverage",
        selected_model=model,
        routing_decision=decision if decision is not None else tag,
        signal_values={"systemone:depth": depth},
        decision_result={"matched_signals": {"metadata": [tag]}},
        **overrides,
    )


def test_coverage_preview_preserves_four_exceptions_and_their_native_choices(
    endpoint, tmp_path, monkeypatch, capsys
):
    plan, results, output = (tmp_path / name for name in ("plan", "results", "csv"))
    questions = [
        lrb.Query(lrb.Key(42, "hle", "test", 1494), "a b", (GPT,)),
        lrb.Query(lrb.Key(999, "arenahard", "test", 103), "arena!", (CLAUDE,)),
        lrb.Query(lrb.Key(999, "arenahard", "test", 103), "arena?", (GPT, QWEN)),
        lrb.Query(lrb.Key(2025, "arenahard", "test", 103), "arena!", (CLAUDE,)),
        lrb.Query(lrb.Key(2025, "hle", "test", 1494), "a b", (GPT,)),
        question(1, (CLAUDE, QWEN, GPT)),
        question(2, (CLAUDE, QWEN)),
    ]
    lrb.prepare(questions, plan, coverage_aware=True)
    # Opposing depth values ensure a singleton never takes a normal pair route.
    responses = [
        coverage_response("gpt_only", GPT, 0),
        coverage_response("claude_only", CLAUDE, 1),
        coverage_response("pair", QWEN, 0.59, "local_standard"),
        coverage_response("claude_only", CLAUDE, 0),
        coverage_response("gpt_only", GPT, 1),
        coverage_response("pair", GPT, 0.60, "cloud_frontier_reasoning"),
        coverage_response("qwen_only", QWEN, 1),
    ]
    endpoint.replies.extend((200, reply, {}) for reply in responses)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preview",
            "--coverage-aware",
            "--queries",
            str(plan),
            "--output",
            str(results),
            "--port",
            str(endpoint.port),
            "--limit",
            str(len(questions)),
            "--config-hash",
            HASH,
        ],
    )
    runner.main()
    tags = [
        "gpt_only",
        "claude_only",
        "pair",
        "claude_only",
        "gpt_only",
        "pair",
        "qwen_only",
    ]
    assert [body for _, _, body in endpoint.calls] == [
        {
            "model": "vllm-sr/auto",
            "messages": [{"role": "user", "content": q.prompt}],
            "metadata": {"lrb_candidates": tag},
        }
        for q, tag in zip(questions, tags, strict=True)
    ]
    summary = capsys.readouterr().out
    assert "gpt-5 selected gpt_only 2" in summary
    assert "gpt-5 selected pair 1" in summary
    assert "claude-sonnet-4 selected claude_only 2" in summary
    lines = results.read_text().splitlines()
    assert [json.loads(line)["eligibility"] for line in lines] == tags
    results.write_text("\n".join(reversed(lines)), encoding="utf-8")
    counts = lrb.export(questions, results, HASH, output, coverage_aware=True)
    assert counts[999, "arenahard"] == {
        (CLAUDE, "selected", "claude_only"): 1,
        (QWEN, "selected", "pair"): 1,
    }
    with output.open(newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["seed", "dataset", "index", "model", "split"],
            ["42", "hle", "1494", GPT, "test"],
            ["999", "arenahard", "103", CLAUDE, "test"],
            ["999", "arenahard", "103", QWEN, "test"],
            ["2025", "arenahard", "103", CLAUDE, "test"],
            ["2025", "hle", "1494", GPT, "test"],
            ["42", "fixture", "1", GPT, "train"],
            ["42", "fixture", "2", QWEN, "train"],
        ]


@pytest.mark.parametrize(
    ("models", "reply"),
    [
        (
            (GPT,),
            response(selected_model=GPT, routing_decision="cloud_frontier_reasoning"),
        ),
        ((GPT,), coverage_response("gpt_only", GPT, 1, "cloud_frontier_reasoning")),
        ((CLAUDE,), coverage_response("claude_only", GPT, 1)),
        (
            (CLAUDE,),
            coverage_response(
                "claude_only", CLAUDE, 1, signal_errors={"systemone:depth": "timeout"}
            ),
        ),
        (
            (CLAUDE,),
            coverage_response(
                "claude_only", CLAUDE, 1, applied_unknown_policies={"depth": "no_match"}
            ),
        ),
        (
            (QWEN,),
            coverage_response(
                "qwen_only",
                QWEN,
                0,
                "",
                selection_status="fallback",
                selection_method="default",
            ),
        ),
        ((GPT, QWEN), coverage_response("pair", GPT, 1, "gpt_only")),
        ((GPT, QWEN), coverage_response("pair", CLAUDE, 1, "claude_only")),
        ((GPT, QWEN), coverage_response("qwen_only", QWEN, 0, "local_standard")),
        (
            (GPT, QWEN),
            {
                **coverage_response("pair", QWEN, 0, "local_standard"),
                "decision_result": {},
            },
        ),
    ],
)
def test_coverage_rejects_unproved_or_ineligible_native_routes(
    endpoint, tmp_path, models, reply
):
    plan, results = tmp_path / "plan", tmp_path / "results"
    lrb.prepare([question(models=models)], plan, coverage_aware=True)
    endpoint.replies.append((200, reply, {}))
    with pytest.raises(ValueError, match="index=0"):
        runner.preview(
            plan, results, config_hash=HASH, port=endpoint.port, coverage_aware=True
        )
    assert len(endpoint.calls) == 1
    assert not results.exists()


@pytest.mark.parametrize("coverage", [True, False])
def test_preview_never_mixes_plans_even_on_paired_rows(tmp_path, monkeypatch, coverage):
    plan = tmp_path / "plan"
    lrb.prepare([question()], plan, coverage_aware=coverage)
    monkeypatch.setattr(runner, "_post", lambda *_: pytest.fail("unexpected Preview"))
    with pytest.raises(ValueError, match="policy"):
        runner.preview(
            plan, tmp_path / "result", config_hash=HASH, coverage_aware=not coverage
        )


@pytest.mark.parametrize("coverage", [False, True])
def test_only_counts_a_proven_native_pair_fallback(endpoint, tmp_path, coverage):
    plan, results = tmp_path / "plan", tmp_path / "results"
    lrb.prepare([question()], plan, coverage_aware=coverage)
    fallback = {"selection_status": "fallback", "selection_method": "default"}
    reply = (
        coverage_response("pair", QWEN, 0, "", **fallback)
        if coverage
        else response(routing_decision="", **fallback)
    )
    endpoint.replies.append((200, reply, {}))
    counts = runner.preview(
        plan, results, config_hash=HASH, port=endpoint.port, coverage_aware=coverage
    )
    expected = (QWEN, "fallback", "pair") if coverage else (QWEN, "fallback")
    assert counts == {expected: 1}
    receipt = json.loads(results.read_text())
    assert receipt["selection_method"] == "default"
    output = tmp_path / "invalid"
    for edit in (
        {"selected_model": GPT},
        {"selection_method": None},
        {"routing_decision": "local_standard"},
    ):
        results.write_text(json.dumps(receipt | edit), encoding="utf-8")
        with pytest.raises(ValueError, match="fallback"):
            lrb.export([question()], results, HASH, output, coverage_aware=coverage)
        assert not output.exists()


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"config_hash": None}, "hash mismatch"),
        ({"config_hash": "b" * 64}, "hash mismatch"),
        ({"requested_model": "other"}, "entrypoint"),
        ({"recipe": "other"}, "recipe"),
        ({"selection_status": "unavailable"}, "no available model"),
        ({"selection_status": "planned_final"}, "final selection"),
        ({"selection_status": "fallback"}, "fallback"),
        ({"selected_model": GPT}, "decision or model"),
        ({"selected_model": None}, "decision or model"),
        ({"signal_errors": {"systemone:depth": "systemone_timeout"}}, "signal"),
        (
            {"applied_unknown_policies": {"cloud_frontier_reasoning": "no_match"}},
            "signal",
        ),
        ({"decision_error": "failed"}, "decision failed"),
        ({"signal_values": {}}, "depth"),
        ({"signal_values": {"systemone:depth": False}}, "depth"),
        ({"signal_values": {"systemone:depth": float("nan")}}, "depth"),
        ({"signal_values": {"systemone:depth": 1.1}}, "depth"),
    ],
)
def test_never_treats_invalid_evidence_as_standard_route(fields, error):
    with pytest.raises(ValueError, match=error):
        runner._selection(question(), response(**fields), HASH)


@pytest.mark.parametrize(
    ("code", "headers", "error"),
    [
        (307, {"Location": "/v1/chat/completions"}, "HTTP 307"),
        (412, {}, "HTTP 412"),
        (503, {}, "HTTP 503"),
        (200, {"X-VSR-Config-Hash": "b" * 64}, "header mismatch"),
    ],
)
def test_http_failure_does_not_retry_or_leave_partial_output(
    endpoint, tmp_path, code, headers, error
):
    plan, results = tmp_path / "requests", tmp_path / "results"
    lrb.prepare([question(), question(1), question(2)], plan)
    endpoint.replies.extend([(200, response(), {}), (code, {"error": PROMPT}, headers)])
    with pytest.raises(ValueError, match=error) as exc:
        runner.preview(plan, results, config_hash=HASH, port=endpoint.port)
    assert PROMPT not in str(exc.value)
    assert "index=1" in str(exc.value)
    assert [path for path, _, _ in endpoint.calls] == [runner.PREVIEW_PATH] * 2
    assert not results.exists()


@pytest.mark.parametrize(
    ("questions", "error"),
    [
        ([], "No routing requests"),
        ([question(), question()], "Duplicate query"),
        (
            [lrb.Query(lrb.Key(42, "hle", "test", 1494), "a b", (GPT, QWEN))],
            "Mixed prompt variants",
        ),
        ([question(models=(GPT,))], "Unavailable model"),
        ([question(models=(GPT, "other"))], "candidate set"),
        ([question(models=(GPT, GPT))], "candidate set"),
        ([question(models=())], "candidate set"),
    ],
)
def test_query_coverage_errors_abort_the_run(tmp_path, monkeypatch, questions, error):
    plan, results = tmp_path / "requests", tmp_path / "results"
    lrb.prepare(questions, plan)
    monkeypatch.setattr(runner, "_post", lambda *_: response())
    with pytest.raises(ValueError, match=error):
        runner.preview(plan, results, config_hash=HASH)
    assert not results.exists()


def test_default_request_budget_and_preserved_outputs(tmp_path, monkeypatch):
    plan, results = tmp_path / "requests", tmp_path / "results"
    lrb.prepare((question(i) for i in range(6)), plan)
    calls = []

    def post(_port, headers, _prompt):
        assert "Authorization" not in headers
        calls.append(1)
        return response()

    monkeypatch.setenv("VSR_MGMT_TOKEN", "unrelated-token")
    monkeypatch.setattr(runner, "_post", post)
    assert runner.preview(plan, results, config_hash=HASH) == {(QWEN, "selected"): 5}
    before = results.read_bytes()
    with pytest.raises(FileExistsError):
        runner.preview(plan, results, config_hash=HASH)
    assert results.read_bytes() == before
    assert len(calls) == runner.DEFAULT_LIMIT


@pytest.mark.parametrize(
    "options",
    [
        {"config_hash": "invalid"},
        {"limit": 0},
        {"port": 65536},
        {"token_env": "MISSING_PREVIEW_TEST_TOKEN"},
    ],
)
def test_invalid_run_never_posts(tmp_path, monkeypatch, options):
    plan = tmp_path / "requests"
    lrb.prepare([question()], plan)
    monkeypatch.delenv("MISSING_PREVIEW_TEST_TOKEN", raising=False)
    monkeypatch.setattr(runner, "_post", lambda *_: pytest.fail("unexpected Preview"))
    with pytest.raises(ValueError):
        runner.preview(plan, tmp_path / "results", **({"config_hash": HASH} | options))


@pytest.mark.parametrize("coverage", [True, False])
def test_receipt_binds_exact_prompt_and_candidate_set(tmp_path, endpoint, coverage):
    original = question()._replace(prompt="Résumé a b\u2028c\r\n")
    plan, results, output = (tmp_path / n for n in ("plan", "receipts", "csv"))
    lrb.prepare([original], plan, coverage_aware=coverage)
    reply = (
        coverage_response("pair", QWEN, 0.1, "local_standard")
        if coverage
        else response()
    )
    endpoint.replies.append((200, reply, {}))
    runner.preview(
        plan, results, config_hash=HASH, port=endpoint.port, coverage_aware=coverage
    )
    assert endpoint.calls[0][2]["messages"][0]["content"] == original.prompt
    for changed in (
        original._replace(prompt=original.prompt.replace("a b", "a  b")),
        original._replace(prompt=original.prompt.replace("\r\n", "\n")),
        original._replace(candidates=(QWEN,)),
    ):
        with pytest.raises(ValueError, match=r"fingerprint|Eligibility mismatch"):
            lrb.export([changed], results, HASH, output, coverage_aware=coverage)
        assert not output.exists()

    # Candidate order changes neither the availability tag nor the payload.
    lrb.export(
        [original._replace(candidates=(QWEN, GPT))],
        results,
        HASH,
        output,
        coverage_aware=coverage,
    )
    receipt = json.loads(results.read_bytes())
    assert "prompt" not in receipt
    assert receipt["request_sha256"] not in output.read_text()
    assert "request_sha256" not in endpoint.calls[0][2]


def test_swapped_arenahard_prompts_cannot_fill_each_others_receipts(tmp_path, endpoint):
    key = lrb.Key(999, "arenahard", "test", 103)
    pair = lrb.Query(key, "arena?", (GPT, QWEN))
    single = lrb.Query(key, "arena!", (CLAUDE,))
    plan, results, output = (tmp_path / n for n in ("plan", "receipts", "csv"))
    lrb.prepare(
        [pair._replace(prompt=single.prompt), single._replace(prompt=pair.prompt)],
        plan,
        coverage_aware=True,
    )
    endpoint.replies.extend(
        [
            (200, coverage_response("pair", GPT, 0.81, "cloud_frontier_reasoning"), {}),
            (200, coverage_response("claude_only", CLAUDE, 0.18), {}),
        ]
    )
    runner.preview(
        plan, results, config_hash=HASH, port=endpoint.port, coverage_aware=True
    )
    with pytest.raises(ValueError, match=r"fingerprint.*arenahard.*103"):
        lrb.export([pair, single], results, HASH, output, coverage_aware=True)
    assert not output.exists()


@pytest.mark.parametrize(
    ("model", "decision", "depth"),
    [
        (QWEN, "local_standard", 0.91),
        (QWEN, "local_standard", 0.6),
        (GPT, "cloud_frontier_reasoning", 0.59999),
    ],
)
def test_frozen_binary_rejects_wrong_side_of_threshold(model, decision, depth):
    reply = response(
        selected_model=model,
        routing_decision=decision,
        signal_values={"systemone:depth": depth},
    )
    with pytest.raises(ValueError, match="decision or model"):
        runner._selection(question(), reply, HASH)


@pytest.mark.parametrize("coverage", [False, True])
@pytest.mark.parametrize(
    "edit",
    [
        {"selection_status": "fallback"},
        {"selection_method": "default"},
        {"depth": 0.59},
        {"routing_decision": "local_standard"},
        {"request_sha256": None},
        {"policy": None},
    ],
)
def test_export_rechecks_native_evidence_and_request(tmp_path, coverage, edit):
    query = question()
    reply = (
        coverage_response("pair", GPT, 0.6, "cloud_frontier_reasoning")
        if coverage
        else response(
            selected_model=GPT,
            routing_decision="cloud_frontier_reasoning",
            signal_values={"systemone:depth": 0.6},
        )
    )
    receipt = runner._selection(query, reply, HASH, coverage_aware=coverage)
    results, output = tmp_path / "results", tmp_path / "decisions.csv"
    results.write_text(json.dumps(receipt | edit), encoding="utf-8")
    with pytest.raises(ValueError, match="fixture"):
        lrb.export([query], results, HASH, output, coverage_aware=coverage)
    assert not output.exists()


def test_relabeling_an_identical_prompt_with_a_different_seed_is_rejected(tmp_path):
    source = question()
    other = source._replace(key=source.key._replace(seed=999))
    receipt = runner._selection(source, response(), HASH)
    results, output = tmp_path / "results", tmp_path / "out"
    results.write_text(json.dumps(receipt | {"seed": 999}), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        lrb.export([other], results, HASH, output)
    assert not output.exists()
