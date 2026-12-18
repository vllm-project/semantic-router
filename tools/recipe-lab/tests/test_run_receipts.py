"""Exercise the transport boundary with independent, synthetic observations."""

import json

import pytest
from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import execution_usage, replay_export, schedule
from recipe_lab.evidence.run_receipts import read_bundle
from recipe_lab.search import baselines, objectives, search_protocol


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return digest(data)


def lines(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def bundle(root, *, change=None, routed=False, counters=False, stopped=False):
    config = {
        "version": "v0.5",
        "providers": {"models": [{"name": "strong", "provider_model_id": "large"}]},
        "entrypoints": [{"model_names": ["public"], "recipe": "test"}],
        "recipes": [{"name": "test"}],
    }
    policy = put(root / "policy.yaml", config if routed else b"model: large\n")
    controls = {"client_window": 4096, "runner_sha256": "1" * 64}
    task = {
        "instruction_sha256": "2" * 64,
        "expected_criteria": ["pass"],
        "judge_sha256": "3" * 64,
    }
    frozen = put(
        root / "frozen.json",
        {
            "schema": "recipe-lab-run-receipts-v1",
            "split": "dev",
            "controls": controls,
            "planned_tasks": ["one"],
            "cases": {"one": task},
        },
    )
    binding = put(
        root / "bindings/one/trial.json",
        {
            "task": "one",
            "arm": "trial",
            "source_sha256": policy,
            "active_runtime_hash": "4" * 64,
            "public_model": "public",
            "frozen_sha256": frozen,
            "controls_sha256": digest(
                schedule.canonical({**controls, "case": task}).encode()
            ),
        },
    )
    folder = root / "runs/one/trial/main"
    settings = {
        "model": "strong",
        "returned_model": "large",
        "endpoint_sha256": digest(b"http://model.invalid"),
        "reasoning_mode": "default",
    }
    native = [
        {
            "request_id": k,
            "upstream": "http://model.invalid/",
            "status": "success",
            "status_code": 200,
            "input_tokens": 4,
            "output_tokens": 3,
        }
        for k in ("r1", "r2")
    ]
    proof = [
        dict(request_id=k, policy_sha256=policy, done=True, **settings)
        for k in ("r2", "r1")
    ]
    if routed:
        native, proof = routed_events()
    if change:
        change(native, proof)
    request_hash = put(folder / "requests.jsonl", lines(native))
    extra = {}
    if counters:
        start = {
            "runtime": "id",
            "pending": 0,
            "input_tokens": 30,
            "output_tokens": 9,
            "completed": 7,
        }
        end = {**start, "completed": 8, "input_tokens": 40, "output_tokens": 15}
        extra["counters_sha256"] = put(
            folder / "counters.json",
            {
                "isolated": True,
                "requests_sha256": request_hash,
                "models": {"strong": {"start": start, "end": end}},
            },
        )
    result = put(
        folder / "result.json",
        {
            "binding_sha256": binding,
            "model_requests": 2,
            "agent_seconds": 18,
            "termination": "timeout" if stopped else "completed",
            "submitted": not stopped,
            "requests_sha256": request_hash,
            "transport_sha256": put(
                folder / ("router-replay.jsonl" if routed else "provider.jsonl"),
                lines(proof),
            ),
            **extra,
        },
    )
    if stopped:
        put(
            folder / "execution-end.json",
            {"submitted": False, "termination": "timeout", "result_sha256": result},
        )
        return settings
    put(
        folder / "grade/score.json",
        {
            "result_sha256": result,
            "judge_sha256": task["judge_sha256"],
            "correct": True,
            "criteria": {"pass": {"passed": True}},
        },
    )
    return settings


def record(root, fmt="endpoint"):
    args = loop.build_parser().parse_args(
        [
            "--workspace",
            str(root),
            "record",
            "--run",
            str(root),
            "--config",
            str(root / "policy.yaml"),
            "--public-model",
            "public",
            "--strong",
            "strong",
            "--arm",
            "trial",
            "--hypothesis",
            "compare",
            "--format",
            fmt,
        ]
    )
    return loop.Ledger(root).append(read_bundle(args))


def test_endpoint_is_a_control_only_and_contributes_to_batch_score(tmp_path):
    settings = bundle(tmp_path)
    row = record(tmp_path)
    ledger = loop.Ledger(tmp_path)
    with pytest.raises(ValueError, match="unknown measurement"):
        ledger.measure(row["record_id"])
    assert not loop.next_context(ledger, [])["measurements"]
    source = {"kind": "provider_endpoint", "measurement": row["record_id"], **settings}
    protocol = {
        "baselines": [{"id": "direct", "source": source, "objective": "speed"}],
        "objectives": {
            "speed": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds"}],
            }
        },
    }
    parent = {**row, "config_sha256": "5" * 64}

    def resolve():
        return baselines.resolve(ledger, protocol, parent, [], set(), set())

    fixed = resolve()
    assert fixed["direct"]["routing_evidence"]["verified_requests"] == 2
    search_protocol.confirm_task_manifest(
        row, search_protocol.instruction_ids(row), {}, {}
    )
    candidate = baselines.measurement_attempts(row)
    candidate[0]["seconds"] = 12
    assert (
        objectives.acceptance(
            baselines.development_feedback(
                ledger, fixed, parent, candidate, [], "6" * 64
            )
        )
        == "met"
    )
    assert row["execution_usage"]["by_model"]["strong"]["input_tokens"]["total"] == 8
    assert schedule.episode_ids(row) <= set(schedule.historical_episodes(ledger))
    source["reasoning_mode"] = "enabled"
    with pytest.raises(ValueError, match="endpoint evidence"):
        resolve()
    source["reasoning_mode"] = "default"
    (tmp_path / "policy.yaml").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence changed"):
        resolve()


@pytest.mark.parametrize(
    "change",
    [
        lambda a, b: b.pop(),
        lambda a, b: b[1].update(request_id="r2"),
        lambda a, b: a[0].update(upstream="http://elsewhere.invalid"),
        lambda a, b: a[1].update(response_headers={"x-vsr-replay-id": "gateway"}),
        lambda a, b: b[1].update(done=False),
        lambda a, b: b[0].update(policy_sha256="0" * 64),
    ],
)
def test_endpoint_requires_exact_bijection(tmp_path, change):
    bundle(tmp_path, change=change)
    with pytest.raises(ValueError, match="transport evidence"):
        record(tmp_path)


def test_wrong_judge_and_holdout_do_not_enter_dev(tmp_path):
    bundle(tmp_path)
    score = tmp_path / "runs/one/trial/main/grade/score.json"
    put(score, {**json.loads(score.read_bytes()), "judge_sha256": "a" * 64})
    with pytest.raises(ValueError, match="independent grade"):
        record(tmp_path)
    frozen = tmp_path / "frozen.json"
    put(frozen, {**json.loads(frozen.read_bytes()), "split": "holdout"})
    with pytest.raises(ValueError, match="development allocation"):
        record(tmp_path)


def test_holdout_endpoint_requires_matching_proof(tmp_path):
    settings = bundle(tmp_path)
    root = tmp_path / "runs/one/trial/main"
    receipt = execution_usage.receipt(
        native=(root / "requests.jsonl").read_bytes(),
        provider=(root / "provider.jsonl").read_bytes(),
        config=digest((tmp_path / "policy.yaml").read_bytes()),
    )
    policy = baselines.endpoint_settings(settings)
    assert baselines.direct_receipt(receipt, None, policy) is None
    assert baselines.direct_receipt(receipt, b"gateway", policy)
    assert baselines.direct_receipt(
        receipt, None, {**policy, "returned_model": "other"}
    )


def routed_events():
    events, rows = [], []
    for i in (1, 2):
        events.extend(
            [
                {
                    "event": "dispatch",
                    "call": i,
                    "request_id": f"r{i}",
                    "model": "public",
                    "last_role": "user",
                },
                {
                    "event": "response",
                    "call": i,
                    "replay_id": f"s{i}",
                    "http": 200,
                    "done": i == 2,
                    "client_canceled": i == 1,
                    "elapsed_s": 2,
                    "selected_model": "strong",
                    "returned_model": "large",
                    "usage": (
                        {"prompt_tokens": 7, "completion_tokens": 4} if i == 2 else None
                    ),
                },
            ]
        )
        rows.append(
            {
                "id": f"s{i}",
                "request_id": f"req{i}",
                "selected_model": "strong",
                "decision": "answer",
                "duration_ms": 2000,
                "response_status": 200,
                "lifecycle_state": "aborted" if i == 1 else "completed",
                "terminal_reason": "client_canceled" if i == 1 else "stop",
            }
        )
    return events, rows


def test_routed_recovery_keeps_the_grade_and_accounts_for_both_streams(tmp_path):
    bundle(tmp_path, routed=True, counters=True)
    row = record(tmp_path, "routed")
    assert row["cases"]["one"]["correct"] is True
    call = row["cases"]["one"]["usage"]["calls"][0]
    assert call["client_canceled"] and call["input_tokens"] is None
    assert row["execution_usage"]["requests"] == 2
    model = row["execution_usage"]["by_model"]["strong"]
    assert model["input_tokens"] == {"known": 1, "total": 10, "observed_sum": 7}
    assert model["output_tokens"]["total"] == 6
    assert model["total_source"] == "isolated_provider_counters"
    assert len(loop.next_context(loop.Ledger(tmp_path), [])["measurements"]) == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda events, rows: events[1].update(client_canceled=False),
        lambda events, rows: rows[0].update(terminal_reason="upstream_timeout"),
        lambda events, rows: rows[1].update(id="s1"),
        lambda events, rows: rows[1].update(selected_model="other"),
        lambda events, rows: rows[1].update(response_status=500),
    ],
)
def test_errors_are_not_recoveries(tmp_path, change):
    bundle(tmp_path, routed=True, change=change)
    with pytest.raises(ValueError, match="transport evidence"):
        record(tmp_path, "routed")


@pytest.mark.parametrize(
    "change",
    [
        {"runtime": "restart"},
        {"pending": 1},
        {"completed": 14},
        {"input_tokens": 31},
        {"output_tokens": 8},
    ],
)
def test_counter_boundary_must_be_isolated_and_consistent(tmp_path, change):
    bundle(tmp_path, routed=True, counters=True)
    folder = tmp_path / "runs/one/trial/main"
    counters = json.loads((folder / "counters.json").read_bytes())
    counters["models"]["strong"]["end"].update(change)
    with pytest.raises(ValueError, match="provider"):
        execution_usage.receipt(
            events=(folder / "requests.jsonl").read_bytes(),
            replay=(folder / "router-replay.jsonl").read_bytes(),
            counters=json.dumps(counters).encode(),
        )


def test_budget_stop_and_unknown_usage_are_not_an_invented_grade_or_zero(tmp_path):
    bundle(tmp_path, routed=True, stopped=True)
    row = record(tmp_path, "routed")
    assert row["execution_usage"]["resolved"] == 0
    assert row["cases"]["one"]["grade_status"] == "not_run_no_submission"
    assert (
        row["execution_usage"]["by_model"]["strong"]["output_tokens"]["total"] is None
    )


def test_provider_cancel_needs_matching_client_and_server(tmp_path):
    def stop(native, proof):
        native[0].update(status="client_canceled", output_tokens=None)
        proof[1].update(done=False, terminal_reason="client_canceled")

    bundle(tmp_path, change=stop)
    row = record(tmp_path)
    assert row["cases"]["one"]["usage"]["calls"][0]["client_canceled"]
    assert row["execution_usage"]["requests"] == 2
    assert row["execution_usage"]["by_model"]["strong"]["input_tokens"]["total"] is None
    bundle(
        tmp_path,
        change=lambda native, proof: native[0].update(status="client_canceled"),
    )
    with pytest.raises(ValueError, match="transport evidence"):
        record(tmp_path)


def with_bodies(events, rows):
    for n, row in enumerate(rows):
        body = json.dumps(
            {
                "model": "public",
                "messages": [{"role": "user", "content": "private payload"}],
            }
        )
        window = {
            "version": 1,
            "committed": True,
            "session": "a" * 64,
            "turn": 1,
            "active": False,
            "sequence": n + 1,
            "action": "evaluate",
            "step": 0,
            "limit": 0,
        }
        if n:
            window["request_class_header"] = "compaction"
        row["route_diagnostics"] = {"tool_window": window}
        events[2 * n]["body_sha256_sent"] = digest(body.encode())
        if n:
            events[2 * n]["request_body"] = body
        else:
            row["request_body"] = body
    rows.reverse()


def test_replay_export_binds_bodies_without_disclosing_them_in_the_ledger(tmp_path):
    bundle(tmp_path, routed=True, change=with_bodies)
    row = record(tmp_path, "routed")
    out = tmp_path / "private"
    loop.main(
        [
            "--workspace",
            str(tmp_path),
            "export-replay",
            "--measurement",
            row["record_id"],
            "--output-dir",
            str(out),
        ]
    )
    packet = json.loads((out / "signals.json").read_bytes())
    assert packet["coverage"] == {"included": 2, "excluded": {}, "records": 2}
    assert sum(bool(r.get("client_canceled")) for r in packet["requests"]) == 1
    assert "private payload" not in json.dumps([packet, row])
    prefixes = list(map(json.loads, (out / "prefixes.jsonl").read_bytes().splitlines()))
    assert [p["request_id"] for p in prefixes] == ["s1", "s2"]
    assert prefixes[1]["request_class_header"] == "compaction"
    assert "private payload" in json.dumps(prefixes)
    assert "request_class_header" not in prefixes[0]
    with pytest.raises(ValueError, match="fresh"):
        replay_export.export(row, out)
    with pytest.raises(ValueError, match="development"):
        replay_export.export({**row, "split": "holdout"}, tmp_path / "holdout")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e, r: e[2].pop("request_body"),
        lambda e, r: e[2].update(body_sha256_sent="e" * 64),
        lambda e, r: r[0].update(request_body_truncated=True),
        lambda e, r: r[0]["route_diagnostics"]["tool_window"].update(sequence=10),
        lambda e, r: r[0]["route_diagnostics"]["tool_window"].update(committed=False),
    ],
)
def test_no_partial_export_for_irrecoverable_history(tmp_path, mutate):
    def change(events, rows):
        with_bodies(events, rows)
        mutate(events, rows)

    bundle(tmp_path, routed=True, change=change)
    out = tmp_path / "private"
    with pytest.raises(ValueError):
        replay_export.export(record(tmp_path, "routed"), out)
    assert not out.exists()
