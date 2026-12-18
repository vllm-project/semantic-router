"""Exercise the transport boundary with independent, synthetic observations."""

import json

import pytest
from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import execution_usage, schedule
from recipe_lab.evidence.run_receipts import read_bundle
from recipe_lab.search import baselines, objectives, search_protocol


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return digest(data)


def lines(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def bundle(root, *, change=None):
    policy = put(root / "policy.yaml", b"model: large\n")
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
    if change:
        change(native, proof)
    result = put(
        folder / "result.json",
        {
            "binding_sha256": binding,
            "model_requests": 2,
            "agent_seconds": 18,
            "termination": "completed",
            "requests_sha256": put(folder / "requests.jsonl", lines(native)),
            "transport_sha256": put(folder / "provider.jsonl", lines(proof)),
        },
    )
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
