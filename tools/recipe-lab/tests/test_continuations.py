"""Matched snapshots measure local progress, never a whole-task search verdict."""

import json
from copy import deepcopy

import pytest
from recipe_lab import cli
from recipe_lab.core.loop_evidence import digest
from recipe_lab.eval import continuations

START = {"a": "fail", "b": "pass", "c": "fail"}
GAIN = {**START, "a": "pass"}
FULL = dict.fromkeys(START, "pass")


def step(elapsed, checks, strong=False):
    return {
        "elapsed_us": elapsed,
        "strong": strong,
        "input_tokens": 50,
        "output_tokens": 7,
        "checks": checks.copy(),
    }


def packet():
    run = {
        "protocol_sha256": "f" * 64,
        "config_sha256": "a" * 64,
        "snapshot_sha256": "b" * 64,
        "request_sha256": "c" * 64,
        "checks_sha256": "d" * 64,
        "initial": START.copy(),
        "stop": "call_limit",
        "steps": [step(30, START), step(90, START)],
    }
    other = {**deepcopy(run), "config_sha256": "e" * 64}
    other["steps"] = [step(10, START, True), step(25, START)]
    return {
        "schema": continuations.SCHEMA,
        "split": "dev",
        "protocol_sha256": run["protocol_sha256"],
        "parent_config_sha256": run["config_sha256"],
        "candidate_config_sha256": other["config_sha256"],
        "max_calls": 2,
        "pairs": [{"id": "example", "parent": run, "candidate": other}],
    }


def compare(data):
    return continuations.compare(data)["pairs"][0]


def test_cheaper_budget_cutoff_has_no_reward():
    row = compare(packet())
    assert row["status"] == "INCONCLUSIVE"
    assert row["preferred"] is row["delivery_savings_us"] is None
    assert row["parent"]["observed_us"] == 90
    assert row["candidate"]["observed_us"] == 25
    assert row["candidate"]["strong_calls"] == 1
    assert row["candidate"]["input_tokens"] == 100
    assert row["candidate"]["strong_output_tokens"] == 7
    assert row["candidate"]["delivery_us"] is None


@pytest.mark.parametrize("side", continuations.ARMS)
def test_retained_gain_is_local_even_with_unrelated_stable_unknown(side):
    data = packet()
    for key in continuations.ARMS:
        arm = data["pairs"][0][key]
        arm["initial"]["c"] = "unknown"
        for item in arm["steps"]:
            item["checks"]["c"] = "unknown"
            if key == side:
                item["checks"]["a"] = "pass"
    row = compare(data)
    assert row["status"] == "LOCAL_PROGRESS"
    assert row["preferred"] == side
    assert row[side]["first_improvement"]["call"] == 1
    assert row[side]["final"]["unknown"] == 1
    assert row["delivery_savings_us"] is None


def test_reverted_improvement_and_regression_do_not_win():
    for end in (START, {**FULL, "b": "fail"}, {**GAIN, "b": "unknown"}):
        data = packet()
        data["pairs"][0]["candidate"]["steps"] = [step(1, GAIN), step(3, end)]
        row = compare(data)
        assert row["candidate"]["first_improvement"] == {"call": 1, "elapsed_us": 1}
        assert row["preferred"] is None
        assert row["status"] == "INCONCLUSIVE"


def test_different_successes_or_identical_partial_grades_do_not_rank_time():
    for end in (GAIN, {**START, "c": "pass"}):
        data = packet()
        pair = data["pairs"][0]
        for side, final in (("parent", GAIN), ("candidate", end)):
            pair[side]["stop"] = "natural_stop"
            pair[side]["steps"][-1]["checks"] = final
        row = compare(data)
        assert row["status"] == "INCONCLUSIVE"
        assert row["delivery_savings_us"] is None


@pytest.mark.parametrize(
    ("end", "preferred", "delta"),
    [(45, "candidate", 45), (99, "parent", -9), (90, None, 0)],
)
def test_delivery_comparison_requires_two_verified_stops(end, preferred, delta):
    data = packet()
    pair = data["pairs"][0]
    pair["candidate"]["steps"] = [step(end, FULL)]
    pair["candidate"]["stop"] = "natural_stop"
    pair["parent"]["steps"][-1]["checks"] = FULL
    assert compare(data)["delivery_savings_us"] is None
    pair["parent"]["stop"] = "natural_stop"
    row = compare(data)
    assert row["status"] == ("DELIVERY_TIME" if delta else "TIE")
    assert row["delivery_savings_us"] == delta
    assert row["preferred"] == preferred


@pytest.mark.parametrize("stop", ["time_limit", "interrupted"])
def test_censoring_preserves_costs_and_blocks_preference(stop):
    data = packet()
    data["max_us"] = 100
    arm = data["pairs"][0]["candidate"]
    arm.update(stop=stop, steps=[step(110, FULL)])
    row = compare(data)
    assert row["status"] == "INCONCLUSIVE"
    assert row["candidate"]["observed_us"] == 110
    assert row["candidate"]["first_improvement"] is None
    assert row["preferred"] is None


@pytest.mark.parametrize(
    "field", [*continuations.BINDINGS, "protocol_sha256", "config_sha256"]
)
def test_cross_context_or_wrong_policy_rejected(field):
    data = packet()
    data["pairs"][0]["candidate"][field] = "0" * 64
    with pytest.raises(ValueError):
        compare(data)


def test_contract_rejects_unmatched_or_invalid_receipts():
    for corrupt in (
        lambda d, a: d.update(split="frozen_test"),
        lambda d, a: d["pairs"].append(deepcopy(d["pairs"][0])),
        lambda d, a: a["initial"].update(b="unknown"),
        lambda d, a: a["steps"].pop(),
        lambda d, a: a["steps"][1].update(elapsed_us=10),
        lambda d, a: a["steps"][0].update(input_tokens=-1),
        lambda d, a: a["steps"][0].update(output_tokens=True),
        lambda d, a: a["steps"][0].update(strong=1),
        lambda d, a: a["steps"][0]["checks"].update(a="skip"),
        lambda d, a: a["steps"][1]["checks"].pop("c"),
        lambda d, a: a.update(stop="time_limit"),
        lambda d, a: d.update(max_us=50),
        lambda d, a: d.update(max_calls=True),
    ):
        data = packet()
        corrupt(data, data["pairs"][0]["candidate"])
        with pytest.raises(ValueError):
            compare(data)


def test_cli_reports_pairs_without_creating_ledger(tmp_path):
    source, out = tmp_path / "pairs.json", tmp_path / "report.json"
    data = packet()
    source.write_text(json.dumps(data), encoding="utf-8")
    args = ["compare-continuations", "--evidence", str(source), "--output", str(out)]
    assert cli.main(args) == 0
    report = json.loads(out.read_bytes())
    assert report["statuses"] == {"INCONCLUSIVE": 1}
    assert report["evidence_sha256"] == digest(source.read_bytes())
    assert set(tmp_path.iterdir()) == {source, out}
    with pytest.raises(SystemExit) as err:
        cli.main([*args[:-1], str(source)])
    assert err.value.code == 2
    assert json.loads(source.read_bytes()) == data
