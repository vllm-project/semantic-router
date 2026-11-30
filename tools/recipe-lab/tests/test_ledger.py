"""Ledger tests: verdict-tier isolation, self-sufficiency of live records."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from recipe_lab.core.contract import ContractError, ExperimentSpec
from recipe_lab.evidence.ledger import Ledger, LedgerRecord
from tests.fixtures import VALID_SPEC


def base_record(**overrides) -> dict:
    record = {
        "round": 3,
        "ts": "2026-10-26T10:00:00Z",
        "candidate": {
            "kind": "config",
            "ref": "config-rev@abc123",
            "change_summary": "domain threshold 0.30 -> 0.28",
            "provenance": {"proposer": "threshold-search", "insight_refs": []},
        },
        "tier": "replay",
        "baseline_ref": "config-revision@main",
        "metrics": {"capability.score": 0.794},
        "verdict": "RANKED",
        "dataset_hash": "sha256:" + "1" * 64,
    }
    record.update(overrides)
    return record


def live_record(**overrides) -> dict:
    record = base_record(
        tier="live",
        verdict="PASS",
        gates={"pii-recall-floor": "pass"},
        bench_refs=["sr-bench-run-1"],
        metrics={"capability.score": 0.831},
    )
    record.update(overrides)
    return record


def test_replay_record_roundtrip(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    stored = ledger.append(base_record())
    assert len(ledger.read()) == 1
    assert ledger.read()[0] == stored
    assert stored["verdict"] == "RANKED"


def test_replay_rejects_three_state_verdict(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="RANKED"):
        ledger.append(base_record(verdict="PASS"))


def test_live_rejects_ranked_verdict(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="RANKED"):
        ledger.append(live_record(verdict="RANKED"))


def test_live_requires_gates_and_bench_refs(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="gates"):
        ledger.append(live_record(gates=None))
    with pytest.raises(ContractError, match="bench_refs"):
        ledger.append(live_record(bench_refs=[]))
    # INCONCLUSIVE means incomplete evidence by definition: empty bench_refs allowed
    stored = ledger.append(live_record(verdict="INCONCLUSIVE", bench_refs=[]))
    assert stored["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "object"])
def test_live_inconclusive_record_roundtrip(tmp_path, as_object):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    raw = live_record(verdict="INCONCLUSIVE", metrics={}, gates={}, bench_refs=[])
    record = LedgerRecord.from_dict(raw) if as_object else raw

    stored = ledger.append(record)

    assert stored["verdict"] == "INCONCLUSIVE"
    assert stored["gates"] == {}
    assert stored["bench_refs"] == []
    assert ledger.read() == [stored]


def test_missing_required_field_rejected(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    record = base_record()
    del record["dataset_hash"]
    with pytest.raises(ContractError, match="dataset_hash"):
        ledger.append(record)


def test_bool_round_rejected(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="round"):
        ledger.append(base_record(round=True))


def test_final_flag_roundtrip_and_live_only(tmp_path):
    # Y4: `final` marks the promotion record the bundle reads - absent by
    # default, bool-validated, and a live-tier-only claim
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    stored = ledger.append(live_record(final=True))
    assert stored["final"] is True
    assert Ledger(path).read()[0]["final"] is True
    # default: no final key on an ordinary record
    assert "final" not in ledger.append(live_record())
    # a replay record can never be the promotion record
    with pytest.raises(ContractError, match="final is a live-tier promotion flag"):
        ledger.append(base_record(final=True))
    with pytest.raises(ContractError, match="final must be a boolean"):
        ledger.append(live_record(final="yes"))


def test_agentic_continuity_roundtrip_and_mapping_validation(tmp_path):
    # AG1: agentic workloads record the candidate arm's continuity sections
    # in the `agentic` field; absent by default, mapping-validated
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    agentic = {
        "workload": "agentic",
        "benchmark": "terminal-bench-2.1",
        "continuity": [
            {
                "repetition": 0,
                "target_id": "mom-router",
                "continuity": {"session_mode": "session_aware", "model_switches": 0},
            }
        ],
    }
    stored = ledger.append(live_record(agentic=agentic))
    assert stored["agentic"] == agentic
    assert Ledger(path).read()[0]["agentic"] == agentic
    assert "agentic" not in ledger.append(live_record())
    with pytest.raises(ContractError, match="agentic must be a mapping"):
        ledger.append(live_record(agentic=[1, 2]))


def test_filter_and_top_replay(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    ledger.append(base_record(metrics={"capability.score": 0.75}, round=1))
    ledger.append(
        base_record(metrics={"capability.score": 0.81}, round=2, coverage_warning=True)
    )
    ledger.append(base_record(metrics={"capability.score": 0.79}, round=3))
    ledger.append(
        base_record(
            metrics={"capability.score": 0.95},
            round=4,
            candidate={
                "kind": "config",
                "ref": "x",
                "provenance": {"proposer": "agent:1", "insight_refs": []},
            },
        )
    )
    assert len(ledger.filter(tier="replay", verdict="RANKED")) == 4
    assert len(ledger.filter(round_no=2)) == 1
    # top_replay skips coverage_warning and picks the highest metric
    best = ledger.top_replay("capability.score")
    assert best is not None and best["metrics"]["capability.score"] == 0.95


def test_dataclass_record_from_dict(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    record = LedgerRecord.from_dict(base_record())
    stored = ledger.append(record)
    assert stored["round"] == 3


def test_corrupt_line_raises(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"round": 1}\nnot-json\n', encoding="utf-8")
    ledger = Ledger(path)
    with pytest.raises(ContractError, match="line 2"):
        ledger.read()


def test_spec_metric_key_roundtrip(tmp_path):
    # the ledger stores metrics keyed by the objective metric_key
    spec = ExperimentSpec.from_dict(VALID_SPEC)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    record = base_record(metrics={spec.objective.metric_key: 0.8})
    ledger.append(record)
    best = ledger.top_replay(spec.objective.metric_key)
    assert best is not None and best["metrics"][spec.objective.metric_key] == 0.8


# ---- A5: timeout status never ranks ----


def test_timeout_record_roundtrip_and_never_ranks(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(
        base_record(
            metrics={},
            reasons=["trial timeout: ..."],
            coverage_warning=True,
            status="timeout",
        )
    )
    assert stored["status"] == "timeout"
    ledger.append(base_record(metrics={"capability.score": 0.77}))
    best = ledger.top_replay("capability.score")
    assert best is not None and best["metrics"]["capability.score"] == 0.77


def test_timeout_status_is_the_only_allowed_one(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="status must be 'timeout' or 'incomplete'"):
        ledger.append(base_record(status="crashed"))


# ---- H: incomplete capture status never ranks ----


def test_incomplete_record_roundtrip_and_never_ranks(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(
        base_record(
            metrics={},
            reasons=["incomplete replay capture: ..."],
            coverage_warning=True,
            status="incomplete",
        )
    )
    assert stored["status"] == "incomplete"
    ledger.append(base_record(metrics={"capability.score": 0.81}))
    best = ledger.top_replay("capability.score")
    assert best is not None and best["metrics"]["capability.score"] == 0.81


def test_append_fails_when_the_writer_lock_cannot_be_taken(tmp_path):
    # review regression: a swallowed lock error let two concurrent appends
    # both report success while only one record landed. An append whose
    # writer lock cannot be acquired must fail loudly, never proceed
    # unlocked - a lost record looks like a measured candidate that
    # never ranked.
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = Ledger(ledger_path)
    ledger.append(base_record(metrics={"capability.score": 0.5}))
    lock_path = tmp_path / "ledger.lock"
    lock_path.unlink()  # the first append created it; make it unusable now
    lock_path.mkdir()
    with pytest.raises(OSError):
        ledger.append(base_record(metrics={"capability.score": 0.9}))
    rows = [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1  # the failed append stored nothing


# ---- route_replay: gate-violated routing evidence never ranks ----


def route_replay_record(**overrides) -> dict:
    record = base_record(
        tier="route_replay",
        metrics={},
        gates={"agentic-tool-loop-coverage": "fail"},
    )
    record.update(overrides)
    return record


def test_gate_violated_route_replay_record_roundtrip_and_never_ranks(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(
        route_replay_record(
            reasons=[
                "agentic stability gate exceeded "
                "(agentic-tool-loop-coverage: 1 > bound 0)"
            ],
            coverage_warning=True,
            status="gate-violated",
        )
    )
    assert stored["status"] == "gate-violated"
    ledger.append(base_record(metrics={"capability.score": 0.9}))
    best = ledger.top_replay("capability.score")
    assert best is not None and best["tier"] == "replay"
    assert best["metrics"]["capability.score"] == 0.9


def test_route_replay_rejects_unknown_status(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="status must be"):
        ledger.append(route_replay_record(status="crashed"))


# ---- B: split field on ledger records ----


def test_record_split_field_roundtrip_and_validation(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(base_record(split="dev"))
    assert stored["split"] == "dev"
    with pytest.raises(ContractError, match="split must be one of"):
        ledger.append(base_record(split="train"))


# ---- G1: stable record_id ----


def test_record_id_is_stable_content_identity(tmp_path):
    from recipe_lab.evidence.ledger import compute_record_id

    first = compute_record_id(base_record())
    assert first.startswith("rec-") and len(first) == len("rec-") + 12
    # same content => same id; any content change => different id
    assert compute_record_id(base_record()) == first
    assert compute_record_id(base_record(metrics={"x": 0.5})) != first
    # an already-present record_id does not influence the computed one
    with_id = base_record()
    with_id["record_id"] = "rec-deadbeefcafe"
    assert compute_record_id(with_id) == first


def test_append_and_read_assign_record_ids(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(base_record())
    assert stored["record_id"].startswith("rec-")
    # a legacy record without an id gets one backfilled on read
    (tmp_path / "legacy.jsonl").write_text(
        json.dumps(base_record()) + "\n", encoding="utf-8"
    )
    legacy = Ledger(tmp_path / "legacy.jsonl").read()
    assert legacy[0]["record_id"] == stored["record_id"]


def test_ledger_show_json_shows_record_ids(tmp_path, capsys):
    from recipe_lab.cli import main

    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(base_record())
    assert main(["ledger", "show", "--file", str(ledger.path), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed[0]["record_id"].startswith("rec-")


# ---- E2: replay cost-proxy constraint_warning ----


def _constraint_evidence(status: str = "violated") -> dict:
    return {
        "cost-not-worse": {
            "name": "cost-not-worse",
            "metric": "total_spend_usd",
            "op": "lte",
            "bound": "baseline",
            "tolerance_pct": 0.0,
            "baseline": 5.0,
            "candidate": 5.5,
            "bound_value": 5.0,
            "status": status,
            "proxy": "routed_cost_index",
        }
    }


def test_constraint_warning_roundtrip_and_excluded_from_top(tmp_path):
    # E2: a constraint-violating replay candidate is recorded with the warning
    # plus its proxy evidence, and never wins the ranking hand-off.
    warned = base_record(
        metrics={"routed_accuracy": 0.99},
        constraint_warning=True,
        constraints=_constraint_evidence(),
        reasons=["constraint cost-not-worse violated (replay cost proxy)"],
    )
    clean = base_record(
        metrics={"routed_accuracy": 0.80},
    )
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(warned)
    assert stored["constraint_warning"] is True
    assert stored["constraints"]["cost-not-worse"]["proxy"] == "routed_cost_index"
    ledger.append(clean)
    top = ledger.top_replay("routed_accuracy")
    assert top["metrics"]["routed_accuracy"] == 0.80  # the warned 0.99 never ranks
    assert not top.get("constraint_warning")


def test_constraint_warning_must_be_bool(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ContractError, match="constraint_warning must be a boolean"):
        ledger.append(base_record(constraint_warning="yes"))


def test_constraint_warning_absent_by_default(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    stored = ledger.append(base_record())
    assert "constraint_warning" not in stored


# ---- idempotent, serialized and atomic publication ----


def test_duplicate_append_stores_once_and_returns_the_stored_row(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    first = ledger.append(base_record())
    again = ledger.append(dict(first))
    assert again == first
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == first
    # a different record is still appended
    ledger.append(base_record(round=4))
    assert [r["round"] for r in ledger.read()] == [3, 4]


def test_record_id_collision_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    monkeypatch.setattr(
        "recipe_lab.evidence.ledger.compute_record_id", lambda raw: "rec-same"
    )
    ledger.append(base_record())
    with pytest.raises(ContractError, match="collision"):
        ledger.append(base_record(round=4))
    assert [r["round"] for r in ledger.read()] == [3]


def test_failed_publication_leaves_the_ledger_intact(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    ledger.append(base_record())
    before = path.read_bytes()

    def refuse(*args):
        raise OSError("disk full")

    monkeypatch.setattr("recipe_lab.evidence.ledger.os.replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        ledger.append(base_record(round=4))
    assert path.read_bytes() == before
    # the staged copy is gone: only the ledger and its lock file remain
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledger.jsonl", "ledger.lock"]


def test_append_after_an_unterminated_line_keeps_the_old_record(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps(base_record()), encoding="utf-8")
    Ledger(path).append(base_record(round=4))
    rows = Ledger(path).read()
    assert [r["round"] for r in rows] == [3, 4]


def test_appends_from_several_writers_all_land(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(ledger.append, (base_record(round=r) for r in range(24))))
    assert sorted(r["round"] for r in ledger.read()) == list(range(24))
    raw = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert len([json.loads(line) for line in raw.splitlines()]) == 24
