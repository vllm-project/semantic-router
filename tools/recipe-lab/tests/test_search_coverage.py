"""Delivery coverage joins the verified parent scope without a new rollout."""

import json

import pytest
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence.signal_evidence import SCHEMA
from recipe_lab.search import coverage


def test_delivery_scope_and_unknown_tasks(tmp_path):
    parent = {
        "record_id": "measurement",
        "format": "routed",
        "split": "dev",
        "config_sha256": "a" * 64,
        "cases": {
            task: {
                "correct": task == "fast",
                "seconds": seconds,
                "usage": {"calls": [{"replay_id": task}]},
            }
            for task, seconds in (
                ("fast", 1),
                ("slow", 4),
                ("failed", 3),
                ("missing", 2),
            )
        },
    }
    packet = tmp_path / "packet.json"
    packet.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "requests": [
                    {"request_id": "r-" + t, "replay_id": t, "decision": "lane"}
                    for t in ("fast", "slow", "failed", "unrelated")
                ],
            }
        ),
        encoding="utf-8",
    )
    edit = {
        "class_id": "switch",
        "family": "trigger",
        "coordinates": [{"class_id": "switch"}],
        "delivery": {"model_changes": 1, "same_model_policy_changes": 0},
        "signature": ["r-fast"],
    }
    tree = {
        "parent": parent,
        "evidence": {"signal_evidence_sha256": digest(packet.read_bytes())},
        "root": {"families": [{"classes": [edit]}], "excluded_classes": []},
    }
    report = coverage.summarize(tree, parent, packet, {"switch": "sha"})
    assert report["partial"] and report["observed_requests"] == 3
    assert report["expected_requests"] == 4
    assert (
        report["uncovered_failures"]
        == report["unchanged_by_seconds"]
        == ["slow", "failed"]
    )
    assert report["by_task"]["missing"]["status"] == "unknown"
    assert report["by_task"]["fast"]["status"] == "affected"
    assert report["exposure_seconds"] is None
    assert (
        coverage.summarize(tree, parent, packet, {})["by_task"]["fast"]["status"]
        == "no_eligible_edit"
    )

    edit["signature"].append("r-slow")
    edit["delivery"]["decision_only"] = 1
    mixed = coverage.summarize(tree, parent, packet, {"switch": "sha"})
    assert mixed["partial"] and not mixed["uncovered_failures"]
    edit["delivery"].update(model_changes=0, decision_only=2)
    rename = coverage.summarize(tree, parent, packet, {"switch": "sha"})
    assert rename["changed_requests"] == 0
    assert rename["by_task"]["slow"]["status"] == "unchanged"

    parent["split"] = "holdout"
    with pytest.raises(ValueError, match="development evidence"):
        coverage.summarize(tree, parent, packet, {})
    parent["split"] = "dev"
    packet.write_bytes(packet.read_bytes() + b" ")
    with pytest.raises(ValueError, match="packet or parent changed"):
        coverage.summarize(tree, parent, packet, {})


def test_margins_join_replay_id_and_request_id_and_require_complete_history(tmp_path):
    parent = {
        "split": "dev",
        "config_sha256": "a" * 64,
        "cases": {"one": {"correct": True}, "two": {"correct": False}},
    }
    scope = {"a": "one", "b": "one", "c": "two"}
    packet = tmp_path / "packet.json"
    packet.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "requests": [
                    {"request_id": "r-" + key, "replay_id": key, "decision": "work"}
                    for key in scope
                ],
            }
        ),
        encoding="utf-8",
    )
    pin = digest(packet.read_bytes())

    def edit(family, *ids, n=0):
        return {
            "n": n,
            "family": family,
            "signature": ids,
            "delivery": {"model_changes": len(ids), "same_model_policy_changes": 0},
        }

    tried = edit("trigger", "r-a", n=1)
    overlap = edit("joint", "a", "b", "c")
    fresh = edit("trigger", "r-b")
    renamed = edit("trigger")
    nodes = [tried, overlap, fresh, renamed]
    coverage.annotate_margins(nodes, parent, packet, pin, scope)
    assert overlap["exploration_coverage"] == {
        "affected_tasks": 2,
        "new_tasks": 1,
        "new_failed_tasks": 1,
        "new_requests": 2,
        "overlap_requests": 1,
    }
    assert fresh["exploration_coverage"]["new_tasks"] == 0
    assert fresh["exploration_coverage"]["new_requests"] == 1
    assert "exploration_coverage" not in renamed

    for history, keys in (
        ({**tried, "partial": True}, scope),
        (tried, {**scope, "missing": "two"}),
    ):
        other = edit("joint", "a", "c")
        coverage.annotate_margins([history, other], parent, packet, pin, keys)
        assert "exploration_coverage" not in other
