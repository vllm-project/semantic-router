"""Exercise evidence-driven projection edits through planning and search."""

import json
from types import SimpleNamespace

import pytest
import yaml
from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.planning.planner import inventory_for
from recipe_lab.planning.planning_space import native_edits
from recipe_lab.search import search_tree
from test_exposure import ARGS, SHA, projection_fixture


def request(name, score):
    high = score >= 0.675
    return {
        "request_id": name,
        "decision": "effort_high_lane" if high else "fast",
        "projections": ["effort_high" if high else "effort_medium"],
        "projection_scores": {"effort_score": score},
        "signals": {},
        "signal_values": {},
    }


def packet(tmp_path, rows):
    path = tmp_path / "signals.json"
    data = {"schema": "recipe-lab-signal-evidence-v1", "requests": rows}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def plan(doc, path):
    args = SimpleNamespace(
        fast="b",
        signal_evidence=path,
        edit_space=[],
        reference=[],
        reference_entry=[],
        reference_library=None,
        anchor=None,
        anchor_entry=None,
    )
    space, _ = inventory_for(doc, SHA, "public", "a", args)
    target = next(
        item
        for item in space["inventory"]["projection_boundaries"]
        if item["current"] == 0.675
    )
    return target, [
        entry
        for entry in space.get("exposure", {}).get("entries", [])
        if entry.get("lower_band") == "effort_high"
    ]


def test_plan_materializes_distinct_route_changes_despite_ties_and_masks(tmp_path):
    doc = projection_fixture()
    high = doc["recipes"][0]["decisions"][0]
    high["rules"]["operator"] = "OR"
    high["rules"]["conditions"].append({"type": "conversation", "name": "has_tools"})
    masked = request("masked", 0.55)
    masked.update(decision="effort_high_lane", signals={"conversation": ["has_tools"]})
    rows = [
        request("low", 0.5),
        masked,
        request("tie-a", 0.6),
        request("tie-b", 0.6),
        request("high", 0.75),
        request("higher", 0.85),
    ]
    target, entries = plan(doc, packet(tmp_path, rows))
    assert sorted(entry["signature"] for entry in entries) == [
        ["high"],
        ["tie-a", "tie-b"],
    ]
    edits = native_edits(
        doc, json.dumps(target["edit_space"]).encode(), base_sha=SHA, **ARGS
    )
    boundaries = []
    for _, child in edits:
        bands = child["recipes"][0]["projections"]["mappings"][0]["outputs"]
        assert bands[1]["lt"] == bands[2]["gte"]
        boundaries.append(bands[1]["lt"])
    assert sorted(boundaries) == target["classes"]
    assert 0.8 in boundaries


def test_sampling_is_bounded_order_independent_and_preserves_partial_evidence(tmp_path):
    doc = projection_fixture()
    rows = [request(str(i), i / 100) for i in range(45, 90)]
    target, entries = plan(doc, packet(tmp_path, rows))
    reverse, _ = plan(doc, packet(tmp_path, rows[::-1]))
    assert target == reverse
    assert len(entries) == 5
    assert min(target["classes"]) < 0.675 < max(target["classes"])
    static, _ = plan(doc, None)
    rows[0].pop("projection_scores")
    partial, entries = plan(doc, packet(tmp_path, rows))
    assert set(static["classes"]) < set(partial["classes"])
    assert all(entry["partial"] for entry in entries)
    missing, _ = plan(doc, packet(tmp_path, rows[:1]))
    assert missing["classes"] == static["classes"]


def test_tree_uses_only_scoped_projection_scores(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(projection_fixture()), encoding="utf-8")
    rows = [request("low", 0.5), request("medium", 0.6)]
    log = tmp_path / "requests.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    ledger = loop.Ledger(tmp_path / "workspace")
    parent = ledger.append(
        {
            "kind": "measurement",
            "split": "dev",
            "public_model": "public",
            "strong_model": "a",
            "recipe": "balance",
            "config": str(config),
            "config_sha256": digest(config.read_bytes()),
            "cases": {"task": {"termination": "natural_completion"}},
            "evidence": {str(log): digest(log.read_bytes())},
        }
    )
    path = packet(tmp_path, [*rows, request("unrelated", 0.59)])
    tree = search_tree.build(
        ledger, parent["record_id"], fast="b", signal_evidence=path
    )
    node = next(
        item
        for family in tree["root"]["families"]
        for item in family["classes"]
        if item["class_id"] == "projection:effort:effort_medium:effort_high:0.55"
    )
    assert node["signature"] == ["medium"]
    (space,) = tree["evidence"]["exposure"]["projection_edit_spaces"]
    assert space["allowed_values"] == [0.55]
    manual = json.dumps({**space, "allowed_values": [0.45]}).encode()
    expanded = search_tree.build(
        ledger,
        parent["record_id"],
        fast="b",
        signal_evidence=path,
        edit_spaces=[manual],
    )
    assert any(
        item["class_id"] == "projection:effort:effort_medium:effort_high:0.45"
        and item["signature"] == ["low", "medium"]
        for family in expanded["root"]["families"]
        for item in family["classes"]
    )


def test_close_scores_survive_rounding_and_packets_must_match_parent(tmp_path):
    doc = projection_fixture()
    rows = [request("a", 0.50000001), request("b", 0.50000002)]
    path = packet(tmp_path, rows)
    target, entries = plan(doc, path)
    (cut,) = target["classes"]
    assert 0.50000001 < cut <= 0.50000002
    assert entries[0]["signature"] == ["b"]
    data = json.loads(path.read_text(encoding="utf-8"))
    data["router_config_sha256"] = digest(b"another config")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="another parent config"):
        plan(doc, path)


def test_default_projection_without_raw_input_is_replayed_but_not_fitted(tmp_path):
    doc = projection_fixture()
    projections = doc["recipes"][0]["projections"]
    score = next(s for s in projections["scores"] if s["name"] == "effort_score")
    score["inputs"] = [
        {"type": "systemone", "name": "effort", "weight": 1, "value_source": "raw"}
    ]
    bands = projections["mappings"][0]["outputs"]
    bands[0]["lt"] = bands[1]["gte"] = -0.1
    rows = [request("missing", 0), request("observed", 0.6)]
    rows[1]["signal_values"]["systemone:effort"] = 0.6
    target, entries = plan(doc, packet(tmp_path, rows))
    assert target["unconfirmed_zero_scores"] == 1
    assert 0.3 not in target["classes"]
    assert all(entry["rows_with_score"] == 2 for entry in entries)
    rows[0]["signal_values"]["systemone:effort"] = 0
    target, _ = plan(doc, packet(tmp_path, rows))
    assert target["unconfirmed_zero_scores"] == 0
    assert 0.3 in target["classes"]
