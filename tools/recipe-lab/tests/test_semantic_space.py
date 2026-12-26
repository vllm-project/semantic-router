"""The direct-predicate semantic space enumerates observed cutoff classes."""

import json

import pytest
from recipe_lab.actions import semantic_space
from recipe_lab.planning.planning_space import build_space, native_edits
from recipe_lab.search import exposure
from tests.fixtures import DEPTH_FAST, DEPTH_PUBLIC, DEPTH_STRONG, depth_doc

SHA = "a" * 64
ARGS = {
    "public_model": DEPTH_PUBLIC,
    "strong": DEPTH_STRONG,
    "fast": DEPTH_FAST,
}


def direct_doc():
    """Break the ordered fallback so only the direct predicate remains."""
    doc = depth_doc()
    doc["recipes"][0]["decisions"][1]["algorithm"] = {"type": "loop"}
    return doc


def space(signal="depth", decision="reasoning", before=0.6, allowed=None):
    return json.dumps(
        {
            "schema": semantic_space.SCHEMA,
            "action": semantic_space.ACTION,
            "base_config_sha256": SHA,
            "public_model": DEPTH_PUBLIC,
            "recipe": "speed",
            "signal": signal,
            "decision": decision,
            "before": before,
            "allowed_cutoffs": allowed or [0.525],
        }
    ).encode()


def packet(tmp_path, rows):
    path = tmp_path / "packet.json"
    path.write_text(
        json.dumps(
            {
                "schema": "recipe-lab-signal-evidence-v1",
                "requests": [
                    {
                        "request_id": f"r{index}",
                        "decision": decision,
                        "duration_ms": 10,
                        "signals": [],
                        "signal_values": {
                            "systemone:depth": score,
                            "systemone:tools_intent": 0.0,
                        },
                        "projections": [],
                    }
                    for index, (score, decision) in enumerate(rows, start=1)
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_read_scores_keeps_unique_normalized_systemone_values(tmp_path):
    scores = semantic_space.read_scores(
        packet(tmp_path, [(0.5, "fast"), (0.5, "fast"), (0.8, "fast")])
    )
    assert scores == {"depth": [0.5, 0.8], "tools_intent": [0.0]}


def test_cutoffs_use_only_scoped_replay_ids(tmp_path):
    path = packet(tmp_path, [(0.2, "fast"), (0.8, "fast"), (0.99, "fast")])
    data = json.loads(path.read_bytes())
    data["requests"][0]["replay_id"] = "dev"
    path.write_text(json.dumps(data), encoding="utf-8")
    scores = semantic_space.read_scores(path, scope={"dev": "a", "r2": "b"})
    assert scores["depth"] == [0.2, 0.8]
    assert semantic_space.read_scores(path, scope={}) == {}


def test_classes_are_midpoints_and_skip_the_current_cutoff():
    site = {"before": 0.6}
    assert semantic_space.classes(site, [0.5, 0.55, 0.7, 0.8]) == [
        0.525,
        0.625,
        0.75,
    ]
    assert semantic_space.classes(site, [0.55, 0.65]) == []


def test_build_space_enables_a_direct_site_from_observed_scores():
    inventory = build_space(
        direct_doc(),
        **ARGS,
        semantic_scores={"depth": [0.5, 0.55, 0.7, 0.8]},
    )["inventory"]
    (site,) = inventory["semantic_thresholds"]
    assert site["shape"] == "direct_predicate"
    assert site["editable"] is True
    assert site["classes"] == [0.525, 0.625, 0.75]
    assert site["reason"] is None


def test_build_space_leaves_a_direct_site_report_only_without_scores():
    inventory = build_space(direct_doc(), **ARGS)["inventory"]
    (site,) = inventory["semantic_thresholds"]
    assert site["editable"] is False
    assert "observed confidence scores" in site["reason"]


def test_apply_semantic_moves_only_the_declared_predicate():
    doc = direct_doc()
    changed, edit = semantic_space.apply_semantic(
        doc,
        space(allowed=[0.525]),
        public_model=DEPTH_PUBLIC,
        config_sha256=SHA,
        cutoff=0.525,
    )
    signal = changed["recipes"][0]["signals"]["systemone"][0]
    assert signal["predicate"] == {"gte": 0.525}
    assert doc["recipes"][0]["signals"]["systemone"][0]["predicate"] == {"gte": 0.6}
    assert edit["before_cutoff"] == 0.6
    assert edit["after_cutoff"] == 0.525


def test_apply_semantic_refuses_an_undeclared_cutoff_and_another_decision():
    doc = direct_doc()
    with pytest.raises(ValueError, match="declared cutoff"):
        semantic_space.apply_semantic(
            doc,
            space(),
            public_model=DEPTH_PUBLIC,
            config_sha256=SHA,
            cutoff=0.75,
        )
    with pytest.raises(ValueError, match="does not consume"):
        semantic_space.apply_semantic(
            doc,
            space(decision="fast", allowed=[0.525]),
            public_model=DEPTH_PUBLIC,
            config_sha256=SHA,
            cutoff=0.525,
        )


def test_native_space_emits_one_candidate_per_declared_cutoff():
    doc = direct_doc()
    edits = native_edits(
        doc,
        space(allowed=[0.525, 0.75]),
        base_sha=SHA,
        **ARGS,
    )
    assert [candidate["id"].rsplit("-", 1)[1] for candidate, _ in edits] == [
        "0.525",
        "0.75",
    ]
    assert all(
        candidate["predicate"]["shape"] == "direct_predicate" for candidate, _ in edits
    )


def test_direct_cutoff_exposure_replays_recorded_scores(tmp_path):
    doc = direct_doc()
    result = exposure.annotate(
        doc,
        build_space(doc, **ARGS, semantic_scores={"depth": [0.5, 0.55, 0.65, 0.7]}),
        packet(tmp_path, [(0.55, "fast"), (0.65, "reasoning")]),
        public=DEPTH_PUBLIC,
        strong=DEPTH_STRONG,
        fast=DEPTH_FAST,
        base_sha=SHA,
    )
    entries = {
        item["class"]: item
        for item in result["entries"]
        if item["family"] == "semantic_cutoff"
    }
    assert entries[0.525]["changed_requests"] == 1
    assert entries[0.525]["signature"] == ["r1"]
    assert entries[0.525]["directions"] == {
        "toward_fast": 0,
        "toward_strong": 1,
        "other": 0,
    }
    assert entries[0.675]["changed_requests"] == 1
    assert entries[0.675]["signature"] == ["r2"]
