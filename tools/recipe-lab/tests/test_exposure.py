"""Exposure counts replayable edit classes over recorded signal evidence."""

import io
import json
from contextlib import redirect_stdout

import yaml
from recipe_lab import loop
from recipe_lab.planning.planning_space import build_space
from recipe_lab.search.exposure import annotate
from test_planning_space import balance_like

ARGS = {"public_model": "public", "strong": "a", "fast": "b"}
SHA = "a" * 64


def fixture():
    """A Balance shape whose choice question is decidable from recorded values."""
    doc = balance_like()
    task = next(
        signal
        for signal in doc["recipes"][0]["signals"]["systemone"]
        if signal["name"] == "task"
    )
    task["question"] = {
        "type": "choice",
        "choices": [{"key": "agentic"}, {"key": "other"}],
    }
    task["predicate"] = {"gte": 0.5}
    return doc


def rows():
    return [
        {
            "request_id": "r1",
            "decision": "recovery",
            "duration_ms": 10,
            "signals": {"conversation": ["has_prior_answer", "has_tools"]},
            "signal_values": {
                "systemone:task:agentic": 0.9,
                "systemone:task:other": 0.1,
                "systemone:precise_facts": 0.1,
                "systemone:correction": 0.9,
            },
            "projections": [],
            "projection_scores": {},
        },
        {
            "request_id": "r2",
            "decision": "agentic",
            "duration_ms": 20,
            "signals": {"conversation": ["has_tools"]},
            "signal_values": {
                "systemone:task:agentic": 0.9,
                "systemone:task:other": 0.1,
                "systemone:precise_facts": 0.1,
                "systemone:correction": 0.1,
            },
            "projections": [],
            "projection_scores": {},
        },
        {
            "request_id": "r3",
            "decision": "not-a-decision",
            "duration_ms": 30,
            "signals": {},
            "signal_values": {},
            "projections": [],
            "projection_scores": {},
        },
    ]


def packet(tmp_path):
    path = tmp_path / "packet.json"
    path.write_text(
        json.dumps({"schema": "recipe-lab-signal-evidence-v1", "requests": rows()}),
        encoding="utf-8",
    )
    return path


def by_family(result, family):
    return [entry for entry in result["entries"] if entry["family"] == family]


def test_exposure_counts_only_replayable_classes(tmp_path):
    doc = fixture()
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    assert result["rows"] == 3
    assert result["evaluated_requests"] == 2
    assert result["parent_mismatches"] == 1
    choice = {
        (item["decision"], item["class"]): item
        for item in by_family(result, "choice_label")
    }
    assert choice[("agentic", "other")]["changed_requests"] == 1
    assert choice[("agentic", "other")]["signature"] == ["r2"]
    assert choice[("agentic", "other")]["exposure_seconds"] == 0.02
    priority = {
        (item["decision"], item["class"]): item
        for item in by_family(result, "decision_priority")
    }
    assert priority[("agentic", 801)]["changed_requests"] == 1
    assert priority[("agentic", 801)]["signature"] == ["r1"]
    assert priority[("agentic", 599)]["changed_requests"] == 0
    assert priority[("agentic", 599)]["signature"] == []
    assert priority[("agentic", 599)]["exposure_seconds"] == 0.0
    assert priority[("recovery", 699)]["changed_requests"] == 1
    binding = {
        (item["decision"], item["class"]): item
        for item in by_family(result, "first_tool_model")
    }
    assert binding[("agentic", "b")]["changed_requests"] == 1
    assert len(binding[("agentic", "b")]["signature"]) == 1
    projection = by_family(result, "projection_boundary")
    assert projection and all(item["changed_requests"] is None for item in projection)
    assert "score" in projection[0]["reason"]


def test_missing_higher_priority_score_is_unknown_not_changed(tmp_path):
    doc = fixture()
    doc["recipes"][0]["decisions"].insert(
        0,
        {
            "name": "task_router",
            "priority": 900,
            "algorithm": {"type": "static"},
            "modelRefs": [{"model": "a"}],
            "rules": {
                "operator": "AND",
                "conditions": [
                    {"type": "systemone", "name": "task", "label": "agentic"}
                ],
            },
        },
    )
    row = {
        "request_id": "r4",
        "decision": "task_router",
        "duration_ms": 15,
        "signals": {"conversation": ["has_prior_answer"]},
        "signal_values": {
            "systemone:task:agentic": 0.9,
            "systemone:correction": 0.9,
        },
        "projections": [],
        "projection_scores": {},
    }
    path = tmp_path / "one.json"
    path.write_text(
        json.dumps({"schema": "recipe-lab-signal-evidence-v1", "requests": [row]}),
        encoding="utf-8",
    )
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        path,
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    entry = next(
        item
        for item in by_family(result, "choice_label")
        if item["decision"] == "task_router" and item["class"] == "other"
    )
    assert entry["changed_requests"] == 0
    assert entry["unknown_routes"] == 1


def test_recorded_selection_must_match_the_replayed_lane(tmp_path):
    doc = fixture()
    base = {
        "decision": "agentic",
        "duration_ms": 20,
        "signals": {"conversation": ["has_tools"]},
        "signal_values": {
            "systemone:task:agentic": 0.9,
            "systemone:task:other": 0.1,
            "systemone:precise_facts": 0.1,
            "systemone:correction": 0.1,
        },
        "projections": [],
        "projection_scores": {},
    }
    path = tmp_path / "selected-models.json"
    path.write_text(
        json.dumps(
            {
                "schema": "recipe-lab-signal-evidence-v1",
                "requests": [
                    {**base, "request_id": "m1", "selected_model": "a"},
                    {**base, "request_id": "m2", "selected_model": "b"},
                ],
            }
        ),
        encoding="utf-8",
    )
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        path,
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    assert result["rows"] == 2
    assert result["evaluated_requests"] == 1
    assert result["parent_mismatches"] == 1
    choice = {
        (item["decision"], item["class"]): item
        for item in by_family(result, "choice_label")
    }
    assert choice[("agentic", "other")]["signature"] == ["m1"]
    assert choice[("agentic", "other")]["changed_requests"] == 1


def test_exposure_is_deterministic(tmp_path):
    doc = fixture()
    space = build_space(doc, **ARGS)
    first = annotate(
        doc,
        space,
        packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    second = annotate(
        doc,
        space,
        packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    assert first == second


def projection_fixture():
    """A recipe whose high-effort lane reads one projection band."""
    doc = balance_like()
    recipe = doc["recipes"][0]
    recipe["decisions"] = [
        {
            "name": "effort_high_lane",
            "priority": 900,
            "algorithm": {"type": "static", "minimum_candidates": 1},
            "modelRefs": [{"model": "a"}],
            "rules": {
                "operator": "AND",
                "conditions": [{"type": "projection", "name": "effort_high"}],
            },
        },
        {
            "name": "fast",
            "priority": 100,
            "algorithm": {"type": "static", "minimum_candidates": 1},
            "modelRefs": [{"model": "b"}],
        },
    ]
    return doc


def projection_packet(tmp_path):
    path = tmp_path / "projection-packet.json"
    path.write_text(
        json.dumps(
            {
                "schema": "recipe-lab-signal-evidence-v1",
                "requests": [
                    {
                        "request_id": "p1",
                        "decision": "fast",
                        "duration_ms": 500,
                        "signals": {},
                        "signal_values": {},
                        "projections": ["effort_medium"],
                        "projection_scores": {"effort_score": 0.6},
                    },
                    {
                        "request_id": "p2",
                        "decision": "fast",
                        "duration_ms": 700,
                        "signals": {},
                        "signal_values": {},
                        "projections": ["effort_medium"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_projection_boundary_replays_recorded_scores(tmp_path):
    doc = projection_fixture()
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        projection_packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    projection = {
        item["class"]: item for item in by_family(result, "projection_boundary")
    }
    changed = projection[0.5375]
    assert changed["changed_requests"] == 1
    assert changed["signature"] == ["p1"]
    assert changed["exposure_seconds"] == 0.5
    assert changed["rows_with_score"] == 1
    assert changed["unscored_requests"] == 1
    assert changed["partial"] is True
    assert changed["directions"] == {
        "toward_fast": 0,
        "toward_strong": 1,
        "other": 0,
    }
    assert projection[0.9125]["changed_requests"] is None
    assert projection[0.9125]["signature"] is None
    assert "missing on some requests" in projection[0.9125]["reason"]


def test_plan_space_attaches_exposure_only_with_the_flag(tmp_path):
    doc = fixture()
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base = [
        "--workspace",
        str(workspace),
        "plan-space",
        "--config",
        str(config),
        "--public-model",
        "public",
        "--strong",
        "a",
        "--fast",
        "b",
    ]
    output = io.StringIO()
    with redirect_stdout(output):
        loop.main(base)
    assert "exposure" not in json.loads(output.getvalue())
    output = io.StringIO()
    with redirect_stdout(output):
        loop.main([*base, "--signal-evidence", str(packet(tmp_path))])
    exposure = json.loads(output.getvalue())["exposure"]
    assert exposure["schema"] == "recipe-lab-exposure-v1"
    assert exposure["evaluated_requests"] == 2
