"""Exposure counts replayable edit classes over recorded signal evidence."""

import io
import json
from contextlib import redirect_stdout

import pytest
import yaml
from recipe_lab import loop
from recipe_lab.planning.planning_space import build_space
from recipe_lab.search import exposure
from recipe_lab.search.exposure import annotate, changed_requests
from test_planning_space import balance_like

ARGS = {"public_model": "public", "strong": "a", "fast": "b"}
SHA = "a" * 64


def test_delivery_separates_model_policy_and_decision_changes():
    recipe = {
        "decisions": [
            {"name": "base", "priority": 1, "modelRefs": [{"model": "a"}]},
            {"name": "alias", "priority": 2, "modelRefs": [{"model": "a"}]},
            {"name": "reason", "modelRefs": [{"model": "a", "use_reasoning": True}]},
            {"name": "fast", "modelRefs": [{"model": "b"}]},
        ]
    }
    changes = [
        ({"duration_ms": ms}, ("base", "a"), after)
        for ms, after in [
            (8000, ("alias", "a")),
            (500, ("reason", "a")),
            (1000, ("fast", "b")),
        ]
    ]
    assert exposure._delivery(recipe, recipe, changes, {}, SHA, None) == {
        "model_changes": 1,
        "same_model_policy_changes": 1,
        "decision_only": 1,
        "exposure_seconds": 1.5,
        "prefix_prior": {
            "changed_deliveries": 2,
            "target_budget": {"exceeds": 0, "within_checked_limits": 0, "unknown": 2},
            "paired_deliveries": 0,
            "paired_delta_seconds": None,
            "net_prefix_seconds": None,
        },
    }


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


def test_generation_uses_recorded_caps_even_when_the_selected_model_is_unchanged(
    tmp_path,
):
    from recipe_lab.actions import generation

    doc = fixture()
    lane = next(d for d in doc["recipes"][0]["decisions"] if d["name"] == "recovery")
    lane["plugins"] = [
        {"type": "request_params", "configuration": {"max_tokens_limit": 512}}
    ]
    path = packet(tmp_path)
    current = json.loads(path.read_text(encoding="utf-8"))
    current["requests"][0]["generation"] = {
        "output_limit": 512,
        "completion_tokens": 300,
        "truncated": False,
    }
    path.write_text(json.dumps(current), encoding="utf-8")
    args = {"public": "public", "strong": "a", "fast": "b", "base_sha": SHA}
    result = annotate(doc, build_space(doc, **ARGS), path, **args)
    changes = {x["class"]: x for x in by_family(result, generation.ACTION)}
    assert changes[256]["changed_requests"] == 1
    assert changes[256]["delivery"]["same_model_policy_changes"] == 1
    assert changes[1024]["changed_requests"] == 0
    space = next(
        p["space"]
        for p in generation.proposals(doc, "public", SHA)
        if p["space"]["decision"] == "recovery"
    )
    observed = changed_requests(
        doc,
        generation.ACTION,
        json.dumps(space).encode(),
        256,
        path,
        scope={"r1": "case"},
        **args,
    )
    assert observed["changed_requests"] == 1
    assert observed["by_task"]["case"]["added"] == 0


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
    assert entry["partial"] is True
    assert entry["signature"] is None
    assert entry["delivery"] is None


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


def test_exposure_scope_binds_changed_requests_to_tasks(tmp_path):
    doc = fixture()
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
        scope={"r1": "task-a", "r2": "task-b"},
    )
    assert result["rows"] == 2
    assert result["evaluated_requests"] == 2
    assert result["parent_mismatches"] == 0
    assert result["scope"] == {"requests": 2, "tasks": ["task-a", "task-b"]}
    choice = {
        (item["decision"], item["class"]): item
        for item in by_family(result, "choice_label")
    }
    other = choice[("agentic", "other")]
    assert other["changed_requests"] == 1
    assert other["signature"] == ["r2"]
    assert other["by_task"] == {
        "task-b": {"changed_requests": 1, "exposure_seconds": 0.02}
    }


def test_exposure_scope_can_match_router_replay_ids(tmp_path):
    doc = fixture()
    observed = rows()
    for row in observed:
        row["replay_id"] = "rp-" + row["request_id"]
    path = tmp_path / "packet.json"
    path.write_text(
        json.dumps({"schema": "recipe-lab-signal-evidence-v1", "requests": observed}),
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
        scope={"rp-r1": "task-a", "rp-r2": "task-b"},
        parent_scope={"rp-r1": "task-a"},
    )
    assert result["parent_rows"] == 1
    assert result["parent_diagnostics"]["requests"] == 1
    assert set(result["parent_diagnostics"]["signals"]["by_task"]) == {"task-a"}
    assert result["parent_choice_profile"] == exposure.signal_evidence.choice_profile(
        doc["recipes"][0], observed[:1]
    )
    assert result["rows"] == 2
    assert result["evaluated_requests"] == 2
    choice = {
        (item["decision"], item["class"]): item
        for item in by_family(result, "choice_label")
    }
    assert choice[("agentic", "other")]["signature"] == ["r2"]
    assert choice[("agentic", "other")]["by_task"] == {
        "task-b": {"changed_requests": 1, "exposure_seconds": 0.02}
    }


def test_repeated_replay_identity_cannot_inflate_coverage(tmp_path):
    path = packet(tmp_path)
    data = json.loads(path.read_bytes())
    for row in data["requests"]:
        row["replay_id"] = "same"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate signal-evidence request identity"):
        exposure.load(path)


def test_request_scope_reads_per_task_harness_logs_from_evidence(tmp_path):
    root = tmp_path / "records" / "pair"
    evidence = {}
    for task, replay in (("task-a", "rp-a"), ("task-b", "rp-b")):
        receipt = root / "dsh" / "runs" / task / "fixed" / "main" / "requests.jsonl"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps({"event": "dispatch"}) + "\n", encoding="utf-8")
        harness = root / task / "requests.jsonl"
        harness.parent.mkdir(parents=True)
        harness.write_text(
            json.dumps(
                {
                    "request_id": f"req-{task}",
                    "response_headers": {"x-vsr-replay-id": replay},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        evidence[str(receipt)] = "sha"
        evidence[str(harness)] = "sha"
    measurement = {"cases": {"task-a": {}, "task-b": {}}, "evidence": evidence}
    assert exposure.request_scope(measurement) == {
        "rp-a": "task-a",
        "rp-b": "task-b",
    }


def test_request_scope_reads_a_single_task_root_log(tmp_path):
    run = tmp_path / "run"
    receipt = run / "dsh" / "runs" / "task" / "fixed" / "main" / "requests.jsonl"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"event": "dispatch"}) + "\n", encoding="utf-8")
    harness = run / "requests.jsonl"
    harness.write_text(
        json.dumps(
            {"request_id": "req-1", "response_headers": {"x-vsr-replay-id": "rp-1"}}
        )
        + "\n",
        encoding="utf-8",
    )
    measurement = {
        "cases": {"task": {}},
        "evidence": {str(receipt): "sha", str(harness): "sha"},
    }
    assert exposure.request_scope(measurement) == {"rp-1": "task"}


def test_scope_evidence_requires_coverage_and_parent_agreement():
    scope = {f"rp-{index}": "task" for index in range(30)}
    with pytest.raises(ValueError, match="covers 6 of 30"):
        exposure.require_scope_evidence(scope, dispatches=6, mismatches=0, observed=6)
    with pytest.raises(ValueError, match="disagrees with the parent"):
        exposure.require_scope_evidence(scope, dispatches=30, mismatches=1, observed=29)
    with pytest.raises(ValueError, match="evaluated only 3"):
        exposure.require_scope_evidence(scope, dispatches=30, mismatches=0, observed=3)
    exposure.require_scope_evidence(scope, dispatches=30, mismatches=0, observed=30)


def test_changed_requests_scoped_to_one_priority_class(tmp_path):
    doc = fixture()
    recipe = build_space(doc, **ARGS)["inventory"]["recipe"]
    space = json.dumps(
        {
            "schema": "recipe-lab-priority-space-v1",
            "action": "decision_priority",
            "base_config_sha256": SHA,
            "public_model": "public",
            "recipe": recipe,
            "decision": "agentic",
            "allowed_priorities": [801],
        }
    ).encode()
    result = changed_requests(
        doc,
        "decision_priority",
        space,
        801,
        packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
        scope={"r1": "task-a", "r2": "task-b"},
    )
    assert result["changed_requests"] == 1
    assert result["signature"] == ["r1"]
    assert result["by_task"]["task-a"]["changed"] == 1
    assert result["by_task"]["task-a"]["exposure_seconds"] == 0.01
    assert result["by_task"]["task-b"]["changed"] == 0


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


def test_structural_projection_counts_only_replayed_routes(tmp_path):
    doc = projection_fixture()
    inventory = build_space(doc, **ARGS)["inventory"]
    _, action, raw, value = next(
        entry
        for entry in exposure._entries(inventory, inventory["recipe"], SHA, "public")
        if entry[1] == "projection_boundary"
        and entry[0]["lower_band"] == "effort_high"
        and entry[3] == 0.5375
    )
    result = changed_requests(
        doc,
        action,
        yaml.safe_dump(json.loads(raw)).encode(),
        value,
        projection_packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
        scope={"p1": "task-a", "p2": "task-b"},
    )
    assert result["signature"] == ["p1"]
    assert result["observed"] == result["unknown"] == 1
    assert result["by_task"]["task-b"]["observed"] == 0
    assert result["by_task"]["task-b"]["unknown"] == 1
    assert result["by_task"]["task-b"]["changed"] is None


def window_fixture():
    """A recipe whose fast lane is limited to a tool-result count window."""
    doc = balance_like()
    recipe = doc["recipes"][0]
    feature = {"type": "count", "source": {"type": "assistant_tool_cycle"}}
    recipe["signals"]["conversation"] = [
        {"name": "started", "feature": feature, "predicate": {"gte": 1}},
        {"name": "late", "feature": feature, "predicate": {"gte": 4}},
    ]
    recipe["decisions"] = [
        {
            "name": "fast",
            "priority": 950,
            "algorithm": {"type": "static", "minimum_candidates": 1},
            "modelRefs": [{"model": "b"}],
            "rules": {
                "operator": "AND",
                "conditions": [
                    {"type": "conversation", "name": "started"},
                    {
                        "operator": "NOT",
                        "conditions": [{"type": "conversation", "name": "late"}],
                    },
                ],
            },
        },
        {
            "name": "slow",
            "priority": 100,
            "algorithm": {"type": "static", "minimum_candidates": 1},
            "modelRefs": [{"model": "a"}],
        },
    ]
    return doc


def window_packet(tmp_path):
    path = tmp_path / "window-packet.json"
    path.write_text(
        json.dumps(
            {
                "schema": "recipe-lab-signal-evidence-v1",
                "requests": [
                    {
                        "request_id": "w1",
                        "decision": "fast",
                        "duration_ms": 100,
                        "signals": {"conversation": ["started"]},
                        "signal_values": {
                            "conversation:started": 2,
                            "conversation:late": 2,
                        },
                    },
                    {
                        "request_id": "w2",
                        "decision": "slow",
                        "duration_ms": 300,
                        "signals": {"conversation": ["started", "late"]},
                        "signal_values": {
                            "conversation:started": 4,
                            "conversation:late": 4,
                        },
                    },
                    {
                        "request_id": "w3",
                        "decision": "slow",
                        "duration_ms": 500,
                        "signals": {"conversation": ["started", "late"]},
                        "signal_values": {
                            "conversation:started": 6,
                            "conversation:late": 6,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_window_edit_with_only_match_bits_is_unknown(tmp_path):
    doc = window_fixture()
    space = {
        "schema": "recipe-lab-window-space-v1",
        "action": "tool_result_window_upper",
        "base_config_sha256": SHA,
        "public_model": "public",
        "recipe": "balance",
        "decision": "fast",
        "lower_signal": "started",
        "upper_signal": "late",
        "allowed_upper": [8],
    }
    path = tmp_path / "match-bits.json"
    path.write_text(
        json.dumps(
            {
                "schema": "recipe-lab-signal-evidence-v1",
                "requests": [
                    {
                        "request_id": "m1",
                        "decision": "slow",
                        "duration_ms": 100,
                        "signals": {"conversation": ["started", "late"]},
                        "signal_values": {},
                    }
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
        edit_spaces=[json.dumps(space).encode()],
    )
    entry = next(
        item
        for item in result["entries"]
        if item["family"] == "tool_result_window_upper" and item["class"] == 8
    )
    assert entry["changed_requests"] == 0
    assert entry["unknown_routes"] == 1
    assert entry["unknown_conditions"] == {"conversation:late": 1}


def test_packet_bound_to_another_parent_is_rejected(tmp_path):
    doc = fixture()
    bound = json.loads(packet(tmp_path).read_text(encoding="utf-8"))
    bound["router_config_sha256"] = "b" * 64
    path = tmp_path / "other-parent.json"
    path.write_text(json.dumps(bound), encoding="utf-8")
    with pytest.raises(ValueError):
        annotate(
            doc,
            build_space(doc, **ARGS),
            path,
            public="public",
            strong="a",
            fast="b",
            base_sha=SHA,
        )


def test_window_upper_replays_the_declared_edit_space(tmp_path):
    doc = window_fixture()
    space = {
        "schema": "recipe-lab-window-space-v1",
        "action": "tool_result_window_upper",
        "base_config_sha256": SHA,
        "public_model": "public",
        "recipe": "balance",
        "decision": "fast",
        "lower_signal": "started",
        "upper_signal": "late",
        "allowed_upper": [5, 8],
    }
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        window_packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
        edit_spaces=[json.dumps(space).encode()],
    )
    windows = {
        item["class"]: item for item in by_family(result, "tool_result_window_upper")
    }
    assert set(windows) == {2, 4, 5, 8}
    assert windows[5]["changed_requests"] == 1
    assert windows[5]["signature"] == ["w2"]
    assert windows[5]["exposure_seconds"] == 0.3
    assert windows[5]["directions"] == {
        "toward_fast": 1,
        "toward_strong": 0,
        "other": 0,
    }
    assert windows[8]["changed_requests"] == 2
    assert windows[8]["signature"] == ["w2", "w3"]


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


def test_window_audit_is_scoped_and_cannot_certify_an_edit(tmp_path):
    doc = fixture()
    doc["recipes"][0]["decisions"][0]["tool_turn_hold"] = {"steps": 1}
    observed = rows()
    observed[0].update(
        selected_model="a",
        tool_window={
            "version": 1,
            "session": "0" * 64,
            "sequence": 1,
            "committed": True,
            "active": False,
            "turn": 1,
            "step": 0,
            "limit": 0,
            "action": "evaluate",
        },
    )
    path = packet(tmp_path)
    path.write_text(
        json.dumps({"schema": "recipe-lab-signal-evidence-v1", "requests": observed})
    )
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        path,
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
        parent_scope={"r1": "one"},
    )
    audit = result["parent_diagnostics"]["window_audit"]
    assert audit["coverage"]["included"] == audit["coverage"]["decidable"] == 1
    assert result["stateful_unknown_requests"] == 3
    assert result["evaluated_requests"] == 0


def test_hold_window_cannot_be_pruned_as_zero_exposure(tmp_path):
    doc = fixture()
    doc["recipes"][0]["decisions"][0]["tool_turn_hold"] = {"steps": 1}
    result = annotate(
        doc,
        build_space(doc, **ARGS),
        packet(tmp_path),
        public="public",
        strong="a",
        fast="b",
        base_sha=SHA,
    )
    assert result["stateful_unknown_requests"] == result["rows"] == 3
    assert result["parent_mismatches"] == result["evaluated_requests"] == 0
    entries = by_family(result, "decision_priority")
    assert entries
    for entry in entries:
        assert entry["partial"] and entry["unreplayable"]
        assert entry["changed_requests"] is None
        assert entry["signature"] is None
        assert entry["reason"] == "stateful_tool_turn_hold"
