"""A masked projection threshold and a matching OR branch have one joint effect."""

import json

import pytest
import test_loop
import yaml
from recipe_lab.actions import native_action
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import signal_evidence
from recipe_lab.search import interactions, legacy_comparisons, rule_replay
from test_loop import get, put
from test_rule_branch_action import document


def masked_fixture():
    doc = document()
    recipe = doc["recipes"][0]
    recipe["projections"] = {
        "mappings": [
            {
                "name": "bands",
                "source": "difficulty",
                "method": "threshold_bands",
                "outputs": [{"name": "easy", "lt": 0.5}, {"name": "hard", "gte": 0.5}],
            }
        ]
    }
    recipe["decisions"][0]["rules"]["conditions"] = [
        {"type": "projection", "name": "hard"},
        {"type": "systemone", "name": "turn", "label": "analysis"},
        {"type": "systemone", "name": "failure"},
    ]
    sha = digest(yaml.safe_dump(doc).encode())
    binding = {"base_config_sha256": sha, "public_model": "public", "recipe": "main"}
    a = {
        "space": {
            **binding,
            "schema": "recipe-lab-rule-branch-space-v1",
            "action": "remove_rule_branch",
            "decision": "strong",
            "branch": {"type": "systemone", "name": "turn", "label": "analysis"},
        },
        "value": "systemone:turn:analysis",
    }
    b = {
        "space": {
            **binding,
            "schema": "recipe-lab-projection-space-v1",
            "action": "projection_boundary",
            "mapping": "bands",
            "upper_band": "easy",
            "lower_band": "hard",
            "before": 0.5,
            "allowed_values": [0.7],
        },
        "value": 0.7,
    }
    row = {
        "request_id": "r",
        "duration_ms": 5000,
        "decision": "strong",
        "selected_model": "B",
        "signals": {"decision": ["turn:analysis"]},
        "projections": ["hard"],
        "projection_matches_recorded": True,
        "projection_scores": {"difficulty": 0.6},
    }
    return (
        doc,
        {"A": ("a", a), "B": ("b", b)},
        [row],
        {"r": "task"},
        {"public": "public", "strong": "B", "fast": "A", "base_sha": sha},
    )


def test_unmasking_one_joint_from_two_paths(tmp_path):
    doc, proposals, rows, scope, args = masked_fixture()
    found, report = interactions.discover(doc, proposals, rows, scope, **args)
    assert report["eligible_configs"] == len(found) == 1
    sha, joint = next(iter(found.items()))
    assert joint["paths"] == [["A", "B"], ["B", "A"]]
    assert joint["by_task"]["task"]["changed"] == 1
    assert joint["delivery"] == {
        "model_changes": 1,
        "same_model_policy_changes": 0,
        "decision_only": 0,
        "exposure_seconds": 5,
        "prefix_prior": {
            "changed_deliveries": 1,
            "target_budget": {"exceeds": 0, "within_checked_limits": 0, "unknown": 1},
            "paired_deliveries": 0,
            "paired_delta_seconds": None,
            "net_prefix_seconds": None,
        },
    }
    assert [joint["witnesses"][0][arm]["model"] for arm in ("C", "A", "B", "AB")] == [
        "B",
        "B",
        "B",
        "A",
    ]
    proposal = joint["proposal"]
    child, edit = native_action.apply(
        doc,
        json.dumps(proposal["space"]).encode(),
        "apply",
        public_model="public",
        config_sha256=args["base_sha"],
    )
    assert sha == native_action.config_hash(child) == edit["config_sha256"]
    base = {
        "record_id": "dev",
        "config_sha256": args["base_sha"],
        "split": "dev",
        "public_model": "public",
    }
    candidate = {"config_sha256": sha}
    selected = {
        "family": "joint",
        "class_id": f"joint:{sha}",
        "config_sha256": sha,
        "proposal": proposal,
    }
    receipt = {
        "schema": "recipe-lab-decide-v1",
        "mode": {"mode": "EXPLORE"},
        "receipt": {
            "schema": "recipe-lab-allocator-receipt-v1",
            "mode": "EXPLORE",
            "parent": "dev",
            "selected": selected,
        },
    }
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    event = legacy_comparisons.bind_receipt(path, base, candidate, doc, child)
    assert event["joint_proposal"] == proposal
    with pytest.raises(ValueError, match="differs"):
        legacy_comparisons.bind_receipt(path, base, candidate, doc, doc)


def test_automatic_cut_can_restore_part_of_a_structural_edit():
    doc, proposals, example, _, args = masked_fixture()
    # The parent OR catches every prefix. Only after removing that branch
    # does changing the cutoff distinguish the four low scores.
    scores = (0.1, 0.2, 0.3, 0.4)
    rows = [
        {
            **example[0],
            "request_id": f"r{i}",
            "projections": ["easy"],
            "projection_scores": {"difficulty": score},
        }
        for i, score in enumerate(scores)
    ]
    scope = {
        r["request_id"]: "target" if i % 2 else "guard" for i, r in enumerate(rows)
    }
    structural = {"A": proposals["A"]}
    found, _ = interactions.discover(doc, structural, rows, scope, **args)
    (joint,) = [j for j in found.values() if j["changed_requests"] == 2]
    assert joint["witness_count"] == 2 and joint["exposure_seconds"] == 10
    assert (
        joint["by_task"]["guard"]["changed"]
        == joint["by_task"]["target"]["changed"]
        == 1
    )
    assert set(joint["signature"]) == {"r0", "r1"}
    assert {r["request"] for r in joint["witnesses"]} == {"r2", "r3"}
    assert len(joint["paths"]) == 2
    for witness in joint["witnesses"]:
        assert witness["C"]["model"] == witness["AB"]["model"] == "B"
        assert {witness["A"]["model"], witness["B"]["model"]} == {"A", "B"}
    pinned, _ = interactions.discover(doc, structural, rows, scope, pinned=True, **args)
    assert not pinned


def test_short_or_incomplete_evidence_and_frozen_domain():
    doc, proposals, rows, scope, args = masked_fixture()
    found, report = interactions.discover(
        doc, proposals, rows, {**scope, "missing": "task"}, **args
    )
    assert not found and report["status"] == "insufficient_evidence"
    found, report = interactions.discover(
        doc, proposals, rows, scope, pinned=True, **args
    )
    assert not found and report["attempted_paths"] == 0
    rows[0].pop("projection_scores")
    found, report = interactions.discover(doc, proposals, rows, scope, **args)
    assert not found and report["reasons"]["undecidable joint edit"] == 2
    rows[0]["selected_model"] = "A"
    found, report = interactions.discover(doc, proposals, rows, scope, **args)
    assert not found and report["status"] == "insufficient_evidence"


def test_decision_name_alone_cannot_qualify_a_pair():
    doc, proposals, rows, scope, args = masked_fixture()
    doc["recipes"][0]["decisions"][1]["modelRefs"] = [{"model": "B"}]
    found, report = interactions.discover(doc, proposals, rows, scope, **args)
    assert (
        not found
        and report["reasons"]["joint repeats parent or single edit behavior"] == 2
    )
    # Missing and explicit false both become a disabled static model reference.
    near = doc["recipes"][0]["decisions"][1]["modelRefs"][0]
    near.update(use_reasoning=False, reasoning_mode="disabled")
    lanes = doc["recipes"][0]["decisions"]
    assert rule_replay.delivery_policy(lanes[0]) == rule_replay.delivery_policy(
        lanes[1]
    )
    found, _ = interactions.discover(doc, proposals, rows, scope, **args)
    assert not found
    # Unknown historical controls cannot certify a same-backend effect.
    near.update(use_reasoning=True, reasoning_mode="enabled")
    found, _ = interactions.discover(doc, proposals, rows, scope, **args)
    assert not found
    packet = signal_evidence.normalize([{**rows[0], "reasoning_mode": "off"}])
    assert packet["requests"][0]["reasoning_mode"] == "off"
    rows[0]["reasoning_mode"] = packet["requests"][0]["reasoning_mode"]
    found, _ = interactions.discover(doc, proposals, rows, scope, **args)
    joint = next(iter(found.values()))
    assert joint["delivery"]["same_model_policy_changes"] == 1
    rows[0]["reasoning_mode"] = "on"
    found, report = interactions.discover(doc, proposals, rows, scope, **args)
    assert (
        not found
        and "parent reasoning settings disagree with dispatch evidence"
        in report["reasons"]
    )
    rows[0]["reasoning_effort"] = "medium"
    doc["recipes"][0]["decisions"][0]["modelRefs"][0].update(
        use_reasoning=True, reasoning_effort="high"
    )
    found, report = interactions.discover(doc, proposals, rows, scope, **args)
    assert not found and report["status"] == "insufficient_evidence"


def test_four_way_receipt_materializes_same_hash_and_signs_request_scope():
    fixture = test_loop.LoopTest()
    fixture.setUp()
    try:
        doc, pairs, example, _, _ = masked_fixture()
        run = fixture.root / "fixed"
        recipe = doc["recipes"][0]
        recipe["decisions"][0]["modelRefs"][0]["model"] = "A"
        recipe["decisions"][1]["modelRefs"][0]["model"] = "B"
        put(run / "config.yaml", doc)
        sha = digest((run / "config.yaml").read_bytes())
        binding = run / "dsh/bindings/task/fixed.json"
        put(binding, {**get(binding), "source_sha256": sha})
        rows = [
            {
                **example[0],
                "request_id": f"row-{i}",
                "selected_model": "A",
                "projection_scores": {"difficulty": 0.6 if i % 2 else 0.9},
            }
            for i in range(24)
        ]
        (run / "requests.jsonl").write_text(
            "\n".join(
                json.dumps({"request_id": row["request_id"], "response_headers": {}})
                for row in rows
            )
        )
        parent = fixture.record("fixed")
        packet = fixture.root / "packet.json"
        put(
            packet,
            {
                "schema": "recipe-lab-signal-evidence-v1",
                "router_config_sha256": sha,
                "requests": rows,
            },
        )
        bspace = fixture.root / "boundary.json"
        put(bspace, {**pairs["B"][1]["space"], "base_config_sha256": sha})
        args = [
            "--parent",
            parent,
            "--fast",
            "B",
            "--signal-evidence",
            packet,
            "--edit-space",
            bspace,
        ]
        tree = fixture.cli("tree", *args)
        joints = next(
            f["classes"] for f in tree["root"]["families"] if f["family"] == "joint"
        )
        assert joints and all(n["changed_requests"] == 12 for n in joints)
        joint = joints[0]
        # A pinned campaign may enroll this exact pair without silently adding other pairs.
        workspace = fixture.root
        space = workspace / "joint.json"
        put(space, joint["proposal"]["space"])
        manifest = workspace / "manifest.json"
        put(
            manifest,
            {
                "schema": "recipe-lab-edit-spaces-v1",
                "files": [{"file": space.name, "sha256": digest(space.read_bytes())}],
            },
        )
        decision = fixture.cli(
            "decide",
            "--parent",
            parent,
            "--fast",
            "B",
            "--signal-evidence",
            packet,
            "--edit-space",
            manifest,
        )
        selected = decision["receipt"]["selected"]
        assert (
            selected["family"] == "joint"
            and selected["config_sha256"] == joint["config_sha256"]
        )
        assert selected["interaction"]["witness_count"] == 12
        receipt, out = workspace / "decision.json", workspace / "child.yaml"
        put(receipt, decision)
        fixture.cli(
            "propose", "--base", parent, "--decision-receipt", receipt, "--out", out
        )
        assert digest(out.read_bytes()) == selected["config_sha256"]
        signed = fixture.cli(
            "signature",
            "--base",
            parent,
            "--prefixes",
            parent,
            "--space",
            space,
            "--value",
            "apply",
            "--candidate",
            out,
            "--signal-evidence",
            packet,
            "--fast",
            "B",
        )
        assert (
            signed["total"]["changed"] == 12
            and signed["candidate_sha256"] == selected["config_sha256"]
        )
    finally:
        fixture.doCleanups()


def test_same_field_and_invalid_joint_order_are_rejected():
    doc, proposals, _, _, args = masked_fixture()
    left = proposals["A"][1]
    base = {
        k: left["space"][k] for k in ("base_config_sha256", "recipe", "public_model")
    }
    plan = {
        **base,
        "schema": "recipe-lab-joint-space-v1",
        "action": "joint_edit",
        "steps": [left, left],
    }
    with pytest.raises(ValueError, match="same parameter"):
        native_action.apply(
            doc,
            json.dumps(plan).encode(),
            "apply",
            public_model="public",
            config_sha256=args["base_sha"],
        )
    # Each drop alone leaves a legal two-child OR; dropping both would leave one child.
    fields = doc["recipes"][0]["decisions"][0]["rules"]["conditions"]
    fields[0] = {"type": "systemone", "name": "difficulty", "label": "deep"}
    right = {
        "space": {**left["space"], "branch": fields[0]},
        "value": "systemone:difficulty:deep",
    }
    plan["steps"] = [left, right]
    with pytest.raises(ValueError, match="one-condition"):
        native_action.apply(
            doc,
            json.dumps(plan).encode(),
            "apply",
            public_model="public",
            config_sha256=args["base_sha"],
        )


def test_static_joint_materialization_checks_global_routing():
    doc, proposals, _, _, args = masked_fixture()
    doc.setdefault("global", {}).setdefault("router", {})["learning"] = {
        "enabled": True
    }
    left, right = proposals["A"][1], proposals["B"][1]
    joint = {
        k: left["space"][k] for k in ("base_config_sha256", "recipe", "public_model")
    }
    joint.update(
        schema="recipe-lab-joint-space-v1", action="joint_edit", steps=[left, right]
    )
    with pytest.raises(ValueError, match="statically replayable"):
        native_action.apply(
            doc,
            json.dumps(joint).encode(),
            "apply",
            public_model="public",
            config_sha256=args["base_sha"],
        )
