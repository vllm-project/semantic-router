"""Discover and execute structural candidates through the development CLI."""

import pytest
import test_loop
import yaml
from recipe_lab.actions import generation, rule_branch_action
from recipe_lab.core.loop_evidence import digest
from test_loop import get, put
from test_rule_branch_action import document


@pytest.fixture
def project():
    fixture = test_loop.LoopTest()
    fixture.setUp()
    try:
        cfg = document()
        cfg["recipes"][0]["decisions"][0]["rules"]["conditions"] = [
            {"type": "systemone", "name": "turn", "label": "implement"},
            {"type": "keyword", "name": "failure"},
            {"type": "keyword", "name": "deep"},
        ]
        cfg["recipes"][0]["signals"] = {
            "systemone": [
                {
                    "name": "turn",
                    "question": {
                        "type": "choice",
                        "choices": [{"key": "implement"}, {"key": "plan"}],
                    },
                }
            ],
            "keywords": [
                {"name": "failure", "keywords": ["failed"]},
                {"name": "deep", "keywords": ["deep"]},
            ],
        }
        cfg["recipes"][0]["decisions"][0]["modelRefs"] = [{"model": "A"}]
        cfg["recipes"][0]["decisions"][1]["modelRefs"] = [{"model": "B"}]
        run = fixture.root / "fixed"
        put(run / "config.yaml", cfg)
        binding = run / "dsh/bindings/task/fixed.json"
        put(
            binding,
            {
                **get(binding),
                "source_sha256": digest((run / "config.yaml").read_bytes()),
            },
        )
        yield fixture, fixture.record("fixed"), cfg
    finally:
        fixture.doCleanups()


def test_discovered_or_leaf_reaches_real_proposal(project):
    fixture, parent, cfg = project
    args = ["--parent", parent, "--fast", "B"]
    tree = fixture.cli("tree", *args)
    nodes = [node for family in tree["root"]["families"] for node in family["classes"]]
    branch = next(
        n for n in nodes if n["class_id"] == "branch:strong:systemone:turn:implement"
    )
    assert branch["source"] == "discovered_edit_space"
    decision = fixture.cli("decide", *args)
    assert decision["receipt"]["selected"]["class_id"] == branch["class_id"]
    receipt = fixture.root / "decision.json"
    put(receipt, decision)
    out = fixture.root / "child.yaml"
    proposed = fixture.cli(
        "propose", "--base", parent, "--decision-receipt", receipt, "--out", out
    )
    assert (
        proposed["config_sha256"] == branch["config_sha256"] == digest(out.read_bytes())
    )
    child = yaml.safe_load(out.read_bytes())
    assert len(child["recipes"][0]["decisions"][0]["rules"]["conditions"]) == 2
    assert cfg["recipes"][0]["decisions"][1] == child["recipes"][0]["decisions"][1]

    # Explicitly declaring the discovered edit emits just one candidate.
    space = fixture.root / "one.json"
    put(space, branch["proposal"]["space"])
    explicit = fixture.cli("tree", *args, "--edit-space", space)
    family = next(f for f in explicit["root"]["families"] if f["family"] == "branch")
    assert len(family["classes"]) == 1
    manifest = fixture.root / "allowed.json"
    put(
        manifest,
        {
            "schema": "recipe-lab-edit-spaces-v1",
            "files": [{"file": space.name, "sha256": digest(space.read_bytes())}],
        },
    )
    frozen = fixture.cli("tree", *args, "--edit-space", manifest)["root"]
    assert {
        n["class_id"]
        for f in frozen["families"]
        for n in f["classes"]
        if not n["parent"]
    } == {branch["class_id"]}


def test_pinned_generation_edit_remains_selectable(project):
    fixture, parent, cfg = project
    base = digest((fixture.root / "fixed/config.yaml").read_bytes())
    proposal = next(
        generation.proposals(
            cfg,
            "public",
            base,
            search={"decisions": ["strong"], "max_tokens_limit": [128]},
        )
    )
    space = fixture.root / "cap.json"
    put(space, proposal["space"])
    manifest = fixture.root / "allowed.json"
    put(
        manifest,
        {
            "schema": "recipe-lab-edit-spaces-v1",
            "files": [{"file": space.name, "sha256": digest(space.read_bytes())}],
        },
    )
    decision = fixture.cli(
        "decide", "--parent", parent, "--fast", "B", "--edit-space", manifest
    )
    assert decision["receipt"]["selected"]["proposal"] == proposal


def test_discovery_preserves_reasons_for_unsupported_disjuncts():
    recipe = document()["recipes"][0]
    rules = recipe["decisions"][0]["rules"]
    rules["conditions"].append(dict(rules["conditions"][0]))
    sites = list(rule_branch_action.discover(recipe))
    assert "exactly one" in next(
        s["reason"] for s in sites if s["branch"]["name"] == "difficulty"
    )
    rules["conditions"] = rules["conditions"][:2]
    assert all(
        "one-condition" in s["reason"] for s in rule_branch_action.discover(recipe)
    )
