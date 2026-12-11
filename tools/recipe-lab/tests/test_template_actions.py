"""Structural editors: decision rank, choice label and projection boundary."""

import copy

import pytest
import yaml
from recipe_lab.actions.choice_action import apply_choice
from recipe_lab.actions.choice_action import targets as choice_targets
from recipe_lab.actions.priority_action import (
    apply_priority,
)
from recipe_lab.actions.priority_action import (
    targets as priority_targets,
)
from recipe_lab.actions.projection_action import (
    apply_projection,
)
from recipe_lab.actions.projection_action import (
    targets as projection_targets,
)
from recipe_lab.planning.planning_space import native_edits
from test_planning_space import balance_like

SHA = "a" * 64
ARGS = {
    "public_model": "public",
    "config_sha256": SHA,
}


def space(action, schema, **fields):
    return yaml.safe_dump(
        {
            "schema": schema,
            "action": action,
            "base_config_sha256": SHA,
            "public_model": "public",
            "recipe": "balance",
            **fields,
        }
    ).encode()


def priority_space(**fields):
    return space("decision_priority", "recipe-lab-priority-space-v1", **fields)


def choice_space(**fields):
    return space("choice_label", "recipe-lab-choice-space-v1", **fields)


def projection_space(**fields):
    return space("projection_boundary", "recipe-lab-projection-space-v1", **fields)


def labels(doc):
    found = []

    def walk(tree):
        if isinstance(tree, list):
            for item in tree:
                walk(item)
        elif isinstance(tree, dict):
            if "label" in tree:
                found.append(tree["label"])
            for value in tree.values():
                walk(value)

    walk(doc)
    return found


def test_priority_moves_one_rank_and_keeps_the_rest_of_the_recipe():
    doc = balance_like()
    original = copy.deepcopy(doc)
    changed, edit = apply_priority(
        doc,
        priority_space(decision="agentic", allowed_priorities=[599, 801]),
        priority=801,
        **ARGS,
    )
    assert doc == original
    lanes = {lane["name"]: lane for lane in changed["recipes"][0]["decisions"]}
    assert lanes["agentic"]["priority"] == 801
    assert lanes["recovery"]["priority"] == 800
    assert lanes["facts"]["priority"] == 600
    assert edit["before_priority"] == 700 and edit["after_priority"] == 801
    assert edit["request_scope"]


def test_priority_refuses_used_ties_catch_all_and_unknown_values():
    doc = balance_like()
    for fields, priority, message in (
        ({"decision": "agentic", "allowed_priorities": [801]}, 802, "declared"),
        (
            {"decision": "agentic", "allowed_priorities": [800]},
            800,
            "already used",
        ),
        ({"decision": "agentic", "allowed_priorities": [50]}, 50, "catch-all"),
        ({"decision": "fast", "allowed_priorities": [101]}, 101, "catch-all"),
    ):
        with pytest.raises(ValueError, match=message):
            apply_priority(doc, priority_space(**fields), priority=priority, **ARGS)
    with pytest.raises(ValueError, match="action declaration"):
        apply_priority(
            doc,
            space(
                "decision_priority",
                "recipe-lab-priority-space-v0",
                decision="agentic",
                allowed_priorities=[801],
            ),
            priority=801,
            **ARGS,
        )
    with pytest.raises(ValueError, match="parent"):
        apply_priority(
            doc,
            priority_space(
                decision="agentic",
                allowed_priorities=[801],
                base_config_sha256="b" * 64,
            ),
            priority=801,
            **ARGS,
        )


def test_choice_moves_one_label_and_leaves_other_labels_alone():
    doc = balance_like()
    original = copy.deepcopy(doc)
    changed, edit = apply_choice(
        doc,
        choice_space(
            decision="agentic",
            signal="task",
            before_label="agentic",
            allowed_labels=["code", "stem"],
        ),
        label="code",
        **ARGS,
    )
    assert doc == original
    assert "agentic" not in labels(changed["recipes"][0])
    assert "code" in labels(changed["recipes"][0])
    # The facts lane still reads its own labels.
    assert {"facts", "analysis", "writing"} <= set(labels(changed["recipes"][0]))
    assert edit["before_label"] == "agentic" and edit["after_label"] == "code"


def test_choice_preserves_a_condition_predicate_on_an_advertised_leaf():
    doc = balance_like()
    recipe = doc["recipes"][0]
    lane = next(item for item in recipe["decisions"] if item["name"] == "agentic")

    def walk(tree):
        if isinstance(tree, list):
            for item in tree:
                yield from walk(item)
        elif isinstance(tree, dict):
            if "type" in tree and "name" in tree:
                yield tree
            for value in tree.values():
                yield from walk(value)

    leaf = next(
        item
        for item in walk(lane["rules"])
        if item.get("type") == "systemone" and item.get("name") == "task"
    )
    leaf["predicate"] = {"gte": 0.8}
    target = next(
        item
        for item in choice_targets(recipe)
        if item["decision"] == "agentic" and item["current_label"] == "agentic"
    )
    assert target["editable"]
    changed, _ = apply_choice(
        doc,
        choice_space(
            decision="agentic",
            signal="task",
            before_label="agentic",
            allowed_labels=["code"],
        ),
        label="code",
        **ARGS,
    )
    changed_lane = next(
        item for item in changed["recipes"][0]["decisions"] if item["name"] == "agentic"
    )
    changed_leaf = next(
        item
        for item in walk(changed_lane["rules"])
        if item.get("type") == "systemone"
        and item.get("name") == "task"
        and item.get("label") == "code"
    )
    assert changed_leaf["predicate"] == {"gte": 0.8}


def test_choice_refuses_unknown_labels_score_questions_and_repeated_sites():
    doc = balance_like()
    base = {
        "decision": "agentic",
        "signal": "task",
        "before_label": "agentic",
        "allowed_labels": ["code"],
    }
    for fields, label, message in (
        ({**base, "allowed_labels": ["stem"]}, "code", "declared"),
        ({**base, "before_label": "chat"}, "code", "exactly once"),
        ({**base, "signal": "difficulty"}, "code", "choice question"),
    ):
        with pytest.raises(ValueError, match=message):
            apply_choice(doc, choice_space(**fields), label=label, **ARGS)
    repeated = copy.deepcopy(doc)
    lane = next(
        item
        for item in repeated["recipes"][0]["decisions"]
        if item["name"] == "agentic"
    )
    lane["rules"]["conditions"].append(
        {"type": "systemone", "name": "task", "label": "agentic"}
    )
    with pytest.raises(ValueError, match="exactly once"):
        apply_choice(repeated, choice_space(**base), label="code", **ARGS)


def test_projection_moves_both_sides_of_one_shared_boundary():
    doc = balance_like()
    original = copy.deepcopy(doc)
    changed, edit = apply_projection(
        doc,
        projection_space(
            mapping="effort",
            upper_band="effort_medium",
            lower_band="effort_high",
            before=0.675,
            allowed_values=[0.6, 0.7],
        ),
        value=0.6,
        **ARGS,
    )
    assert doc == original
    outputs = {
        output["name"]: output
        for output in changed["recipes"][0]["projections"]["mappings"][0]["outputs"]
    }
    assert outputs["effort_medium"]["lt"] == 0.6
    assert outputs["effort_high"]["gte"] == 0.6
    assert outputs["effort_off"]["lt"] == 0.4
    assert outputs["effort_max"]["gte"] == 1.15
    assert edit["before_boundary"] == 0.675 and edit["after_boundary"] == 0.6


def test_projection_refuses_crossing_bands_and_stale_boundaries():
    doc = balance_like()
    base = {
        "mapping": "effort",
        "upper_band": "effort_medium",
        "lower_band": "effort_high",
        "before": 0.675,
        "allowed_values": [0.3],
    }
    for fields, value, message in (
        ({**base, "allowed_values": [1.2]}, 1.2, "inside the lower band"),
        ({**base, "allowed_values": [0.3]}, 0.3, "above the previous band"),
        ({**base, "before": 0.5, "allowed_values": [0.6]}, 0.6, "parent"),
        (
            {
                **base,
                "upper_band": "effort_off",
                "lower_band": "effort_high",
                "before": 0.4,
                "allowed_values": [0.6],
            },
            0.6,
            "adjacent",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            apply_projection(doc, projection_space(**fields), value=value, **ARGS)


def test_native_edits_materializes_every_declared_structural_class():
    doc = balance_like()
    cases = (
        (
            priority_space(decision="agentic", allowed_priorities=[599, 801]),
            2,
            lambda text: "priority: 801" in text or "priority: 599" in text,
        ),
        (
            choice_space(
                decision="agentic",
                signal="task",
                before_label="agentic",
                allowed_labels=["code", "stem"],
            ),
            2,
            lambda text: "label: code" in text or "label: stem" in text,
        ),
        (
            projection_space(
                mapping="effort",
                upper_band="effort_medium",
                lower_band="effort_high",
                before=0.675,
                allowed_values=[0.6, 0.7],
            ),
            2,
            lambda text: "lt: 0.6" in text or "lt: 0.7" in text,
        ),
    )
    for raw, expected, materialized in cases:
        items = native_edits(
            doc,
            raw,
            base_sha=SHA,
            public_model="public",
            strong="a",
            fast="b",
        )
        assert len(items) == expected
        assert len({item["id"] for item, _ in items}) == expected
        assert all(item["kind"] == "requires_probe" for item, _ in items)
        assert all(item["edit"]["action"] for item, _ in items)
        assert any(
            materialized(yaml.safe_dump(changed, sort_keys=False))
            for _, changed in items
        )


def test_targets_cover_the_same_structural_classes():
    doc = balance_like()
    recipe = doc["recipes"][0]
    priority = {target["decision"]: target for target in priority_targets(recipe)}
    assert priority["agentic"]["classes"] == [
        {"priority": 599, "crosses": "facts"},
        {"priority": 801, "crosses": "recovery"},
    ]
    choices = {
        (target["decision"], target["current_label"]): target
        for target in choice_targets(recipe)
    }
    assert choices[("agentic", "agentic")]["classes"][:2] == ["chat", "writing"]
    assert len(choices[("agentic", "agentic")]["classes"]) == 7
    bands = {
        (target["upper_band"], target["lower_band"]): target
        for target in projection_targets(recipe)
    }
    assert bands[("effort_medium", "effort_high")]["classes"] == [0.5375, 0.9125]
