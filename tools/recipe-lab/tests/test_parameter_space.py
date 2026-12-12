"""Local search ranks executable parameter edits while accounting for each behavior once."""

from copy import deepcopy

import pytest
from recipe_lab.evidence.schedule import check_candidate_matches_node
from recipe_lab.planning.planning_space import window_targets
from recipe_lab.search import (
    allocator,
    legacy_comparisons,
    parameter_space,
    search_protocol,
    search_tree,
)
from test_allocator import cls, mode, state
from test_legacy_comparisons import doc


def family_tree(nodes, ordered=True):
    return {
        "root": {
            "record_id": "parent",
            "families": [
                {"family": nodes[0]["family"], "ordered": ordered, "classes": nodes}
            ],
        },
        "evidence": {},
    }


def semantic(signal, value, **kwargs):
    class_id = f"semantic:{signal}:direct_predicate:{value}"
    node = cls(
        "semantic",
        class_id,
        value,
        ordered=True,
        exposure=kwargs.pop("exposure", 1),
        **kwargs,
    )
    return {**node, "signature": [class_id], "editable": True}


def select(nodes, name, ordered=True):
    return allocator.select(family_tree(nodes, ordered), state(), mode(name))


def test_semantic_neighbors_ignore_closer_values_from_other_signals():
    nodes = [
        semantic("complexity", 0.5),
        semantic("complexity", 0.6, n=1, reward=1),
        semantic("complexity", 0.7, exposure=2),
        semantic("reasoning", 0.61),
    ]
    exploit = select(nodes, "EXPLOIT")
    assert [row["class_id"] for row in exploit["candidates"]] == [
        nodes[0]["class_id"],
        nodes[2]["class_id"],
    ]
    # Equal evidence and change size break ties by class ID, independent of
    # how long the original requests in either intervention happened to take.
    assert exploit["selected"]["class_id"] == nodes[0]["class_id"]
    assert {"class_id": nodes[3]["class_id"], "reason": "not_adjacent"} in exploit[
        "excluded"
    ]
    assert select(nodes, "EXPLORE")["selected"]["class_id"] == nodes[3]["class_id"]


def test_alias_uses_measured_edit_for_neighbors_pruning_and_cap():
    failure = {
        "counted": True,
        "decision": "drop",
        "mechanism": "trajectory_lengthened",
        "guard_regressed": True,
        "reward": -1,
        "order": 1,
    }
    measured = semantic("z", 0.5, n=1, reward=-1, trials=[failure])
    equivalent = semantic("a", 0.4)
    other = semantic("a", 0.7, exposure=5)
    neighbor = semantic("z", 0.7, exposure=2)
    for node in (measured, equivalent):
        node.update(signature=["same-row"], editable=True)
    nodes = [equivalent, measured, other, neighbor]
    search_tree._merge_classes(nodes, {}, [])
    canonical = next(node for node in nodes if node.get("merged_from"))
    search_tree._aggregate(canonical)
    assert canonical["n"] == 1
    assert len(canonical["coordinates"]) == 2
    assert canonical["trials"][0]["class_id"] == measured["class_id"]
    result = select(nodes, "EXPLOIT")
    assert result["selected"]["class_id"] == neighbor["class_id"]
    assert [entry["class_id"] for entry in result["pruning"]] == [neighbor["class_id"]]
    assert not result["cap"]
    canonical["trials"].append({**canonical["trials"][0], "order": 2})
    search_tree._aggregate(canonical)
    result = select(nodes, "EXPLOIT")
    assert set(result["cap"]["semantic"]) == {"semantic:z:direct_predicate"}
    assert result["selected"]["class_id"] == other["class_id"]
    assert result["effective_mode"] == "EXPLORE"


def test_exploit_emits_adjacent_alias_even_if_representative_is_another_edit():
    best = semantic("z", 0.51, n=1, reward=1)
    candidate = semantic("z", 0.7)
    equivalent = semantic("a", 0.6)
    for node in (candidate, equivalent):
        node.update(signature=["same"], editable=True)
    nodes = [best, candidate, equivalent]
    search_tree._merge_classes(nodes, {}, [])
    result = select(nodes, "EXPLOIT")
    assert len(result["candidates"]) == 1
    assert result["selected"]["class_id"] == candidate["class_id"]
    assert result["selected"]["behavior_class_id"] == equivalent["class_id"]


def test_unknown_old_ids_and_unordered_numeric_labels_remain_explorable():
    best = semantic("complexity", 0.6, n=1, reward=1)
    old = cls("semantic", "unknown-old-format", 0.6, exposure=1, ordered=True)
    result = select([best, old], "EXPLOIT")
    assert result["effective_mode"] == "EXPLORE"
    assert result["selected"]["class_id"] == old["class_id"]
    assert result["selected"]["parameter_key"] is None
    best, candidate = [
        cls("choice", f"choice:d:s:{v}", v, ordered=False, exposure=1) for v in (1, 2)
    ]
    best.update(n=1, reward_mean=1)
    assert (
        select([best, candidate], "EXPLOIT", ordered=False)["effective_mode"]
        == "EXPLORE"
    )


def test_priority_and_projection_refine_only_the_selected_field():
    cases = [
        (
            "priority",
            ["priority:fast:10", "priority:slow:11", "priority:fast:14"],
            [10, 11, 14],
        ),
        (
            "projection",
            ["projection:m:a:b:0.5", "projection:m:b:c:0.51", "projection:m:a:b:0.6"],
            [0.5, 0.51, 0.6],
        ),
    ]
    for family, ids, values in cases:
        nodes = [
            cls(family, ident, value, ordered=True, exposure=1)
            for ident, value in zip(ids, values, strict=True)
        ]
        nodes[0].update(n=1, reward_mean=1)
        assert select(nodes, "EXPLOIT")["selected"]["class_id"] == ids[2]
        assert select(nodes, "EXPLORE")["selected"]["class_id"] == ids[1]
    ambiguous = {
        "projection_boundaries": [
            {"mapping": "m", "upper_band": "a", "lower_band": "b"},
            {"mapping": "m", "upper_band": "b", "lower_band": "c"},
        ]
    }
    assert parameter_space.parameter_key("projection:m:0.51", ambiguous) is None


def test_ambiguous_or_partial_direction_never_spreads_pruning():
    failure = {
        "counted": True,
        "decision": "drop",
        "mechanism": "trajectory_lengthened",
        "guard_regressed": True,
        "reward": -1,
    }
    for direction, partial in (("ambiguous", False), ("toward_fast", True)):
        source = semantic("test", 0.4, trials=[failure], direction=direction)
        source["partial"] = partial
        neighbor = semantic("test", 0.5, exposure=2, direction=direction)
        assert not select([source, neighbor], "EXPLORE")["pruning"]


def test_count_windows_with_equal_lower_bounds_round_trip_different_sites():
    config = doc()
    recipe = config["recipes"][0]
    lane = deepcopy(recipe["decisions"][0])
    lane["name"] = "second"
    lane["rules"]["conditions"][-1]["conditions"][0]["name"] = "late_two"
    recipe["decisions"].append(lane)
    upper = {**deepcopy(recipe["signals"]["conversation"][-1]), "name": "late_two"}
    recipe["signals"]["conversation"].append(upper)
    windows = list(window_targets(config, recipe, "public"))
    inventory = {
        "families": {"trigger": {"tool_result_window_upper": {"targets": windows}}}
    }
    ids = []
    for window in windows:
        edit = {**window, "lower": 1, "after_upper": 8}
        class_id = search_protocol._class_id("trigger", edit, windows=windows)
        assert search_tree._locate(search_tree._study_predicate(edit), windows) == (
            "trigger",
            class_id,
        )
        assert (
            search_tree._exposure_class(
                {
                    **window,
                    "family": "tool_result_window_upper",
                    "lower": 1,
                    "class": 8,
                },
                windows=windows,
            )
            == class_id
        )
        assert search_tree._window_bounds(inventory, class_id) == (3, 8)
        assert (
            parameter_space.parameter_key(class_id, inventory)
            == class_id.rpartition(":")[0]
        )
        ids.append(class_id)
    assert len(set(ids)) == 2
    assert parameter_space.parameter_key("window:1:8", inventory) is None
    changed = deepcopy(config)
    changed["recipes"][0]["signals"]["conversation"][-1]["predicate"]["gte"] = 9
    assert legacy_comparisons._infer_edit(config, changed, "public") == (
        ("trigger", ids[-1]),
        None,
    )


def test_schedule_verifies_actual_bytes_of_selected_alias(tmp_path):
    actual = tmp_path / "candidate.yaml"
    actual.write_bytes(b"other alias")
    selected = {"config_sha256": search_tree.digest(b"selected alias")}
    card = {
        "allocator_receipt": {"selected": selected},
        "tree_node": {"config_sha256": search_tree.digest(actual.read_bytes())},
    }
    with pytest.raises(ValueError, match="differ from the allocated edit"):
        check_candidate_matches_node(card, actual)
    actual.write_bytes(b"selected alias")
    card["tree_node"].clear()
    check_candidate_matches_node(card, actual)
