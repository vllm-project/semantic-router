"""Cross-stage matches require comparable, independent observations."""

import json

import pytest
from recipe_lab.core.loop_evidence import digest
from recipe_lab.search import behavior_history as history


def test_same_calls_and_near_neighbors_do_not_imply_equal_delivery():
    old = {"a": {"strong_mask": "1100"}, "b": {"strong_mask": "1100"}}
    matches, distance = history._screen(
        {
            "alias": {"strong_mask": "1100"},
            "different_tasks": {"strong_mask": "0011"},
            "rare": {"strong_mask": "1110"},
        },
        old,
    )
    assert matches == {"alias": ["a", "b"]}
    assert distance == {"alias": 0, "different_tasks": 4, "rare": 1}
    current = {k: {"behavior": v} for k, v in [("a", "x"), ("b", "y"), ("alias", "x")]}
    # Only one reference matches on each packet. Different references do not count.
    anchor = {**current, "alias": {"behavior": "y"}}
    assert not history._confirm(matches, current, anchor)
    assert history._confirm(matches, current, current) == {"alias": "a"}


def test_missing_helper_or_incompatible_history_preserves_exploration(tmp_path):
    helper = tmp_path / "helper"
    helper.write_bytes(b"new")
    packet = tmp_path / "now.json"
    packet.write_text(
        json.dumps({"tool_policy_replay": {"helper_sha256": digest(b"new")}})
    )
    anchor = tmp_path / "old.json"
    anchor.write_text(
        json.dumps({"tool_policy_replay": {"helper_sha256": digest(b"old")}})
    )
    pin = {"path": str(anchor), "sha256": digest(anchor.read_bytes())}
    args = (None, [{"inputs": {"packet": pin}}], {}, None, packet)
    assert history.compare(*args, None, []) == {"status": "exact_only"}
    assert history.compare(*args, helper, []) == {"status": "incomplete_windows"}
    anchor.write_bytes(b"changed")
    with pytest.raises(ValueError, match="packet changed"):
        history.compare(*args, helper, [])
