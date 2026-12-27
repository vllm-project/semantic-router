"""Cross-stage matches require comparable, independent observations."""

import json

import pytest
from recipe_lab.core.loop_evidence import digest
from recipe_lab.search import behavior_history as history


def test_distinguish_two_nonpremium_destinations_in_exploration():
    old = {"previous": {"models": ["small", "small"], "strong_mask": "00"}}
    result = history._reversion(["premium", "mid"], ["mid", "small"], old)
    assert (result["changed"], result["restored"], result["novel"]) == (2, 1, 1)
    assert result["ratio"] == 0.5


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
        json.dumps({"delivery_replay": {"helper_sha256": digest(b"new")}})
    )
    anchor = tmp_path / "old.json"
    anchor.write_text(
        json.dumps({"delivery_replay": {"helper_sha256": digest(b"old")}})
    )
    pin = {"path": str(anchor), "sha256": digest(anchor.read_bytes())}
    args = (None, [{"inputs": {"packet": pin}}], {}, None, packet)
    assert history.compare(*args, None, []) == {"status": "exact_only"}
    assert history.compare(*args, helper, []) == {"status": "incomplete_sessions"}
    anchor.write_bytes(b"changed")
    with pytest.raises(ValueError, match="packet changed"):
        history.compare(*args, helper, [])


def test_reversion_uses_one_reference_and_does_not_exclude_partial_reversals():
    old = {"x": {"strong_mask": "1100"}, "y": {"strong_mask": "0010"}}
    # All changes were seen somewhere, but never in a single reference.
    assert history._reversion("0000", "1110", old) == {
        "scope": "model",
        "reference": "x",
        "changed": 3,
        "restored": 2,
        "novel": 1,
        "ratio": 2 / 3,
    }
    assert history._reversion("0000", "0000", old)["ratio"] == 0
    assert history._reversion("0000", "0001", old)["novel"] == 1
    # Reverting every local change doesn't make the whole policy identical.
    assert history._reversion("0000", "1000", old)["ratio"] == 1
    assert history._screen({"local": {"strong_mask": "1000"}}, old)[0] == {}


def test_reopened_root_only_replays_new_references_and_keeps_confirmed_matches(
    tmp_path, monkeypatch
):
    helper = tmp_path / "helper"
    helper.write_bytes(b"binary")
    parent = {"config_sha256": "root", "config": str(tmp_path / "base"), "cases": {}}
    (tmp_path / "base").write_text("{}")
    masks = {
        "root": "0000",
        "first": "1000",
        "alias": "1000",
        "stateful": "1000",
        "new": "0110",
        "other": "1110",
    }

    def event(name):
        p = tmp_path / name
        data = {
            "requests": [{"ladder_move": "hold"}] * 4,
            "delivery_replay": {
                "helper_sha256": digest(b"binary"),
                "public": "auto",
                "fast": "a",
                "strong": "b",
                "prefixes_sha256": name,
                "routes": {
                    k: {"strong_mask": m} for k, m in masks.items() if k != "other"
                },
            },
        }
        p.write_text(json.dumps(data))
        return {
            "inputs": {"packet": {"path": str(p), "sha256": digest(p.read_bytes())}}
        }

    events = [event("root"), event("first")]
    archive = {"first": {}}
    replayed = []

    def refs(ledger, events, closed, current):
        assert events[0]["inputs"]["packet"]["path"] == str(tmp_path / "first")
        return {"cases": {}}, archive

    def native(row, packet, configs, binary):
        which = packet["delivery_replay"]["prefixes_sha256"]
        replayed.append((which, set(configs)))
        return {
            key: {
                "strong_mask": masks[key],
                "behavior": (
                    "different" if key == "stateful" and which == "first" else "same"
                ),
            }
            for key in configs
        }

    monkeypatch.setattr(history, "references", refs)
    monkeypatch.setattr(history, "require_isolated", lambda doc, *args: doc)
    monkeypatch.setattr(
        history.native,
        "inventory",
        lambda *args, **kwargs: {key: {"config": {}} for key in masks},
    )
    monkeypatch.setattr(history, "_vectors", native)
    args = (None, events, {}, parent, tmp_path / "root")
    eligible = ["first", "alias", "stateful", "new"]
    first = history.compare(*args, helper, eligible)
    assert first["duplicates"] == {"alias": "first"}
    assert first["reversions"]["new"]["novel"] == 2
    assert first["reversions"]["stateful"]["ratio"] == 1
    assert "first" not in first["reversions"]
    assert [name for name, _ in replayed] == ["root", "first"]
    replayed.clear()
    events.append(event("other"))
    archive["other"] = {}
    fresh = history.compare(*args, helper, eligible, previous=first)
    assert replayed == [("root", {"other"})]
    assert fresh["reversions"]["new"]["restored"] == 2
    assert fresh["nearest_model_changes"]["new"] == 1
    assert fresh["duplicates"] == first["duplicates"]
    assert fresh == history.compare(*args, helper, eligible)
    replayed.clear()
    assert history.compare(*args, helper, eligible, previous=fresh) == fresh
    assert history.compare(*args, None, eligible, previous=fresh) == fresh
    assert not replayed
    (tmp_path / "first").write_text("{}")
    with pytest.raises(ValueError, match="packet changed"):
        history.compare(*args, helper, eligible, previous=fresh)
