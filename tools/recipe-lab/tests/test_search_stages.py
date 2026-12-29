"""Stage promotion reuses paid evidence and preserves the frozen search budget."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence.schedule import episode_ids
from recipe_lab.evidence.signal_evidence import SCHEMA
from recipe_lab.search import search_accounting as accounting
from recipe_lab.search import stages
from tests import test_loop, test_schedule


@pytest.fixture
def study():
    pilot = test_schedule.ScheduleTest()
    pilot.setUp()
    base = pilot.ledger.measure(pilot.base)
    child = pilot.ledger.measure(pilot.measured)
    enrollment = {
        "enrollment": "f" * 64,
        "study": "bounded",
        "methods": {"tree_guided": ["pilot", "second", "third"]},
        "budget": {"episodes": 12, "proposal_model_tokens": 100},
        "eligible_candidates": [child["config_sha256"]],
        "stage_transitions": {
            "initial_parent": pilot.base,
            "initial_config_sha256": base["config_sha256"],
            "initial_episodes": sorted(episode_ids(base)),
            "development_controls": {
                t: stages.fingerprint(c["controls"]) for t, c in base["cases"].items()
            },
            "declared_initial_space": False,
        },
    }
    folder = accounting.enrollment_root(pilot.ledger) / "bounded"
    test_loop.put(folder / "enrollment.json", enrollment)
    packet = pilot.root / "signal-packet.json"
    test_loop.put(packet, {"schema": SCHEMA, "requests": []})
    args = {
        "study": "bounded",
        "parent": pilot.base,
        "fast": "B",
        "signal_evidence": packet,
        "edit_space": [],
        "schedule_card": [],
        "from_stage": None,
        "promote": None,
        "rollback": None,
        "decide": False,
    }

    def action(**changes):
        return stages.transition(pilot.ledger, SimpleNamespace(**{**args, **changes}))

    def tree(ledger, parent_id, **kwargs):
        sha = child["config_sha256"] if parent_id == pilot.base else "c" * 64
        return {
            "parent": {"record_id": parent_id},
            "root": {
                "excluded_classes": [],
                "families": [
                    {
                        "classes": [
                            {
                                "class_id": "example",
                                "editable": True,
                                "config_sha256": sha,
                            }
                        ]
                    }
                ],
            },
            "evidence": {
                "signal_evidence_sha256": digest(packet.read_bytes()),
                "exposure": {"sufficient": True},
                "correctness_headroom": parent_id,
            },
        }

    with patch.object(stages.search_tree, "build", side_effect=tree):
        try:
            yield SimpleNamespace(
                pilot=pilot,
                base=base,
                child=child,
                enrollment=enrollment,
                folder=folder,
                packet=packet,
                action=action,
            )
        finally:
            pilot.doCleanups()


def test_compare_and_swap_recovery_and_audited_rollback(study):
    s = study
    initial = s.action()
    assert initial == s.action()
    assert initial["coverage"]["partial"]
    assert not initial["coverage"]["uncovered_failures"]
    assert initial["prefix_episodes"] == 0
    old = initial["stage_sha256"]
    assert len(list((s.folder / "stages").glob("*/stage.json"))) == 1
    card = s.pilot.card
    card_hash = digest(card.read_bytes())
    cohort = {
        "parent_measurement": s.pilot.base,
        "parent_config_sha256": s.base["config_sha256"],
        "controls_sha256": s.enrollment["stage_transitions"]["development_controls"],
        "target_task": "task",
        "guard_task": "guard",
        "repeats": 1,
        "episode_cap": 8,
    }
    receipt = {"selected": {"class_id": "example"}}
    binding = (old, "example", "EXPLORE", receipt, card)

    def dispatch(stage_id):
        decision = {"receipt": receipt, "search_stage_sha256": stage_id}
        with patch.object(stages, "decide", return_value=decision):
            return accounting.before_trial(
                s.pilot.ledger,
                "pilot",
                card_hash,
                s.child["config_sha256"],
                stage=cohort,
                binding=binding,
            )

    with pytest.raises(ValueError, match="active stage allocator receipt"):
        dispatch("0" * 64)
    r = dispatch(old)
    assert r["remaining_method_episodes"] == 12
    with pytest.raises(ValueError, match="close the active"):
        s.action(parent=s.pilot.measured, from_stage=old, promote=card)
    # Register previously paid candidate episodes so a merged prefix view can reuse them.
    observations = [
        {
            "episode_sha256": key,
            "valid": True,
            "role": "candidate",
            "strict": True,
            "seconds": 4.0,
        }
        for key in episode_ids(s.child)
    ]
    trial_state = s.pilot.ledger.path.parent / "schedules" / "pilot" / "state.json"
    test_loop.put(trial_state, {"attempts": observations})
    accounting.after_trial(
        s.pilot.ledger, "pilot", card_hash, "advance", 4, history=observations
    )
    summary = {
        "study": "pilot",
        "complete": True,
        "card_sha256": card_hash,
        "decision": "advance",
        "action": {"two_edits": [1, 2]},
        "state_sha256": digest(trial_state.read_bytes()),
        "candidate_sha256": s.child["config_sha256"],
        "by_task": {"guard": {"attempts": observations}},
    }
    with patch.object(stages.decision_summary, "summarize", return_value=summary):
        new = s.action(parent=s.pilot.measured, from_stage=old, promote=card)
        assert new == s.action(parent=s.pilot.measured, from_stage=old, promote=card)
    assert new["prefix_episodes"] == 0 and new["trial_episodes"] == 4
    assert new["completed_trials"] == 1 and new["remaining_trials"] == 2
    assert new["best"]["config_sha256"] == s.child["config_sha256"]
    events = stages.history(s.folder, s.enrollment)
    assert events[1]["candidates"] == {"example": "c" * 64}
    assert events[0]["candidates"] == {"example": s.child["config_sha256"]}
    with pytest.raises(ValueError, match="stale stage"):
        accounting.before_trial(
            s.pilot.ledger,
            "second",
            card_hash,
            s.child["config_sha256"],
            stage=cohort,
            binding=binding,
        )
    rollback = {
        "parent": None,
        "fast": None,
        "signal_evidence": None,
        "from_stage": new["stage_sha256"],
        "rollback": old,
    }
    rolled = s.action(**rollback)
    assert rolled == s.action(**rollback)
    assert rolled["parent"] == initial["parent"] and rolled["best"] == new["best"]
    assert (
        stages.freeze_method(s.folder, s.enrollment, s.child["config_sha256"])[
            "prefix_episodes"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="revisits"):
        accounting.before_trial(
            s.pilot.ledger,
            "second",
            card_hash,
            s.child["config_sha256"],
            stage=cohort,
            binding=(rolled["stage_sha256"], *binding[1:]),
        )
    with pytest.raises(ValueError, match="active stage changed"):
        s.action(parent=s.pilot.measured, from_stage=old, promote=card)


def test_changed_stage_evidence_refuses_dispatch(study):
    study.action()
    test_loop.put(study.packet, {"version": 2})
    with pytest.raises(ValueError, match="stage evidence changed"):
        study.action(parent=None, fast=None, signal_evidence=None, decide=True)
    event = next((study.folder / "stages").glob("*/stage.json"))
    test_loop.put(event, {**test_loop.get(event), "candidates": {}})
    with pytest.raises(ValueError, match="fingerprint changed"):
        study.action(parent=None, fast=None, signal_evidence=None)


def test_new_prefixes_are_charged_once_and_cannot_exceed_budget(study):
    s = study
    original = stages._paid_prefixes(
        s.pilot.ledger, s.enrollment, s.folder, [], s.child
    )
    assert {a["episode_sha256"] for a in original} == episode_ids(s.child)
    assert (
        stages._paid_prefixes(
            s.pilot.ledger,
            s.enrollment,
            s.folder,
            [{"new_prefix_attempts": original}],
            s.child,
        )
        == []
    )
    s.enrollment["stage_transitions"]["initial_episodes"] = []
    s.enrollment["budget"]["episodes"] = 1
    test_loop.put(s.folder / "enrollment.json", s.enrollment)
    with pytest.raises(ValueError, match="prefix executions exceed"):
        s.action()
    assert not list((s.folder / "stages").glob("*/stage.json"))
