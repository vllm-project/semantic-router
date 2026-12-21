"""Exercise the conversation-condition editor and its replay evidence."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_lab.actions import condition_action
from recipe_lab.core.loop_evidence import digest
from recipe_lab.planning import planning_space
from recipe_lab.search import exposure, rule_replay


def document():
    return {
        "version": "v0.5",
        "entrypoints": [{"model_names": ["public"], "recipe": "main"}],
        "providers": {"models": [{"name": "A"}, {"name": "B"}]},
        "recipes": [
            {
                "name": "main",
                "signals": {
                    "conversation": [
                        {
                            "name": "tool_loop",
                            "feature": {
                                "type": "exists",
                                "source": {"type": "active_tool_loop"},
                            },
                        },
                        {
                            "name": "assistant_messages",
                            "feature": {
                                "type": "count",
                                "source": {"type": "message", "role": "assistant"},
                            },
                            "predicate": {"gte": 2},
                        },
                    ]
                },
                "decisions": [
                    {
                        "name": "fast",
                        "priority": 10,
                        "rules": {
                            "operator": "AND",
                            "conditions": [
                                {"type": "conversation", "name": "tool_loop"}
                            ],
                        },
                        "modelRefs": [{"model": "A"}],
                    }
                ],
            }
        ],
    }


def space(doc, **changes):
    raw = {
        "schema": "recipe-lab-condition-space-v1",
        "action": "toggle_conversation_condition",
        "base_config_sha256": digest(yaml.safe_dump(doc).encode()),
        "public_model": "public",
        "recipe": "main",
        "decision": "fast",
        "condition": {"signal": "assistant_messages", "negated": True},
        "allowed_states": [True, False],
    }
    raw.update(changes)
    return yaml.safe_dump(raw).encode()


class ConditionActionTest(unittest.TestCase):
    def test_adds_and_removes_the_negated_condition(self):
        doc = document()
        raw = space(doc)
        added, edit = condition_action.apply_condition(
            doc,
            raw,
            present=True,
            public_model="public",
            config_sha256=digest(yaml.safe_dump(doc).encode()),
        )
        conditions = added["recipes"][0]["decisions"][0]["rules"]["conditions"]
        self.assertIn(
            {
                "operator": "NOT",
                "conditions": [{"type": "conversation", "name": "assistant_messages"}],
            },
            conditions,
        )
        self.assertEqual(edit["after"], True)
        removed, _ = condition_action.apply_condition(
            added,
            raw,
            present=False,
            public_model="public",
            config_sha256=digest(yaml.safe_dump(doc).encode()),
        )
        self.assertEqual(
            removed["recipes"][0]["decisions"][0]["rules"]["conditions"],
            conditions[:-1],
        )

    def test_rejects_missing_or_unchanged_conditions(self):
        doc = document()
        raw = space(doc)
        with self.assertRaises(ValueError):
            condition_action.apply_condition(
                doc,
                raw,
                present=False,
                public_model="public",
                config_sha256=digest(yaml.safe_dump(doc).encode()),
            )
        with self.assertRaises(ValueError):
            condition_action.apply_condition(
                doc,
                space(doc, condition={"signal": "absent", "negated": True}),
                present=True,
                public_model="public",
                config_sha256=digest(yaml.safe_dump(doc).encode()),
            )
        missing = copy.deepcopy(doc)
        missing["recipes"][0]["signals"]["conversation"][1]["feature"]["source"] = {
            "type": "assistant_tool_cycle"
        }
        with self.assertRaises(ValueError):
            condition_action.apply_condition(
                missing,
                space(missing),
                present=True,
                public_model="public",
                config_sha256=digest(yaml.safe_dump(missing).encode()),
            )

    def test_space_and_native_edit_agree_on_the_candidate(self):
        doc = document()
        raw = space(doc)
        candidates = planning_space.native_edits(
            doc,
            raw,
            base_sha=digest(yaml.safe_dump(doc).encode()),
            public_model="public",
            strong="B",
            fast="A",
        )
        self.assertEqual(len(candidates), 1)
        candidate, changed = candidates[0]
        self.assertEqual(candidate["predicate_scope"], "conversation_condition")
        self.assertEqual(
            candidate["predicate"],
            {
                "feature": "conversation_condition",
                "decision": "fast",
                "signal": "assistant_messages",
                "present": True,
            },
        )
        self.assertIn(
            {
                "operator": "NOT",
                "conditions": [{"type": "conversation", "name": "assistant_messages"}],
            },
            changed["recipes"][0]["decisions"][0]["rules"]["conditions"],
        )

    def test_entries_and_materialization_cover_the_condition(self):
        doc = document()
        raw = space(doc)
        entries = list(
            exposure._condition_entries(
                doc,
                "main",
                digest(yaml.safe_dump(doc).encode()),
                "public",
                [raw],
            )
        )
        self.assertEqual(len(entries), 1)
        entry, action, _, value = entries[0]
        self.assertEqual(entry["family"], "conversation_condition")
        self.assertEqual(entry["class"], True)
        self.assertEqual(action, "toggle_conversation_condition")
        changed = exposure._materialize(
            doc,
            action,
            raw,
            value,
            base_sha=digest(yaml.safe_dump(doc).encode()),
            public="public",
        )
        self.assertIn(
            {
                "operator": "NOT",
                "conditions": [{"type": "conversation", "name": "assistant_messages"}],
            },
            changed["recipes"][0]["decisions"][0]["rules"]["conditions"],
        )

    def test_replay_reads_recorded_count_values(self):
        recipe = document()["recipes"][0]
        condition = {"type": "conversation", "name": "assistant_messages"}
        self.assertTrue(
            rule_replay.leaf_state(
                recipe,
                {"signal_values": {"conversation:assistant_messages": 2}},
                condition,
            )
        )
        self.assertFalse(
            rule_replay.leaf_state(
                recipe,
                {"signal_values": {"conversation:assistant_messages": 1}},
                condition,
            )
        )
        # A packet with other conversation values but no record for this
        # signal cannot decide the condition, so it stays unknown.
        self.assertIsNone(
            rule_replay.leaf_state(
                recipe,
                {"signal_values": {"conversation:tool_loop": 0}},
                condition,
            )
        )
        # Legacy packets only carried matched signal names; absence is false.
        self.assertFalse(
            rule_replay.leaf_state(recipe, {"signals": {"conversation": []}}, condition)
        )

    def _annotate(self, root, rows, edit_spaces):
        packet = Path(root) / "packet.json"
        packet.write_text(
            json.dumps({"schema": "recipe-lab-signal-evidence-v1", "requests": rows}),
            encoding="utf-8",
        )
        doc = document()
        space = {
            "inventory": {
                "recipe": "main",
                "decisions": [],
                "decision_priorities": [],
                "choice_labels": [],
                "projection_boundaries": [],
                "semantic_thresholds": [],
                "families": {"binding": {"first_tool_model": {"targets": []}}},
            }
        }
        return exposure.annotate(
            doc,
            space,
            packet,
            public="public",
            strong="B",
            fast="A",
            base_sha=digest(yaml.safe_dump(doc).encode()),
            edit_spaces=edit_spaces,
        )

    def test_condition_exposure_replays_recorded_counts(self):
        with tempfile.TemporaryDirectory() as root:
            result = self._annotate(
                root,
                [
                    {
                        "request_id": "c1",
                        "decision": "fast",
                        "duration_ms": 10,
                        "signals": {"conversation": ["tool_loop"]},
                        "signal_values": {"conversation:assistant_messages": 1},
                    },
                    {
                        "request_id": "c2",
                        "decision": "fast",
                        "duration_ms": 20,
                        "signals": {"conversation": ["tool_loop"]},
                        "signal_values": {"conversation:assistant_messages": 3},
                    },
                ],
                [space(document())],
            )
        condition = [
            item
            for item in result["entries"]
            if item["family"] == "conversation_condition"
        ]
        self.assertEqual(len(condition), 1)
        self.assertEqual(condition[0]["changed_requests"], 1)
        self.assertEqual(condition[0]["signature"], ["c2"])
        self.assertEqual(condition[0]["exposure_seconds"], 0.02)
        self.assertEqual(
            condition[0]["directions"],
            {"toward_fast": 0, "toward_strong": 0, "other": 1},
        )

    def test_condition_without_recorded_signal_is_unreplayable(self):
        with tempfile.TemporaryDirectory() as root:
            result = self._annotate(
                root,
                [
                    {
                        "request_id": "c3",
                        "decision": "fast",
                        "duration_ms": 10,
                        "signals": {"conversation": ["tool_loop"]},
                    }
                ],
                [space(document())],
            )
        condition = [
            item
            for item in result["entries"]
            if item["family"] == "conversation_condition"
        ]
        self.assertEqual(len(condition), 1)
        self.assertIsNone(condition[0]["changed_requests"])
        self.assertEqual(condition[0]["reason"], "condition signal not recorded")
        self.assertTrue(condition[0]["unreplayable"])


if __name__ == "__main__":
    unittest.main()
