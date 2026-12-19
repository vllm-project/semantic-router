"""Exercise the SystemOne disjunct removal editor and its replay evidence."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_lab.actions import rule_branch_action
from recipe_lab.core.loop_evidence import digest
from recipe_lab.planning import planning_space
from recipe_lab.search import exposure, search_tree


def document():
    return {
        "version": "v0.5",
        "entrypoints": [{"model_names": ["public"], "recipe": "main"}],
        "providers": {"models": [{"name": "A"}, {"name": "B"}]},
        "recipes": [
            {
                "name": "main",
                "signals": {
                    "systemone": [
                        {
                            "name": "difficulty",
                            "question": {
                                "type": "choice",
                                "choices": [{"key": "deep"}, {"key": "easy"}],
                            },
                        },
                        {
                            "name": "turn",
                            "question": {
                                "type": "choice",
                                "choices": [{"key": "analysis"}, {"key": "write"}],
                            },
                        },
                        {"name": "failure", "question": {"type": "noul"}},
                    ]
                },
                "decisions": [
                    {
                        "name": "strong",
                        "priority": 20,
                        "rules": {
                            "operator": "OR",
                            "conditions": [
                                {
                                    "type": "systemone",
                                    "name": "difficulty",
                                    "label": "deep",
                                },
                                {
                                    "type": "systemone",
                                    "name": "turn",
                                    "label": "analysis",
                                },
                                {
                                    "type": "systemone",
                                    "name": "failure",
                                    "predicate": {"gte": 0.5},
                                },
                            ],
                        },
                        "modelRefs": [{"model": "B"}],
                    },
                    {
                        "name": "fast",
                        "priority": 1,
                        "rules": {"operator": "AND", "conditions": []},
                        "modelRefs": [{"model": "A"}],
                    },
                ],
            }
        ],
    }


def space(doc, **changes):
    raw = {
        "schema": "recipe-lab-rule-branch-space-v1",
        "action": "remove_rule_branch",
        "base_config_sha256": digest(yaml.safe_dump(doc).encode()),
        "public_model": "public",
        "recipe": "main",
        "decision": "strong",
        "branch": {"type": "systemone", "name": "difficulty", "label": "deep"},
    }
    raw.update(changes)
    return yaml.safe_dump(raw).encode()


def sha(doc):
    return digest(yaml.safe_dump(doc).encode())


class RuleBranchActionTest(unittest.TestCase):
    def test_removes_one_disjunct_and_keeps_the_rest(self):
        doc = document()
        changed, edit = rule_branch_action.apply_branch(
            doc, space(doc), public_model="public", config_sha256=sha(doc)
        )
        conditions = changed["recipes"][0]["decisions"][0]["rules"]["conditions"]
        self.assertEqual(len(conditions), 2)
        self.assertNotIn(
            {"type": "systemone", "name": "difficulty", "label": "deep"}, conditions
        )
        self.assertEqual(
            (edit["decision"], edit["name"], edit["label"], edit["after"]),
            ("strong", "difficulty", "deep", False),
        )
        self.assertEqual(
            len(doc["recipes"][0]["decisions"][0]["rules"]["conditions"]), 3
        )

    def test_rejects_a_branch_that_is_not_one_disjunct(self):
        doc = document()
        absent = space(doc, branch={"type": "systemone", "name": "missing"})
        with self.assertRaises(ValueError):
            rule_branch_action.apply_branch(
                doc, absent, public_model="public", config_sha256=sha(doc)
            )
        nested = copy.deepcopy(doc)
        nested["recipes"][0]["decisions"][0]["rules"] = {
            "operator": "AND",
            "conditions": [
                {"type": "systemone", "name": "turn", "label": "analysis"},
                {"type": "systemone", "name": "difficulty", "label": "deep"},
            ],
        }
        with self.assertRaises(ValueError):
            rule_branch_action.apply_branch(
                nested, space(nested), public_model="public", config_sha256=sha(nested)
            )
        shallow = copy.deepcopy(doc)
        shallow["recipes"][0]["decisions"][0]["rules"]["conditions"] = [
            {"type": "systemone", "name": "difficulty", "label": "deep"},
            {"type": "systemone", "name": "turn", "label": "analysis"},
        ]
        with self.assertRaises(ValueError):
            rule_branch_action.apply_branch(
                shallow,
                space(shallow),
                public_model="public",
                config_sha256=sha(shallow),
            )

    def test_space_and_native_edit_agree_on_the_candidate(self):
        doc = document()
        candidates = planning_space.native_edits(
            doc,
            space(doc),
            base_sha=sha(doc),
            public_model="public",
            strong="B",
            fast="A",
        )
        self.assertEqual(len(candidates), 1)
        candidate, changed = candidates[0]
        self.assertEqual(candidate["predicate_scope"], "rule_branch")
        self.assertEqual(
            candidate["predicate"],
            {
                "feature": "rule_branch",
                "decision": "strong",
                "type": "systemone",
                "name": "difficulty",
                "label": "deep",
            },
        )
        self.assertEqual(
            len(changed["recipes"][0]["decisions"][0]["rules"]["conditions"]), 2
        )

    def test_rejects_repeated_direct_and_nested_disjuncts(self):
        for nested in (False, True):
            with self.subTest(nested=nested):
                doc = document()
                conditions = doc["recipes"][0]["decisions"][0]["rules"]["conditions"]
                duplicate = {**conditions[0], "predicate": {"gte": 0.8}}
                if nested:
                    duplicate = {
                        "operator": "OR",
                        "conditions": [duplicate, *conditions[1:]],
                    }
                conditions.append(duplicate)
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    rule_branch_action.apply_branch(
                        doc, space(doc), public_model="public", config_sha256=sha(doc)
                    )

    def test_study_action_locates_the_branch_class(self):
        action = {
            "action": "remove_rule_branch",
            "after": False,
            "before": True,
            "decision": "strong",
            "label": "deep",
            "name": "difficulty",
            "type": "systemone",
        }
        self.assertEqual(
            search_tree._locate(search_tree._study_predicate(action)),
            ("branch", "branch:strong:systemone:difficulty:deep"),
        )

    def test_card_recovers_the_branch_class(self):
        doc = document()
        raw = space(doc)
        key = "systemone:difficulty:deep"
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "branch.yaml").write_bytes(raw)
            card = folder / "card.json"
            card.write_text("{}", encoding="utf-8")
            recovered = search_tree._space_target(
                card,
                {"space": "branch.yaml"},
                {"candidate": f"edit-{search_tree.digest(raw)[:12]}-{key}"},
                doc,
            )
        self.assertEqual(
            recovered,
            ("branch", "branch:strong:systemone:difficulty:deep"),
        )

    def test_exposure_replays_the_removed_disjunct(self):
        doc = document()
        rows = [
            {
                "request_id": "r1",
                "decision": "strong",
                "duration_ms": 1000,
                "signals": {"decision": ["difficulty:deep"]},
                "signal_values": {
                    "systemone:difficulty:deep": 0.9,
                    "systemone:turn:analysis": 0.1,
                    "systemone:failure": 0.1,
                },
            },
            {
                "request_id": "r2",
                "decision": "strong",
                "duration_ms": 500,
                "signals": {"decision": ["turn:analysis"]},
                "signal_values": {"systemone:turn:analysis": 0.8},
            },
        ]
        with tempfile.TemporaryDirectory() as root:
            packet = Path(root) / "packet.json"
            packet.write_text(
                json.dumps(
                    {"schema": "recipe-lab-signal-evidence-v1", "requests": rows}
                ),
                encoding="utf-8",
            )
            result = exposure.annotate(
                doc,
                {"inventory": {"recipe": "main"}},
                packet,
                public="public",
                strong="B",
                fast="A",
                base_sha=sha(doc),
                edit_spaces=[space(doc)],
            )
            del rows[0]["signal_values"]["systemone:failure"]
            packet.write_text(
                json.dumps(
                    {"schema": "recipe-lab-signal-evidence-v1", "requests": rows}
                ),
                encoding="utf-8",
            )
            partial = exposure.annotate(
                doc,
                {"inventory": {"recipe": "main"}},
                packet,
                public="public",
                strong="B",
                fast="A",
                base_sha=sha(doc),
                edit_spaces=[space(doc)],
            )
            branch = next(e for e in partial["entries"] if e["family"] == "rule_branch")
            self.assertTrue(branch["partial"])
            self.assertIsNone(branch["changed_requests"])
            self.assertEqual(branch["unknown_routes"], 1)
            self.assertIsNone(branch["signature"])
            self.assertIsNone(branch["delivery"])
            replay = exposure.changed_requests(
                doc,
                "remove_rule_branch",
                space(doc),
                "systemone:difficulty:deep",
                packet,
                public="public",
                strong="B",
                fast="A",
                base_sha=sha(doc),
                scope={"r1": "task", "r2": "task"},
            )
            self.assertEqual(replay["observed"], 1)
            self.assertEqual(replay["unknown"], 1)
            self.assertIsNone(replay["changed_requests"])
            self.assertIsNone(replay["by_task"]["task"]["changed"])
            self.assertEqual(replay["by_task"]["task"]["unknown"], 1)
        entries = [
            item for item in result["entries"] if item["family"] == "rule_branch"
        ]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["changed_requests"], 1)
        self.assertEqual(entries[0]["signature"], ["r1"])
        self.assertEqual(entries[0]["exposure_seconds"], 1.0)
        self.assertEqual(
            entries[0]["directions"],
            {"toward_fast": 1, "toward_strong": 0, "other": 0},
        )


class CorrectnessHeadroomTest(unittest.TestCase):
    def test_all_cases_passing_without_regression_removes_quality_headroom(self):
        parent = {"cases": {"a": {"correct": True}, "b": {"correct": True}}}
        self.assertTrue(
            search_tree._correctness_headroom(parent, [])["no_correctness_headroom"]
        )
        self.assertFalse(
            search_tree._correctness_headroom(
                {"cases": {"a": {"correct": True}, "b": {"correct": False}}}, []
            )["no_correctness_headroom"]
        )
        self.assertFalse(
            search_tree._correctness_headroom(
                parent,
                [{"counted": True, "guard_regressed": True}],
            )["no_correctness_headroom"]
        )
        self.assertFalse(
            search_tree._correctness_headroom({"cases": {}}, [])[
                "no_correctness_headroom"
            ]
        )


if __name__ == "__main__":
    unittest.main()
