"""Exercise the read-only normalization of historical comparison rows."""

import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.search import legacy_comparisons, search_tree
from test_exposure import projection_fixture


def doc(with_condition=False, upper=3):
    conversation = [
        {
            "name": "tool_loop",
            "feature": {"type": "exists", "source": {"type": "active_tool_loop"}},
        },
        {
            "name": "has_tools",
            "feature": {"type": "count", "source": {"type": "tool_definition"}},
            "predicate": {"gte": 1},
        },
        {
            "name": "started",
            "feature": {"type": "count", "source": {"type": "assistant_tool_cycle"}},
            "predicate": {"gte": 1},
        },
        {
            "name": "late",
            "feature": {"type": "count", "source": {"type": "assistant_tool_cycle"}},
            "predicate": {"gte": upper + 1},
        },
    ]
    conditions = [
        {"type": "conversation", "name": "tool_loop"},
        {"type": "conversation", "name": "has_tools"},
        {"type": "conversation", "name": "started"},
        {"operator": "NOT", "conditions": [{"type": "conversation", "name": "late"}]},
    ]
    if with_condition:
        conversation.append(
            {
                "name": "assistant_messages",
                "feature": {
                    "type": "count",
                    "source": {"type": "message", "role": "assistant"},
                },
                "predicate": {"gte": 2},
            }
        )
        conditions.append(
            {
                "operator": "NOT",
                "conditions": [{"type": "conversation", "name": "assistant_messages"}],
            }
        )
    return {
        "version": "v0.5",
        "entrypoints": [{"model_names": ["public"], "recipe": "main"}],
        "providers": {"models": [{"name": "A"}, {"name": "B"}]},
        "recipes": [
            {
                "name": "main",
                "signals": {"conversation": conversation},
                "decisions": [
                    {
                        "name": "fast",
                        "priority": 10,
                        "rules": {"operator": "AND", "conditions": conditions},
                        "modelRefs": [{"model": "A"}],
                    }
                ],
            }
        ],
    }


def systemone_doc(with_branch=True):
    conditions = [{"type": "systemone", "name": "hard", "label": "deep"}]
    if with_branch:
        conditions.append({"type": "systemone", "name": "failed"})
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
                            "name": "has_tools",
                            "feature": {
                                "type": "count",
                                "source": {"type": "tool_definition"},
                            },
                            "predicate": {"gte": 1},
                        }
                    ],
                    "systemone": [
                        {"name": "hard", "question": {"type": "choice"}},
                        {"name": "failed", "question": {"type": "choice"}},
                    ],
                },
                "decisions": [
                    {
                        "name": "strong",
                        "priority": 20,
                        "rules": {"operator": "OR", "conditions": conditions},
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


def choice_doc(label="deep"):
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
                            "name": "hard",
                            "question": {
                                "type": "choice",
                                "choices": [
                                    {"key": "light"},
                                    {"key": "moderate"},
                                    {"key": "deep"},
                                ],
                            },
                        }
                    ]
                },
                "decisions": [
                    {
                        "name": "strong",
                        "priority": 20,
                        "rules": {
                            "operator": "OR",
                            "conditions": [
                                {"type": "systemone", "name": "hard", "label": label}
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


def projection_doc(cut, *, multi=False):
    config = doc()
    outputs = [{"name": "low", "lt": cut}, {"name": "high", "gte": cut}]
    if multi:
        outputs[1]["lt"] = 2
        outputs.append({"name": "max", "gte": 2})
    config["recipes"][0]["projections"] = {
        "mappings": [{"name": "depth", "method": "threshold_bands", "outputs": outputs}]
    }
    return config


class LegacyComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = loop.Ledger(self.root / "ledger")

    def write(self, name, payload):
        path = self.root / name
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def measurement(self, name, path, seconds, *, recipe="main", strong="B"):
        return self.ledger.append(
            {
                "kind": "measurement",
                "split": "dev",
                "arm": name,
                "recipe": recipe,
                "public_model": "public",
                "strong_model": strong,
                "config": str(path),
                "config_sha256": digest(path.read_bytes()),
                "agent_seconds": seconds,
                "hypothesis": "legacy",
                "evidence": {},
                "cases": {
                    "task": {
                        "termination": "natural_completion",
                        "correct": True,
                        "seconds": seconds,
                        "passed": 1,
                        "total": 1,
                    },
                    "guard": {
                        "termination": "natural_completion",
                        "correct": True,
                        "seconds": 5,
                        "passed": 1,
                        "total": 1,
                    },
                },
            }
        )

    def comparison(
        self, base, candidate, wins=(), losses=(), disposition=None, reason=None
    ):
        return self.ledger.append(
            {
                "kind": "comparison",
                "split": "dev",
                "baseline": base["record_id"],
                "candidate": candidate["record_id"],
                "wins": list(wins),
                "losses": list(losses),
                "jointly_correct": {
                    "task": {"baseline_seconds": 10, "candidate_seconds": 8}
                },
                "disposition": disposition,
                "reason": reason,
            }
        )

    def test_window_and_condition_edits_are_inferred(self):
        base = self.write("base.yaml", doc())
        window = self.write("window.yaml", doc(upper=8))
        condition = self.write("condition.yaml", doc(with_condition=True, upper=8))
        first = self.measurement("base", base, 10)
        second = self.measurement("window", window, 8)
        third = self.measurement("condition", condition, 7)
        self.comparison(first, second)
        self.comparison(second, third)
        studies, report = legacy_comparisons.normalize(self.ledger, third["record_id"])
        self.assertEqual(report["included"], 2, report)
        locations = {(item["family"], item["class_id"]) for item in studies}
        self.assertEqual(
            locations,
            {
                ("trigger", "window:1:8"),
                ("condition", "condition:fast:assistant_messages:negated"),
            },
        )
        self.assertTrue(all(item["inferred"] for item in studies))
        self.assertTrue(all(item["decision"] == "revise" for item in studies))
        self.assertEqual([item["reward"] for item in studies], [0.0, 0.0])

    def test_removed_condition_is_inferred_from_the_parent(self):
        base = self.write("base.yaml", doc(with_condition=True, upper=8))
        window = self.write("window.yaml", doc(upper=8))
        first = self.measurement("base", base, 10)
        second = self.measurement("window", window, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(report["included"], 1, report)
        self.assertEqual(
            (studies[0]["family"], studies[0]["class_id"]),
            ("condition", "condition:fast:assistant_messages:negated"),
        )

    def test_systemone_branch_is_inferred(self):
        base = self.write("base.yaml", systemone_doc(with_branch=True))
        candidate = self.write("candidate.yaml", systemone_doc(with_branch=False))
        first = self.measurement("base", base, 10)
        second = self.measurement("candidate", candidate, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(report["included"], 1, report)
        self.assertEqual(
            (studies[0]["family"], studies[0]["class_id"]),
            ("branch", "branch:strong:systemone:failed"),
        )

    def test_choice_label_is_inferred(self):
        base = self.write("base.yaml", choice_doc("deep"))
        candidate = self.write("candidate.yaml", choice_doc("moderate"))
        first = self.measurement("base", base, 10)
        second = self.measurement("candidate", candidate, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(report["included"], 1, report)
        self.assertEqual(
            (studies[0]["family"], studies[0]["class_id"]),
            ("choice", "choice:strong:hard:moderate"),
        )

    def test_explicit_advance_disposition_is_honored(self):
        base = self.write("base.yaml", choice_doc("deep"))
        candidate = self.write("candidate.yaml", choice_doc("moderate"))
        first = self.measurement("base", base, 10)
        second = self.measurement("candidate", candidate, 8)
        self.comparison(
            first,
            second,
            disposition="advance-to-holdout",
            reason="elapsed-only gain",
        )
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(report["included"], 1, report)
        self.assertEqual(studies[0]["decision"], "advance")
        self.assertGreater(studies[0]["reward"], 0.0)

    def test_conflicting_wins_are_excluded(self):
        base = self.write("base.yaml", doc())
        window = self.write("window.yaml", doc(upper=8))
        first = self.measurement("base", base, 10)
        second = self.measurement("window", window, 8)
        self.comparison(first, second, wins=["guard"])
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(studies, [])
        self.assertEqual(report["included"], 0)
        self.assertTrue(report["conflicts"])

    def test_projection_matches_native_ids_and_rejects_unpaired_or_extra_edits(self):
        for multi, expected in (
            (False, "projection:depth:1.25"),
            (True, "projection:depth:low:high:1.25"),
        ):
            before = projection_doc(1, multi=multi)
            after = projection_doc(1.25, multi=multi)
            first = self.measurement(
                "parent", self.write(f"parent-{multi}", before), 10
            )
            second = self.measurement("child", self.write(f"child-{multi}", after), 8)
            self.comparison(first, second)
            studies, _ = legacy_comparisons.normalize(self.ledger, first["record_id"])
            self.assertEqual(studies[-1]["class_id"], expected)
            after["recipes"][0]["decisions"][0]["priority"] += 1
            self.assertIsNone(
                legacy_comparisons._infer_edit(before, after, "public")[0]
            )
            invalid = projection_doc(1.25, multi=multi)
            invalid["recipes"][0]["projections"]["mappings"][0]["outputs"][1]["gte"] = 1
            self.assertIsNone(
                legacy_comparisons._infer_edit(before, invalid, "public")[0]
            )

    def test_dispositions_update_one_pair_but_separate_runs_still_count(self):
        base = self.measurement("base", self.write("base", doc()), 10)
        path = self.write("window", doc(upper=8))
        candidate = self.measurement("window", path, 9)
        first = self.comparison(base, candidate)
        repeated = self.measurement("repeat", path, 11)
        self.comparison(base, repeated)
        keep = self.comparison(base, candidate, disposition="keep-baseline")
        final = self.comparison(base, candidate, disposition="advance-to-holdout")
        replay = self.comparison(base, candidate, reason="read again")
        bad = self.comparison(
            base, candidate, wins=["absent"], disposition="keep-baseline"
        )
        studies, report = legacy_comparisons.normalize(self.ledger, base["record_id"])
        self.assertEqual([s["decision"] for s in studies], ["advance", "revise"])
        self.assertEqual(report["included"], 2)
        self.assertEqual(
            report["superseded"],
            {item["record_id"]: final["record_id"] for item in (first, keep, replay)},
        )
        self.assertIn(bad["record_id"], report["conflicts"])

    def test_projection_update_attaches_once_to_native_tree_node(self):
        before = projection_fixture()
        path = self.write("parent", before)
        bands = before["recipes"][0]["projections"]["mappings"][0]["outputs"]
        bands[1]["lt"] = bands[2]["gte"] = 0.5375
        child = self.write("candidate", before)

        parent = self.measurement("base", path, 95, recipe="balance", strong="a")
        candidate = self.measurement(
            "candidate", child, 92, recipe="balance", strong="a"
        )
        self.comparison(parent, candidate)
        self.comparison(parent, candidate, disposition="advance-to-holdout")
        tree = search_tree.build(
            self.ledger, parent["record_id"], fast="b", legacy=True
        )
        nodes = [
            node
            for family in tree["root"]["families"]
            for node in family["classes"]
            if node["class_id"] == "projection:effort:effort_medium:effort_high:0.5375"
        ]
        (node,) = nodes
        self.assertEqual(node["n"], 1)
        self.assertEqual(node["reward_mean"], 0.3)
        self.assertFalse(node["untried"])

    def test_elapsed_reward_uses_every_jointly_correct_task_once(self):
        base = {"cases": {name: {"correct": True, "seconds": 10} for name in "abc"}}
        child = {"cases": {**base["cases"], "c": {"correct": True, "seconds": 9}}}
        comparison = {"disposition": "advance-to-holdout"}
        decision, _, detail = legacy_comparisons._decision(base, child, comparison)
        self.assertEqual(decision, "advance")
        self.assertAlmostEqual(
            legacy_comparisons._advance_reward(detail, base), 1 / 3, places=6
        )
        child["cases"]["a"] = {"correct": True}
        self.assertIsNone(legacy_comparisons._decision(base, child, comparison)[0])
        del child["cases"]["a"]
        self.assertIsNone(legacy_comparisons._decision(base, child, comparison)[0])

    def test_rejects_stale_config_and_recovers_labelled_branch(self):
        before = systemone_doc()
        after = systemone_doc()
        after["recipes"][0]["decisions"][0]["rules"]["conditions"].pop(0)
        base = self.measurement("base", self.write("base", before), 10)
        candidate = self.measurement("child", self.write("child", after), 8)
        self.comparison(base, candidate)
        studies, _ = legacy_comparisons.normalize(self.ledger, base["record_id"])
        self.assertEqual(studies[0]["class_id"], "branch:strong:systemone:hard:deep")
        self.write("child", before)
        studies, report = legacy_comparisons.normalize(self.ledger, base["record_id"])
        self.assertFalse(studies)
        self.assertTrue(report["unmatched"])

    def test_multi_edit_comparison_is_unmatched(self):
        base = self.write("base.yaml", doc())
        changed = doc(upper=8)
        changed["recipes"][0]["decisions"][0]["priority"] = 20
        both = self.write("both.yaml", changed)
        first = self.measurement("base", base, 10)
        second = self.measurement("both", both, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(studies, [])
        self.assertTrue(report["unmatched"])


if __name__ == "__main__":
    unittest.main()
