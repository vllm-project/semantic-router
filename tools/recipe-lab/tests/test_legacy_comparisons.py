"""Exercise the read-only normalization of historical comparison rows."""

import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.search import legacy_comparisons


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

    def measurement(self, name, path, seconds):
        return self.ledger.append(
            {
                "kind": "measurement",
                "split": "dev",
                "arm": name,
                "recipe": "main",
                "public_model": "public",
                "strong_model": "B",
                "config": str(path),
                "config_sha256": digest(path.read_bytes()),
                "agent_seconds": seconds,
                "hypothesis": "legacy",
                "evidence": {},
                "cases": {
                    "task": {
                        "correct": True,
                        "seconds": seconds,
                        "passed": 1,
                        "total": 1,
                    },
                    "guard": {"correct": True, "seconds": 5, "passed": 1, "total": 1},
                },
            }
        )

    def comparison(self, base, candidate, wins=(), losses=()):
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
                "disposition": None,
                "reason": None,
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

    def test_overwritten_candidate_bytes_are_unmatched(self):
        base = self.write("base.yaml", doc())
        candidate = self.write("window.yaml", doc(upper=8))
        first = self.measurement("base", base, 10)
        second = self.measurement("window", candidate, 8)
        self.comparison(first, second)
        candidate.write_text(yaml.safe_dump(doc(upper=12)), encoding="utf-8")
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(studies, [])
        self.assertIn(
            "config bytes differ from the ledger hash",
            next(iter(report["unmatched"].values())),
        )

    @staticmethod
    def without_guard(payload, signal):
        payload["recipes"][0]["decisions"][0]["rules"]["conditions"] = [
            item
            for item in payload["recipes"][0]["decisions"][0]["rules"]["conditions"]
            if not (
                isinstance(item, dict)
                and item.get("operator") == "NOT"
                and item["conditions"][0].get("name") == signal
            )
        ]
        return payload

    def test_window_plus_guard_removal_is_not_one_edit(self):
        base = self.write("guarded.yaml", doc(with_condition=True))
        mixed = self.write(
            "mixed.yaml",
            self.without_guard(doc(with_condition=True, upper=8), "assistant_messages"),
        )
        first = self.measurement("guarded", base, 10)
        second = self.measurement("mixed", mixed, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(studies, [])
        self.assertTrue(report["unmatched"])

    def test_window_plus_positive_condition_removal_is_unmatched(self):
        base = self.write("base.yaml", doc())
        mixed = doc(upper=8)
        mixed["recipes"][0]["decisions"][0]["rules"]["conditions"] = [
            item
            for item in mixed["recipes"][0]["decisions"][0]["rules"]["conditions"]
            if not (
                isinstance(item, dict)
                and item.get("type") == "conversation"
                and item.get("name") == "has_tools"
            )
        ]
        changed = self.write("mixed-positive.yaml", mixed)
        first = self.measurement("base", base, 10)
        second = self.measurement("mixed", changed, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(studies, [])
        self.assertTrue(report["unmatched"])

    def test_guard_only_edit_keeps_its_declared_signal(self):
        base = self.write("guarded.yaml", doc(with_condition=True))
        plain = self.write(
            "plain.yaml",
            self.without_guard(doc(with_condition=True), "assistant_messages"),
        )
        first = self.measurement("guarded", base, 10)
        second = self.measurement("plain", plain, 8)
        self.comparison(first, second)
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(report["included"], 1, report)
        self.assertEqual(
            (studies[0]["family"], studies[0]["class_id"]),
            ("condition", "condition:fast:assistant_messages:negated"),
        )

    def test_recorded_advance_keeps_the_verified_latency_gain(self):
        base = self.write("base.yaml", doc())
        window = self.write("window.yaml", doc(upper=8))
        first = self.measurement("base", base, 10)
        second = self.measurement("window", window, 8)
        first_row = self.comparison(first, second)
        self.ledger.append(
            {
                **first_row,
                "record_id": None,
                "disposition": "advance-to-holdout",
                "reason": "paired latency gain",
            }
        )
        studies, report = legacy_comparisons.normalize(self.ledger, second["record_id"])
        self.assertEqual(report["included"], 1)
        self.assertEqual(len(studies), 1)
        self.assertEqual(studies[0]["decision"], "advance")
        self.assertGreater(studies[0]["reward"], 0)


if __name__ == "__main__":
    unittest.main()
