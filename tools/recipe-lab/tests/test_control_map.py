"""The control map declares family order and direction, then verifies evidence."""

import unittest

from recipe_lab.search import control_map


def item(
    class_id,
    family,
    representative,
    signature=None,
    direction="ambiguous",
    directions=None,
):
    return {
        "class_id": class_id,
        "family": family,
        "representative": representative,
        "signature": signature,
        "direction": direction,
        "directions": directions,
    }


class ControlMapTest(unittest.TestCase):
    def setUp(self):
        self.document, self.sha = control_map.load()

    def test_map_declares_every_family_in_order(self):
        self.assertEqual(
            [row["name"] for row in self.document["families"]],
            list(control_map.FAMILIES),
        )
        self.assertEqual(len(self.sha), 64)

    def test_nested_signatures_verify_an_ordered_family(self):
        report = control_map.verify(
            self.document,
            [
                item("window:1:5", "trigger", 5, ["r1"]),
                item("window:1:8", "trigger", 8, ["r1", "r2"]),
                item("window:1:12", "trigger", 12, ["r1", "r2", "r3"]),
            ],
        )
        trigger = next(row for row in report["families"] if row["family"] == "trigger")
        self.assertTrue(trigger["verified"])
        self.assertEqual(report["disabled"], [])

    def test_two_directions_are_verified_independently(self):
        report = control_map.verify(
            self.document,
            [
                item("window:1:5", "trigger", 5, ["r1"], "toward_fast"),
                item("window:1:8", "trigger", 8, ["r1", "r2"], "toward_fast"),
                item("window:3:2", "trigger", 2, ["r9"], "toward_strong"),
                item("window:3:1", "trigger", 1, ["r8", "r9"], "toward_strong"),
            ],
        )
        trigger = next(row for row in report["families"] if row["family"] == "trigger")
        self.assertTrue(trigger["verified"])
        self.assertEqual(report["disabled"], [])

    def test_signatures_outside_the_nesting_disable_the_family(self):
        report = control_map.verify(
            self.document,
            [
                item("window:1:5", "trigger", 5, ["r1"]),
                item("window:1:8", "trigger", 8, ["r2", "r3"]),
            ],
        )
        trigger = next(row for row in report["families"] if row["family"] == "trigger")
        self.assertFalse(trigger["verified"])
        self.assertIn("not nested", trigger["reason"])
        self.assertEqual(report["disabled"], ["trigger"])

    def test_observed_direction_conflict_disables_a_target_family(self):
        report = control_map.verify(
            self.document,
            [
                item(
                    "first_tool:agentic:b",
                    "binding",
                    "b",
                    direction="toward_fast",
                    directions={"toward_fast": 0, "toward_strong": 2, "other": 0},
                )
            ],
        )
        binding = next(row for row in report["families"] if row["family"] == "binding")
        self.assertFalse(binding["verified"])
        self.assertIn("disagrees", binding["reason"])
        self.assertIn("binding", report["disabled"])

    def test_missing_evidence_is_null_not_false(self):
        report = control_map.verify(self.document, [])
        self.assertTrue(all(row["verified"] is None for row in report["families"]))
        self.assertEqual(report["disabled"], [])


if __name__ == "__main__":
    unittest.main()
