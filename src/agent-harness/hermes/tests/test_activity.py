"""Activity must not infer a join from sibling order or from a goal."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsr_activity import Activity, read_receipt


def result(index, child, **changes):
    return {
        "task_index": index,
        "subagent_id": child,
        "summary": "sensitive summary",
        "tool_trace": ["sensitive output"],
        "route": {
            "backend": "vsr",
            "label": "light -> small",
            "model": "small",
            "reasoning_effort": "low",
            **changes,
        },
    }


class ActivityTest(unittest.TestCase):
    def setUp(self):
        self.activity = Activity()
        self.activity.start("parent", "session-a", "a")
        self.activity.start("parent", "session-b", "b")

    def report(self, *entries):
        self.activity.finish("parent", read_receipt(json.dumps({"results": entries})))
        return self.activity.report("parent")

    def test_out_of_order_loads_and_reported_fallback(self):
        self.activity.load("session-b", "b", False, False)
        self.activity.load("session-a", "a", True, False)
        self.activity.load("session-a", "a", True, True)
        self.activity.stop("parent", "session-a")
        self.activity.stop("parent", "session-b")
        self.activity.load("session-a", "a", True, True)  # too late
        report = self.report(
            result(0, "a", model="backup", fallback_activated=True),
            result(1, "b", label="strong -> large (default, timeout)", model="large"),
        )
        self.assertIn("light -> small", report)
        self.assertIn("backup", report)
        self.assertIn("fallback", report)
        self.assertIn("default, timeout", report)
        self.assertRegex(report, r"#0 .*loads=2 reused=2 after_edit=1")
        self.assertRegex(report, r"#1 .*loads=1 reused=0 after_edit=0")
        self.assertNotIn("sensitive", report)
        self.assertNotIn("session-", report)
        self.assertNotIn("small", self.activity.report("other"))

    def test_incomplete_or_unrelated_observations_are_unknown(self):
        self.activity.load("session-b", "a", True, True)
        self.activity.load("session-a", "", True, True)
        self.activity.load("", "a", True, True)
        self.activity.load("session-a", "a", None, None)
        self.activity.start("other", "session-c", "c")
        self.activity.load("session-c", "c", True, True)
        report = self.report(result(0, "a"), result(1, "b"), result(2, "c"))
        self.assertEqual(report.count("skills unknown"), 3)

    def test_duplicate_child_id_cannot_be_disambiguated_by_result(self):
        self.activity.load("session-a", "a", True, True)
        self.activity.stop("parent", "session-a")
        self.activity.start("parent", "another-session", "a")
        self.assertIn("skills unknown", self.report(result(0, "a")))

    def test_concurrent_duplicate_start_is_ambiguous(self):
        self.activity.start("parent", "session-b", "b")
        self.activity.load("session-b", "b", True, False)
        self.assertIn("skills unknown", self.report(result(0, "b")))

    def test_incomplete_skill_flags_keep_the_evidence_unknown(self):
        self.activity.load("session-a", "a", True, False)
        self.activity.load("session-a", "a", True, None)
        self.assertIn("skills unknown", self.report(result(0, "a")))

    def test_refused_child_does_not_claim_a_model_or_expose_the_error(self):
        refused = {
            "task_index": 2,
            "route": {"backend": "vsr", "refused": True},
            "error": "sensitive details",
        }
        text = self.report(result(0, "a"), refused)
        self.assertIn("#2 refused", text)
        self.assertNotIn("sensitive", text)

    def test_bounded_session_view_does_not_reuse_an_evicted_child(self):
        self.activity.load("session-a", "a", True, True)
        for i in range(129):
            self.activity.start("parent", f"session-{i}", str(i))
        self.assertIn("skills unknown", self.report(result(0, "a")))
        for i in range(33):
            self.activity.finish(f"parent-{i}", {"results": [result(0, str(i))]})
        self.assertNotIn("small", self.activity.report("parent"))
        self.assertIn("small", self.activity.report("parent-32"))

    def test_background_handle_is_not_a_final_result(self):
        self.activity.finish(
            "parent",
            {
                "status": "dispatched",
                "mode": "background",
                "subagent_ids": ["a", "b"],
                "goals": ["sensitive", "sensitive"],
            },
        )
        self.assertIn("unknown", self.activity.report("parent"))
        self.activity.model("session-a", "b", "mismatch")
        self.activity.model("session-b", "b", "large")
        self.activity.model("session-a", "a", "small")
        self.activity.load("session-a", "a", True, True)
        self.activity.stop("parent", "session-a")
        self.activity.model("session-a", "a", "late")
        text = self.activity.report("parent")
        self.assertIn("intent and fallback unknown", text)
        self.assertRegex(text, r"observed small.*loads=1 reused=1 after_edit=1")
        self.assertRegex(text, r"observed large.*skills unknown")
        self.assertNotIn("small", self.activity.report("other"))
        self.assertNotRegex(text, "mismatch|late|sensitive")
        self.assertNotIn("observed", self.report(result(0, "a")))

    def test_non_delegation_models_and_unrelated_background_tasks_stay_private(self):
        self.activity.model("session-a", "a", "sensitive")
        self.activity.finish(
            "other",
            {
                "mode": "background",
                "status": "dispatched",
                "subagent_ids": ["a"],
            },
        )
        self.assertNotIn("sensitive", self.activity.report("other"))
        self.assertNotIn("sensitive", self.activity.report("parent"))

    def test_background_refusal_does_not_hide_or_renumber_the_live_child(self):
        self.activity.finish(
            "parent",
            {
                "status": "dispatched",
                "subagent_ids": ["b"],
                "refused": [
                    {
                        "task_index": 0,
                        "error": "sensitive error",
                        "route": {"backend": "vsr", "refused": True},
                    },
                    result(1, "a", backend="foreign", refused=True),
                    None,
                ],
            },
        )
        self.activity.model("session-b", "b", "large")
        view = self.activity.report("parent")
        self.assertIn("#0 refused", view)
        self.assertIn("b [active] observed large", view)
        self.assertNotRegex(view, "sensitive|#1|small")
        self.activity.finish("parent", {"status": "dispatched", "subagent_ids": ["a"]})
        self.assertNotIn("refused", self.activity.report("parent"))

    def test_continued_child_keeps_its_observations_and_accepts_new_events(self):
        self.activity.finish("parent", {"status": "dispatched", "subagent_ids": ["b"]})
        self.activity.load("session-b", "b", False, False)
        self.activity.model("session-b", "b", "large")
        self.activity.stop("parent", "session-b")
        self.activity.load("session-b", "b", True, True)
        self.activity.start("parent", "session-b", "b")
        self.activity.load("session-b", "b", True, False)
        self.activity.model("session-b", "b", "backup")
        view = self.activity.report("parent")
        self.assertIn("b [active] observed backup", view)
        self.assertIn("loads=2 reused=1 after_edit=0", view)

    def test_non_receipts_cannot_show_a_previous_batch(self):
        for value in (
            None,
            "bad json",
            [],
            {"results": [None]},
            {"status": "running"},
            {"results": [result(0, "a", backend="foreign")]},
        ):
            with self.subTest(value=value):
                self.assertIn("small", self.report(result(0, "a")))
                self.activity.finish("parent", read_receipt(value))
                self.assertNotIn("small", self.activity.report("parent"))
        self.activity.finish("", {"results": [result(0, "a")]})
        self.assertNotIn("small", self.activity.report(""))
