"""Activity must not infer a join from sibling order or from a goal."""

import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path
from threading import Barrier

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

    def dispatch(self, *handles):
        self.activity.finish(
            "parent", {"status": "dispatched", "subagent_ids": list(handles)}
        )

    def test_compact_background_keeps_handles_and_explicit_outcome(self):
        self.dispatch("b", "a")
        self.activity.model("session-a", "a", "small", "turn", started_at=1)
        self.activity.turn_ended("session-a", "a", "turn", completed=True)
        self.activity.stop("parent", "session-a")
        self.activity.stop("parent", "session-b")
        view = self.activity.report("parent", details=False)
        self.assertIn("b [stopped] completion unknown | observed unknown", view)
        self.assertIn("a [stopped] completed | observed small", view)
        self.assertNotIn("skills unknown", view)
        self.assertIn("skills unknown", self.activity.report("parent", details=True))
        self.assertNotIn("#0", view)

    def test_generation_evidence_is_bounded_and_ambiguous_calls_stay_unknown(self):
        record = self.activity.attempt
        record("", 2, "response observed")
        self.assertIsNone(self.activity.generation(""))
        record("chat", 2, "response observed")
        record("chat", 2, "HTTP 401")
        record("chat", 1, "response observed")
        self.assertIsNone(self.activity.generation("chat"))
        record("chat", 4, "HTTP 403")
        self.assertEqual(self.activity.generation("chat"), "HTTP 403")
        for i in range(32):
            record(f"other-{i}", 3, "response observed")
        self.assertIsNone(self.activity.generation("chat"))
        self.assertEqual(self.activity.generation("other-31"), "response observed")

    def test_compact_foreground_preserves_fallback_and_effort(self):
        self.report(
            result(0, "a", model="smaller"),
            result(
                1,
                "b",
                label="strong -> big (default, timeout)",
                model="backup",
                fallback_activated=True,
            ),
        )
        view = self.activity.report("parent", details=False)
        self.assertIn("light -> small | Hermes smaller (low)", view)
        self.assertIn("strong -> big (default, timeout)", view)
        self.assertIn("Hermes backup (low) [Hermes fallback]", view)

    def test_foreground_completion_uses_the_result_not_the_summary_or_stop(self):
        self.activity.stop("parent", "session-a", "completed")
        for fields, expected in (
            ({"status": "completed", "exit_reason": "completed"}, "completed"),
            (
                {"status": "completed", "exit_reason": "completed", "truncated": True},
                "incomplete",
            ),
            ({"status": "completed", "exit_reason": "max_iterations"}, "incomplete"),
            ({"status": "completed", "truncated": True}, "incomplete"),
            ({"status": "interrupted"}, "incomplete"),
            ({"status": "timeout", "exit_reason": "timeout"}, "incomplete"),
            ({"status": "error", "exit_reason": "error"}, "incomplete"),
            ({"status": "failed", "error": "private"}, "incomplete"),
            ({"status": "completed"}, "completion unknown"),
            ({}, "completion unknown"),
        ):
            with self.subTest(fields=fields):
                row = self.report({**result(0, "a"), **fields})
                self.assertTrue(row.endswith("| " + expected), row)
                self.assertNotRegex(row, "sensitive|private")

    def test_reasons_are_per_child_and_never_expose_free_text(self):
        for fields, reason in (
            (
                {"truncated": True, "exit_reason": "max_iterations"},
                "iteration limit reached",
            ),
            ({"exit_reason": "timeout"}, "timed out"),
            ({"status": "interrupted"}, "interrupted"),
            ({"truncated": True, "exit_reason": "private"}, "truncated"),
            ({"status": "error", "error": "private"}, "error"),
            ({"status": "failed", "exit_reason": ["private"]}, "failed"),
        ):
            with self.subTest(fields=fields):
                self.report(
                    {
                        **result(0, "a"),
                        "status": "completed",
                        "exit_reason": "completed",
                    },
                    {**result(1, "b"), "status": "completed", **fields},
                )
                for details in (True, False):
                    view = self.activity.report("parent", details=details)
                    self.assertNotRegex(view, "private|sensitive")
                    rows = [line for line in view.splitlines() if line.startswith("#")]
                    self.assertNotIn(reason, rows[0])
                    self.assertIn(reason, rows[1])
                    self.assertIn("incomplete", rows[1])
                self.assertIn("1/2 completed", view)
                self.assertIn("partial", view)

    def test_missing_evidence_never_implies_a_reason_or_recovery_action(self):
        self.report({**result(0, "a"), "exit_reason": "private"})
        view = self.activity.report("parent", details=False)
        self.assertIn("completion unknown", view)
        self.assertNotRegex(view, "private|partial|iteration|timed out")

    def test_concurrent_siblings_keep_their_own_completion_in_either_order(self):
        self.dispatch("b", "a")
        barrier = Barrier(2, timeout=5)

        def finish(task):
            session = "session-" + task
            self.activity.model(session, task, "same-model", "turn-" + task)
            if task == "a":
                self.activity.stop("parent", session, "completed")
            barrier.wait()
            self.activity.turn_ended(
                session, task, "turn-" + task, completed=task == "b"
            )
            if task == "b":
                self.activity.stop("parent", session, "completed")

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(finish, ("a", "b")))
        lines = self.activity.report("parent").splitlines()
        self.assertRegex(
            lines[1], r"^b \[stopped\] observed same-model .* \| completed$"
        )
        self.assertRegex(
            lines[2], r"^a \[stopped\] observed same-model .* \| incomplete$"
        )

    def test_missing_or_unmatched_events_do_not_imply_success(self):
        self.dispatch("a", "b", "missing")
        self.activity.model("session-a", "a", "small", "turn-a")
        self.activity.stop("parent", "session-a", "completed")
        for session, task, turn in (
            ("session-a", "b", "turn-a"),
            ("session-b", "a", "turn-a"),
            ("session-a", "a", ""),
            ("session-a", "a", "other-turn"),
        ):
            self.activity.turn_ended(session, task, turn, completed=True)
        self.activity.turn_ended("session-b", "b", "turn-b", completed=True)
        self.assertEqual(self.activity.report("parent").count("completion unknown"), 3)
        self.activity.stop("parent", "session-b", "completed")
        self.assertIn(
            "b [stopped] observed unknown | skills unknown | completed",
            self.activity.report("parent"),
        )

    def test_late_end_cannot_complete_a_continuation(self):
        self.dispatch("a")
        self.activity.model("session-a", "a", "small", "first")
        self.activity.turn_ended("session-a", "a", "first", completed=True)
        self.activity.stop("parent", "session-a", "completed")
        self.assertTrue(self.activity.report("parent").endswith("| completed"))
        self.activity.start("parent", "session-a", "a")
        self.activity.turn_ended("session-a", "a", "first", completed=True)
        self.activity.stop("parent", "session-a", "completed")
        self.assertTrue(self.activity.report("parent").endswith("| completion unknown"))
        self.activity.start("parent", "session-a", "a")
        self.activity.model("session-a", "a", "large", "third")
        self.activity.turn_ended("session-a", "a", "third", completed=False)
        self.activity.turn_ended("session-a", "a", "first", completed=True)
        self.activity.stop("parent", "session-a", "completed")
        self.assertTrue(self.activity.report("parent").endswith("| incomplete"))

    def test_failed_or_interrupted_child_without_a_final_answer(self):
        self.dispatch("a", "b")
        self.activity.stop("parent", "session-a", "failed")
        self.activity.turn_ended(
            "session-b", "b", "t", completed=None, interrupted=True
        )
        self.activity.stop("parent", "session-b")
        self.assertEqual(self.activity.report("parent").count("| incomplete"), 2)

    def test_ambiguous_child_ids_do_not_cross_parents(self):
        self.dispatch("a")
        self.activity.start("other", "session-a", "a")
        self.activity.finish("other", {"status": "dispatched", "subagent_ids": ["a"]})
        self.activity.turn_ended("session-a", "a", "t", completed=True)
        for parent in ("parent", "other"):
            self.activity.stop(parent, "session-a", "completed")
            self.assertTrue(
                self.activity.report(parent).endswith("| completion unknown")
            )

    def test_conflicting_turn_facts_are_not_last_writer_wins(self):
        self.dispatch("a")
        self.activity.stop("parent", "session-a", "completed")
        for flag in (True, False, True):
            self.activity.turn_ended("session-a", "a", "same", completed=flag)
        self.assertTrue(self.activity.report("parent").endswith("| completion unknown"))

    def test_indistinguishable_model_times_do_not_pick_a_winner(self):
        self.dispatch("a")
        for turn, completed in (("one", True), ("two", False), ("one", True)):
            self.activity.model("session-a", "a", turn, turn, started_at=1)
            self.activity.turn_ended("session-a", "a", turn, completed=completed)
        self.activity.stop("parent", "session-a", "completed")
        self.assertIn(
            "observed unknown | skills unknown | completion unknown",
            self.activity.report("parent"),
        )

    def test_replayed_model_and_end_cannot_complete_a_continuation(self):
        self.dispatch("a")
        for attempt in range(2):
            self.activity.model("session-a", "a", "small", "old", started_at=1)
            self.activity.turn_ended("session-a", "a", "old", completed=True)
            self.activity.stop("parent", "session-a", "completed")
            if attempt == 0:
                self.assertTrue(self.activity.report("parent").endswith("| completed"))
                self.activity.start("parent", "session-a", "a")
        self.assertTrue(self.activity.report("parent").endswith("| completion unknown"))

    def test_missing_or_invalid_outcome_flags_do_not_imply_success(self):
        self.dispatch("a", "b")
        self.activity.turn_ended("session-a", "a", "t", completed=1)
        self.activity.turn_ended("session-b", "b", "t", completed=True, failed=True)
        for child in ("a", "b"):
            self.activity.stop("parent", "session-" + child, "completed")
        lines = self.activity.report("parent").splitlines()
        self.assertTrue(lines[1].endswith("| completion unknown"))
        self.assertTrue(lines[2].endswith("| incomplete"))

    def test_end_only_then_delayed_response_from_previous_activation(self):
        self.dispatch("a")
        self.activity.turn_ended("session-a", "a", "old", completed=True)
        self.activity.stop("parent", "session-a", "completed")
        self.activity.start("parent", "session-a", "a")
        self.activity.model("session-a", "a", "previous", "old", started_at=1)
        self.activity.turn_ended("session-a", "a", "old", completed=True)
        self.activity.stop("parent", "session-a", "completed")
        self.assertIn(
            "observed unknown | skills unknown | completion unknown",
            self.activity.report("parent"),
        )

    def test_missing_turn_id_on_retry_cannot_reuse_an_earlier_end(self):
        self.dispatch("a")
        self.activity.model("session-a", "a", "original", "old", started_at=1)
        self.activity.turn_ended("session-a", "a", "old", completed=True)
        self.activity.model("session-a", "a", "backup", None, started_at=3)
        self.activity.stop("parent", "session-a", "completed")
        self.assertIn(
            "observed backup | skills unknown | completion unknown",
            self.activity.report("parent"),
        )

    def test_late_previous_turn_before_the_next_model_cannot_mask_its_result(self):
        self.dispatch("a")
        self.activity.model("session-a", "a", "small", "old")
        self.activity.stop("parent", "session-a", "completed")
        self.activity.start("parent", "session-a", "a")
        self.activity.turn_ended("session-a", "a", "old", completed=True)
        self.activity.model("session-a", "a", "large", "new")
        self.activity.turn_ended("session-a", "a", "new", completed=False)
        self.activity.stop("parent", "session-a", "completed")
        self.assertTrue(self.activity.report("parent").endswith("| incomplete"))

    def test_repeat_turn_in_one_child_does_not_keep_the_first_answer(self):
        self.dispatch("a")
        self.activity.model("session-a", "a", "large", "first", started_at=1)
        self.activity.turn_ended("session-a", "a", "first", completed=True)
        self.activity.model("session-a", "a", "large", "schema-retry", started_at=3)
        self.activity.turn_ended("session-a", "a", "schema-retry", completed=False)
        self.activity.stop("parent", "session-a", "completed")
        self.assertTrue(self.activity.report("parent").endswith("| incomplete"))

    def test_retry_end_without_matching_response_cannot_confirm_the_old_turn(self):
        self.dispatch("a")
        self.activity.model("session-a", "a", "small", "first", started_at=1)
        self.activity.turn_ended("session-a", "a", "first", completed=True)
        self.activity.turn_ended("session-a", "a", "retry", completed=False)
        self.activity.stop("parent", "session-a", "completed")
        self.assertTrue(self.activity.report("parent").endswith("| completion unknown"))

    def test_retry_events_can_arrive_on_either_side_of_stop(self):
        events = ("first-model", "first-end", "retry-model", "retry-end", "stop")
        for order in permutations(events):
            log = Activity()
            log.start("p", "s", "a")
            log.finish("p", {"status": "dispatched", "subagent_ids": ["a"]})
            for event in order:
                turn, _, kind = event.partition("-")
                if kind == "model":
                    started = 1 if turn == "first" else 3
                    log.model("s", "a", turn, turn, started_at=started)
                elif kind == "end":
                    log.turn_ended("s", "a", turn, completed=turn == "first")
                else:
                    log.stop("p", "s", "completed")
            self.assertIn(
                "observed retry | skills unknown | incomplete", log.report("p"), order
            )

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
