"""The search state reads only the tree and never invents a missing feature."""

import io
import json
import unittest
from contextlib import redirect_stdout

import test_schedule
from recipe_lab import loop
from recipe_lab.search import mode_control, search_state, search_tree


class SearchStateTest(unittest.TestCase):
    def setUp(self):
        self.f = test_schedule.ScheduleTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def complete(self):
        step = self.f.poll()
        while step["status"] == "run":
            slot = step["next"]
            seconds = 6 if slot["role"] == "candidate" else 8
            step = self.f.poll(self.f.fresh_run(slot, seconds=seconds))
        return step

    def build(self, **kwargs):
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", cards=kwargs.pop("cards", ())
        )
        return search_state.build(tree, **kwargs)

    def test_one_advance_round_has_no_trend_and_starts_with_explore(self):
        self.complete()
        state = search_state.build(
            search_tree.build(self.f.ledger, self.f.base, fast="B", cards=[self.f.card])
        )
        self.assertEqual(state["schema"], "recipe-lab-search-state-v1")
        self.assertIsNone(state["features"]["F1"]["value"])
        self.assertIn("headroom", state["features"]["F1"]["null_reason"])
        self.assertIsNone(state["features"]["F3"]["value"])
        self.assertEqual(state["features"]["F4"]["value"], 0.0)
        self.assertEqual(state["features"]["F5"]["value"], 0.0)
        self.assertEqual(state["features"]["F7"]["value"], 0.0)
        mode = mode_control.diagnose(state)
        self.assertEqual(mode["mode"], "EXPLORE")

    def test_sparse_deferred_history_records_missing_repeat_evidence(self):
        state = {"features": {"F4": {"value": 1, "basis": ["prior"]}}}
        history = [
            {
                "study": "prior",
                "decision": "defer",
                "class_id": "example",
                "candidate_sha256": "c" * 64,
            }
        ]
        result = mode_control.diagnose(state, history)
        self.assertEqual(result["mode"], "MEASURE")
        self.assertIn("paired cases", result["measurement"]["missing_evidence"])

    def test_an_empty_tree_reports_nulls_and_starts_with_explore(self):
        state = self.build()
        for name in ("F1", "F2", "F3", "F4", "F5", "F7"):
            self.assertIsNone(state["features"][name]["value"])
            self.assertTrue(state["features"][name]["null_reason"])
        self.assertEqual(mode_control.diagnose(state)["mode"], "EXPLORE")

    def test_new_schedules_discount_measured_behavior_without_importing_visits(self):
        tree = search_tree.build(self.f.ledger, self.f.base, fast="B")
        node = next(n for f in tree["root"]["families"] for n in f["classes"])
        node.update(
            consumed=True,
            changed_requests=1,
            n=0,
            stage_exclusion="previously_measured_behavior",
        )
        self.assertEqual(search_state.build(tree)["features"]["F2"]["value"], 0)
        legacy = search_state.build(tree, respect_exclusions=False)
        self.assertEqual(legacy["features"]["F2"]["value"], 1)
        self.assertEqual(legacy["studies"], 0)

    def test_headroom_report_is_divided_by_mde(self):
        self.complete()
        report = self.f.root / "headroom.json"
        report.write_text(
            json.dumps(
                {
                    "l0": {"versus_best_fixed": {"joint_seconds_saved": 10}},
                    "mde": {"estimate_seconds": 2, "independent_tasks": 8},
                }
            ),
            encoding="utf-8",
        )
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", cards=[self.f.card]
        )
        state = search_state.build(tree, headroom=report)
        realized = sum(
            study["reflection"]["observed_change"]["seconds_saved"]
            for family in tree["root"]["families"]
            for item in family["classes"]
            for study in item["trials"]
        )
        self.assertEqual(
            state["features"]["F1"]["value"], round((10 - realized) / 2, 6)
        )

    def test_headroom_needs_eight_common_tasks(self):
        report = self.f.root / "headroom-small.json"
        report.write_text(
            json.dumps(
                {
                    "l0": {"versus_best_fixed": {"joint_seconds_saved": 10}},
                    "mde": {"estimate_seconds": 2, "independent_tasks": 7},
                }
            ),
            encoding="utf-8",
        )
        state = self.build(headroom=report)
        feature = state["features"]["F1"]
        self.assertIsNone(feature["value"])
        self.assertIn("7 independent tasks", feature["null_reason"])

    def test_headroom_without_task_count_stays_null(self):
        report = self.f.root / "headroom-missing.json"
        report.write_text(
            json.dumps(
                {
                    "l0": {"versus_best_fixed": {"joint_seconds_saved": 10}},
                    "mde": {"estimate_seconds": 2},
                }
            ),
            encoding="utf-8",
        )
        state = self.build(headroom=report)
        self.assertIsNone(state["features"]["F1"]["value"])
        self.assertIn("independent_tasks", state["features"]["F1"]["null_reason"])

    def test_ancestry_studies_enter_the_recent_window(self):
        tree = search_tree.build(self.f.ledger, self.f.base, fast="B")
        tree["root"]["ancestry"] = [
            {
                "node_id": "root:old",
                "record_id": "old",
                "config_sha256": "f" * 64,
                "studies": [
                    {
                        "study": "s-old-drop",
                        "order": -2,
                        "counted": True,
                        "decision": "drop",
                        "reward": -1.0,
                        "reflection": {
                            "observed_change": {
                                "spent_episodes": 1,
                                "invalid_attempts": 0,
                            }
                        },
                    },
                    {
                        "study": "s-old-advance",
                        "order": -1,
                        "counted": True,
                        "decision": "advance",
                        "reward": 1.0,
                        "reflection": {
                            "observed_change": {
                                "spent_episodes": 1,
                                "invalid_attempts": 0,
                            }
                        },
                    },
                ],
                "stats": {},
            }
        ]
        state = search_state.build(tree)
        self.assertEqual(state["features"]["F5"]["value"], 0.5)
        self.assertEqual(state["features"]["F3"]["value"]["mean_reward"], 0.0)

    def test_unscored_study_never_breaks_the_reward_trend(self):
        tree = search_tree.build(self.f.ledger, self.f.base, fast="B")
        tree["root"]["unmatched_studies"] = [
            {
                "study": "bad",
                "order": -1,
                "counted": True,
                "decision": "drop",
                "reward": None,
                "reflection": {"observed_change": {}},
            },
            {
                "study": "good",
                "order": 0,
                "counted": True,
                "decision": "advance",
                "reward": 1.0,
                "reflection": {"observed_change": {}},
            },
        ]
        state = search_state.build(tree)
        self.assertIsNone(state["features"]["F3"]["value"])
        tree["root"]["unmatched_studies"].append(
            {
                "study": "flat",
                "order": 1,
                "counted": True,
                "decision": "revise",
                "reward": 0.0,
                "reflection": {"observed_change": {}},
            }
        )
        state = search_state.build(tree)
        self.assertEqual(state["features"]["F3"]["value"]["mean_reward"], 0.5)

    def test_defer_ratio_ignores_budget_and_unrelated_defers(self):
        recent = [
            {
                "study": "a",
                "decision": "defer",
                "reflection": {
                    "outcome": {
                        "reason": "opposite paired quality outcomes at equal pass counts"
                    }
                },
            },
            {
                "study": "b",
                "decision": "defer",
                "reflection": {
                    "outcome": {
                        "reason": "episode budget exhausted before complete pairs"
                    }
                },
            },
        ]
        feature = search_state.defer_ratio(recent)
        self.assertEqual(feature["value"], 0.5)
        self.assertEqual(feature["basis"], ["a"])

    def test_previous_modes_feed_the_brake(self):
        self.complete()
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", cards=[self.f.card]
        )
        history = mode_control.previous_from_tree(tree)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["parent"], self.f.base)
        self.assertEqual(history[0]["decision"], "advance")
        self.assertEqual(history[0]["mode_source"], "inferred_search")
        self.assertEqual(history[0]["order_source"], "schedule_completion")
        with self.assertRaisesRegex(ValueError, "duplicate development schedule"):
            search_tree.build(
                self.f.ledger, self.f.base, fast="B", cards=[self.f.card] * 2
            )

    def test_unscored_studies_do_not_form_a_losing_streak(self):
        tree = search_tree.build(self.f.ledger, self.f.base, fast="B")
        tree["root"]["unmatched_studies"] = [
            {
                "study": name,
                "order": index,
                "counted": True,
                "decision": "drop",
                "reward": None,
                "reflection": {"observed_change": {}},
            }
            for index, name in enumerate(("a", "b", "c"))
        ]
        previous = mode_control.previous_from_tree(tree)
        self.assertEqual(previous, [])
        for study in tree["root"]["unmatched_studies"]:
            study.update(parent=self.f.base, order_source="ledger_comparison")
        previous = mode_control.previous_from_tree(tree)
        self.assertEqual([item["reward"] for item in previous], [None] * 3)
        state = search_state.build(tree)
        self.assertNotEqual(mode_control.diagnose(state, previous)["mode"], "STOP")
        # Even a caller that passes unscored rounds cannot form a losing streak.
        self.assertNotEqual(
            mode_control.diagnose(
                state, [{"parent": self.f.base, "mode": "EXPLORE", "reward": None}] * 3
            )["mode"],
            "STOP",
        )

    def test_legacy_studies_cannot_look_newer_than_scheduled_ones(self):
        tree = search_tree.build(self.f.ledger, self.f.base, fast="B")
        tree["root"]["families"][0]["classes"] = [
            {
                "class_id": "window:1:3",
                "trials": [
                    {
                        "study": "old-1",
                        "order": 0,
                        "counted": True,
                        "decision": "revise",
                        "reward": 0.0,
                        "reflection": {},
                    },
                    {
                        "study": "old-2",
                        "order": 1,
                        "counted": True,
                        "decision": "revise",
                        "reward": 0.0,
                        "reflection": {},
                    },
                    {
                        "study": "new",
                        "order": 5,
                        "counted": True,
                        "decision": "advance",
                        "reward": 1.0,
                        "reflection": {},
                    },
                ],
            }
        ]
        tree["root"]["unmatched_studies"] = []
        tree["root"]["ancestry"] = []
        for study in tree["root"]["families"][0]["classes"][0]["trials"]:
            study["parent"] = self.f.base
            study["order_source"] = (
                "schedule_completion"
                if study["study"] == "new"
                else "ledger_comparison"
            )
        previous = mode_control.previous_from_tree(tree)
        self.assertEqual(
            [item["study"] for item in previous],
            ["old-1", "old-2", "new"],
        )
        diagnosis = mode_control.diagnose({"features": {}}, previous)
        self.assertNotEqual(diagnosis["mode"], "MEASURE")
        self.assertNotEqual(diagnosis["mode"], "STOP")

    def test_mode_priority_and_brakes(self):
        def state(**values):
            return {
                "features": {key: {"value": value} for key, value in values.items()}
            }

        self.assertEqual(
            mode_control.diagnose(
                state(
                    F2=1.0, F3={"mean_reward": 1.0, "studies_since_positive": 0}, F7=0.5
                )
            )["mode"],
            "STOP",
        )
        self.assertEqual(
            mode_control.diagnose(
                state(F3={"mean_reward": 1.0, "studies_since_positive": 0}, F4=0.5)
            )["mode"],
            "MEASURE",
        )
        self.assertEqual(
            mode_control.diagnose(state(F2=0.8, F3=None))["mode"], "EXPLORE"
        )
        self.assertEqual(
            mode_control.diagnose(
                state(
                    F2=0.0,
                    F3={"mean_reward": 0.5, "studies_since_positive": 0},
                    F5=0.0,
                )
            )["mode"],
            "EXPLOIT",
        )
        braked = mode_control.diagnose(
            state(F3={"mean_reward": 0.5, "studies_since_positive": 0}, F5=0.0),
            previous=[
                {"mode": "EXPLOIT", "decision": "drop", "reward": -1},
                {"mode": "EXPLORE", "decision": "drop", "reward": -1},
            ],
        )
        self.assertEqual(braked["mode"], "MEASURE")
        self.assertTrue(braked["overrides"])
        stop_with_f7 = mode_control.diagnose(
            state(F7=0.25),
            previous=[
                {"mode": "EXPLORE", "reward": 0},
                {"mode": "EXPLORE", "reward": 0},
            ],
        )
        self.assertEqual(stop_with_f7["mode"], "STOP")
        for decision in ("revise", "advance", None):
            event = {"mode": "EXPLORE", "reward": 0, "decision": decision}
            for adaptive in (False, True):
                result = mode_control.diagnose(state(), [event] * 3, adaptive=adaptive)
                self.assertEqual(result["mode"], "EXPLORE")
        drops = [{"mode": "EXPLORE", "reward": -1, "decision": "drop"}] * 3
        self.assertIn(
            "three consecutive drops",
            mode_control.diagnose(state(), drops)["overrides"],
        )

    def test_state_cli_prints_features_and_mode(self):
        self.complete()
        output = io.StringIO()
        with redirect_stdout(output):
            loop.main(
                [
                    "--workspace",
                    str(self.f.run.workspace),
                    "state",
                    "--parent",
                    self.f.base,
                    "--fast",
                    "B",
                    "--schedule-card",
                    str(self.f.card),
                ]
            )
        result = json.loads(output.getvalue())
        self.assertEqual(result["schema"], "recipe-lab-search-state-v1")
        self.assertIn(result["mode"]["mode"], {"STOP", "MEASURE", "EXPLORE", "EXPLOIT"})
        output = io.StringIO()
        with redirect_stdout(output):
            loop.main(
                [
                    "--workspace",
                    str(self.f.run.workspace),
                    "decide",
                    "--parent",
                    self.f.base,
                    "--fast",
                    "B",
                    "--schedule-card",
                    str(self.f.card),
                ]
            )
        self.assertEqual(result["mode"], json.loads(output.getvalue())["mode"])

    def test_confirm_before_stopping_the_current_stage(self):
        event = {
            "study": "s1",
            "parent": "p",
            "mode": "EXPLOIT",
            "decision": "drop",
            "reward": -1,
            "candidate_sha256": "a" * 64,
            "cases": ["g", "t"],
            "class_id": "priority:fast:10",
            "family": "decision_priority",
        }
        second = {**event, "study": "s2", "candidate_sha256": "b" * 64}
        losses = [event, second]
        state = {"parent": "p", "features": {}}
        repeated = {**second, "mode": "MEASURE", "study": "repeat"}
        mode = mode_control.diagnose(state, losses)
        self.assertEqual(mode["mode"], "MEASURE")
        self.assertEqual(mode["measurement"]["target"]["study"], "s2")
        self.assertIsNone(mode["measurement"]["missing_evidence"])
        self.assertEqual(mode["deferrable_repeat"], "s2")
        for history in (
            [*losses, second],
            [*losses, repeated],
            [event, {**second, "cases": []}],
        ):
            self.assertNotIn("deferrable_repeat", mode_control.diagnose(state, history))
        self.assertEqual(
            mode_control.diagnose(state, [*losses, second])["mode"], "MEASURE"
        )
        pending = mode_control.diagnose(state, [*losses, second], adaptive=True)
        self.assertEqual(pending["deferrable_repeat"], "s2")
        for changed in ({"candidate_sha256": "c" * 64}, {"cases": ["other"]}):
            trial = {**repeated, **changed}
            self.assertEqual(
                mode_control.diagnose(state, [*losses, trial])["mode"], "MEASURE"
            )
        for decision, reward in (("invalid", None), ("defer", None), ("revise", 0)):
            trial = {**repeated, "decision": decision, "reward": reward}
            self.assertEqual(
                mode_control.diagnose(state, [event, trial, second])["mode"], "EXPLORE"
            )
            self.assertEqual(
                mode_control.diagnose(state, [*losses, trial])["mode"], "MEASURE"
            )
            self.assertEqual(
                mode_control.diagnose(state, [*losses, trial, repeated])["mode"], "STOP"
            )
        gained = {**repeated, "decision": "advance", "reward": 1}
        self.assertEqual(
            mode_control.diagnose(state, [*losses, gained])["mode"], "EXPLORE"
        )

        state["features"] = {"F7": {"value": 0.21}, "F4": {"value": 0.31}}
        stopped = mode_control.diagnose(state, losses)
        self.assertEqual(stopped["mode"], "STOP")
        self.assertIn("F7=", stopped["reason"])
        self.assertEqual(
            [item["mode"] for item in stopped["matched_rules"]],
            ["STOP", "MEASURE", "MEASURE"],
        )
        self.assertIsNone(stopped["measurement"])
        self.assertNotIn("deferrable_repeat", stopped)
        state["features"] = {"F7": {"value": 0.2}, "F4": {"value": 0.3}}
        self.assertEqual(mode_control.diagnose(state)["mode"], "EXPLORE")
        state["features"]["F4"]["value"] = 0.31
        self.assertNotIn("deferrable_repeat", mode_control.diagnose(state, losses))
        self.assertNotIn(
            "deferrable_repeat",
            mode_control.diagnose(state, [*losses, second], adaptive=True),
        )
        missing = mode_control.diagnose(state)["measurement"]
        self.assertIsNone(missing["target"])
        self.assertTrue(missing["missing_evidence"])
