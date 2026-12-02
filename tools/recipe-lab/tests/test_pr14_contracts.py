import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import schedule
from recipe_lab.evidence.schedule import _v3_checks, decision
from recipe_lab.search import casebook_store, memory, mode_control, qualification


def v3_card(mode="EXPLORE", **overrides):
    card = {
        "schema": "recipe-lab-schedule-v3",
        "mode": mode,
        "tree_node": {
            "class_id": "semantic:depth:0.9",
            "family": "semantic",
            "tree_sha256": "a" * 64,
        },
        "allocator_receipt": {"schema": "recipe-lab-allocator-receipt-v1"},
        "prediction_detail": {
            "expected_change": "fewer deep calls",
            "mechanism": "threshold moves up",
            "success": "strict pass stays flat and time falls",
        },
    }
    card.update(overrides)
    return card


class CardV3Test(unittest.TestCase):
    def test_valid_explore_card(self):
        _v3_checks(v3_card())

    def test_mode_is_required_and_stop_is_not_schedulable(self):
        with self.assertRaises(ValueError):
            _v3_checks(v3_card(mode="STOP"))

    def test_tree_node_digest_is_required(self):
        card = v3_card()
        card["tree_node"] = dict(card["tree_node"], tree_sha256="short")
        with self.assertRaises(ValueError):
            _v3_checks(card)

    def test_measure_card_needs_measurement(self):
        with self.assertRaises(ValueError):
            _v3_checks(v3_card(mode="MEASURE"))
        _v3_checks(
            v3_card(mode="MEASURE", measurement={"cases": ["guard-task"]})
        )

    def test_fallback_and_mde_are_validated(self):
        with self.assertRaises(ValueError):
            _v3_checks(v3_card(fallback={"action": "drop"}))
        with self.assertRaises(ValueError):
            _v3_checks(v3_card(mde_seconds=0))


class CardV3ProtocolTest(unittest.TestCase):
    def test_protocol_accepts_v3_and_uses_the_plan_validator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            signature = root / "signature.json"
            signature.write_text(json.dumps({"plan": "ok"}), encoding="utf-8")
            card = v3_card(
                study="pilot",
                based_on="rec",
                signature=signature.name,
                signature_sha256=digest(signature.read_bytes()),
                candidate="candidate.yaml",
                space="space.yaml",
                budget_episodes=4,
                repeats=1,
                hypotheses=["a", "b"],
                prediction="p",
                decisions={"advance": "a", "revise": "r", "drop": "d"},
            )
            path = root / "card.json"
            path.write_text(json.dumps(card), encoding="utf-8")
            with patch.object(
                schedule,
                "validated_plan",
                return_value=({"by_task": {}}, {"record_id": "rec"}),
            ) as validator:
                parsed, _, _, _ = schedule._protocol(None, path)
            self.assertEqual(parsed["schema"], "recipe-lab-schedule-v3")
            validator.assert_called_once()


class DecisionNoiseTest(unittest.TestCase):
    def card(self, mde=2.0):
        return {
            "budget_episodes": 4,
            "repeats": 1,
            "target_task": "task",
            "guard_task": "guard",
            "decisions": {"advance": "a", "revise": "r", "drop": "d"},
            "mde_seconds": mde,
        }

    def report(self):
        return {
            "by_task": {"task": {"changed": 1}},
            "base_config_sha256": "a" * 64,
            "candidate_sha256": "b" * 64,
        }

    def history(self, task_seconds):
        return [
            {
                "task": "guard",
                "repeat": 1,
                "role": "baseline",
                "valid": True,
                "strict": True,
                "seconds": 10.0,
            },
            {
                "task": "guard",
                "repeat": 1,
                "role": "candidate",
                "valid": True,
                "strict": True,
                "seconds": 10.0,
            },
            {
                "task": "task",
                "repeat": 1,
                "role": "baseline",
                "valid": True,
                "strict": True,
                "seconds": 10.0,
            },
            {
                "task": "task",
                "repeat": 1,
                "role": "candidate",
                "valid": True,
                "strict": True,
                "seconds": task_seconds,
            },
        ]

    def test_small_gain_is_within_noise(self):
        plan = decision(self.card(), self.report(), self.history(9.0))
        self.assertEqual(plan["status"], "revise")
        self.assertTrue(plan["within_noise"])
        self.assertEqual(plan["reason"], "paired difference within MDE")

    def test_gain_outside_noise_advances(self):
        plan = decision(self.card(), self.report(), self.history(6.0))
        self.assertEqual(plan["status"], "advance")
        self.assertNotIn("within_noise", plan)


class QualificationTest(unittest.TestCase):
    def record(self, **overrides):
        record = {
            "schema": qualification.SCHEMA,
            "space_sha256": "a" * 64,
            "parent_config_sha256": "b" * 64,
            "family": "semantic",
            "exposure_requests": 31,
            "classes": 4,
            "headroom": {
                "status": "positive",
                "outcome_delta": 0.08,
                "method": "paired-pilot",
                "tasks": ["guard", "target"],
                "episodes": 2,
            },
            "capability": {"status": "pass", "reasons": []},
        }
        record.update(overrides)
        return record

    def test_positive_qualified_space(self):
        self.assertTrue(qualification.status(self.record())["qualified"])

    def test_zero_and_unknown_headroom_are_excluded(self):
        zero = self.record(
            headroom={
                "status": "zero",
                "outcome_delta": 0,
                "method": "paired-pilot",
                "tasks": ["guard"],
                "episodes": 1,
            }
        )
        self.assertEqual(
            qualification.status(zero)["reasons"], ["headroom_zero"]
        )
        unknown = self.record(
            headroom={
                "status": "unknown",
                "outcome_delta": None,
                "method": "none",
                "tasks": [],
                "episodes": 0,
            }
        )
        self.assertIn("headroom_unknown", qualification.status(unknown)["reasons"])

    def test_exposure_classes_and_capability_gate(self):
        self.assertIn(
            "no_exposure",
            qualification.status(self.record(exposure_requests=0))["reasons"],
        )
        self.assertIn(
            "fewer_than_two_classes",
            qualification.status(self.record(classes=1))["reasons"],
        )
        failed = self.record(
            capability={"status": "fail", "reasons": ["context limit"]}
        )
        self.assertIn("capability_failed", qualification.status(failed)["reasons"])

    def test_positive_headroom_needs_a_delta(self):
        bad = self.record(
            headroom={
                "status": "positive",
                "outcome_delta": 0,
                "method": "paired-pilot",
                "tasks": ["guard"],
                "episodes": 1,
            }
        )
        with self.assertRaises(ValueError):
            qualification.validate(bad)

    def test_partition_keeps_reasons(self):
        good = self.record()
        bad = self.record(exposure_requests=0)
        qualified, excluded = qualification.partition([good, bad])
        self.assertEqual(len(qualified), 1)
        self.assertEqual(excluded[0]["reasons"], ["no_exposure"])

    def test_parent_config_is_required_and_must_match(self):
        missing = self.record()
        del missing["parent_config_sha256"]
        with self.assertRaises(ValueError):
            qualification.validate(missing)
        changed = qualification.status(
            self.record(), expected_parent="c" * 64
        )
        self.assertIn("parent_changed", changed["reasons"])
        self.assertFalse(changed["qualified"])
        same = qualification.status(self.record(), expected_parent="b" * 64)
        self.assertTrue(same["qualified"])


class CasebookStoreTest(unittest.TestCase):
    def card(self, **overrides):
        card = {
            "id": "study:s",
            "title": "s drop on semantic",
            "tags": ["semantic", "guard_regression"],
            "applies_when": "family=semantic; parent=" + "b" * 64,
            "verify": "repeat the guard task",
            "card_sha256": "a" * 64,
            "outcome": {"decision": "drop"},
            "rules_out": ["not capacity"],
            "reopen_if": "guard changes",
        }
        card.update(overrides)
        return card

    def test_export_dry_run_then_apply(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "casebook.jsonl").write_text(
                json.dumps(self.card()) + "\n", encoding="utf-8"
            )
            cases = root / "cases.json"
            cases.write_text("[]\n", encoding="utf-8")
            exported = casebook_store.export(root, root / "out.jsonl")
            self.assertEqual(exported["cards"], 1)
            dry = casebook_store.merge(
                root / "out.jsonl", cases, apply=False
            )
            self.assertFalse(dry["applied"])
            self.assertEqual(dry["added"], ["study:s"])
            self.assertEqual(json.loads(cases.read_text(encoding="utf-8")), [])
            with self.assertRaises(ValueError):
                casebook_store.merge(root / "out.jsonl", cases, apply=True)
            applied = casebook_store.merge(
                root / "out.jsonl",
                cases,
                apply=True,
                expect_sha256=digest(cases.read_bytes()),
            )
            self.assertTrue(applied["applied"])
            self.assertEqual(len(json.loads(cases.read_text(encoding="utf-8"))), 1)
            with self.assertRaises(ValueError):
                casebook_store.merge(
                    root / "out.jsonl",
                    cases,
                    apply=False,
                )
            (root / "casebook.jsonl").write_text(
                json.dumps(self.card(rules_out=None, reopen_if=None)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                casebook_store.export(root, root / "bad.jsonl")


    def summary(self, **overrides):
        summary = {
            "schema": "recipe-lab-decision-summary-v1",
            "study": "s",
            "split": "dev",
            "complete": True,
            "decision": "drop",
            "reason": "the guard regressed",
            "explanation_class": "guard_regression",
            "hypotheses": ["h1", "h2"],
            "prediction": "fewer deep calls",
            "parent_config_sha256": "b" * 64,
            "guard_task": "guard",
            "target_task": "target",
            "card_sha256": "a" * 64,
            "action": {"action": "semantic_cutoff", "signal": "depth"},
            "rules_out": ["not a capacity issue"],
            "reopen_if": "guard changes",
            "tree_node": {
                "class_id": "semantic:depth:0.9",
                "family": "semantic",
                "tree_sha256": "c" * 64,
            },
        }
        summary.update(overrides)
        return summary

    def test_decision_summary_writeback_dedupes_and_skips_bare_drop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            card = casebook_store.record(root, self.summary())
            self.assertEqual(card["explanation_class"], "guard_regression")
            self.assertEqual(card["rules_out"], ["not a capacity issue"])
            self.assertIn("class=semantic:depth:0.9", card["applies_when"])
            written = (root / "casebook.jsonl").read_bytes()
            self.assertIsNone(casebook_store.record(root, self.summary()))
            self.assertEqual((root / "casebook.jsonl").read_bytes(), written)
            self.assertIsNone(casebook_store.record(root, self.summary(complete=False)))
            self.assertIsNone(
                casebook_store.record(root, self.summary(explanation_class=None))
            )
            self.assertIsNone(
                casebook_store.record(root, self.summary(rules_out=None))
            )
            self.assertIsNone(
                casebook_store.record(
                    root, self.summary(rules_out=None, reopen_if=None)
                )
            )
            self.assertEqual((root / "casebook.jsonl").read_bytes(), written)
            self.assertEqual(casebook_store.export(root, root / "out.jsonl")["cards"], 1)

    def test_cli_export_and_merge(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "casebook.jsonl").write_text(
                json.dumps(self.card()) + "\n", encoding="utf-8"
            )
            output = root / "exported.jsonl"
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                loop.main(
                    [
                        "--workspace",
                        str(root),
                        "casebook-export",
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(json.loads(stream.getvalue())["cards"], 1)
            cases = root / "cases.json"
            cases.write_text("[]\n", encoding="utf-8")
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                loop.main(
                    [
                        "--workspace",
                        str(root),
                        "casebook-merge",
                        "--input",
                        str(output),
                        "--cases",
                        str(cases),
                        "--apply",
                        "--expect-sha256",
                        digest(cases.read_bytes()),
                    ]
                )
            self.assertTrue(json.loads(stream.getvalue())["applied"])
            self.assertEqual(len(json.loads(cases.read_text(encoding="utf-8"))), 1)


class ModeHistoryTest(unittest.TestCase):
    def test_revise_is_not_a_full_rejection(self):
        tree = {
            "root": {
                "families": [
                    {
                        "classes": [
                            {
                                "trials": [
                                    {
                                        "study": "revise",
                                        "decision": "revise",
                                        "counted": True,
                                        "reward": 0,
                                        "order": 1,
                                    },
                                    {
                                        "study": "drop",
                                        "decision": "drop",
                                        "counted": True,
                                        "reward": -1,
                                        "order": 2,
                                    },
                                ]
                            }
                        ]
                    }
                ],
                "unmatched_studies": [],
                "ancestry": [],
            }
        }
        self.assertEqual(
            mode_control.previous_from_tree(tree),
            [{"mode": "EXPLORE", "reward": -1}],
        )


class CaseCardTest(unittest.TestCase):
    def test_dynamic_card_carries_scope_and_retest(self):
        study = {
            "study": "s",
            "decision": "drop",
            "family": "semantic",
            "class_id": "semantic:depth:0.9",
            "card_sha256": "a" * 64,
            "counted": True,
            "reward": -1,
            "order": 1,
            "reflection": {
                "explanation_class": "guard_regression",
                "hypotheses": ["h1", "h2"],
                "predicted_change": "fewer deep calls",
                "rules_out": ["not a capacity issue"],
                "reopen_if": "guard changes",
            },
        }
        tree = {
            "root": {
                "families": [{"classes": [{"trials": [study]}]}],
                "unmatched_studies": [],
                "ancestry": [],
                "config_sha256": "b" * 64,
            }
        }
        card = memory.case_cards(tree)[0]
        self.assertEqual(card["hypotheses"], ["h1", "h2"])
        self.assertIn("parent=" + "b" * 64, card["applies_when"])
        self.assertEqual(card["verify"], "guard changes")
        self.assertEqual(card["card_sha256"], "a" * 64)


if __name__ == "__main__":
    unittest.main()
