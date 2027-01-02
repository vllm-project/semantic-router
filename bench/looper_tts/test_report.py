"""Offline report tests on the v1 synthetic manifest and linked call records."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from .fixture import fixture_records
from .plan import build_plan
from .report import build_report
from .test_contracts import EXAMPLE, run_cli
from .validation import ContractError, digest, load_json, write_json


def experiment(config):
    plan = build_plan(config, "evaluated-revision", ["plan"])
    return plan, fixture_records(plan)


def set_outcome(result, score, status="success"):
    result.update(
        score=score,
        status=status,
        budget_status="exhausted" if status == "budget_exhausted" else "within",
        error=None if status == "success" else "fixture failure",
        final_answer="fixture" if status == "success" else None,
    )


def usage(prompt, completion, total):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.config = load_json(EXAMPLE)
        self.config["models"][0]["pricing"].update(
            input_per_million=2, output_per_million=4
        )
        self.plan, self.bundle = experiment(self.config)

    def report(self, baseline="direct"):
        return build_report(self.plan, self.bundle, baseline, resamples=1000)

    def test_fixture_keeps_failures_zero_and_ungraded_distinct(self):
        self.config["dataset"]["items"] = [
            dict(self.config["dataset"]["items"][0], id=str(i)) for i in range(4)
        ]
        self.plan, self.bundle = experiment(self.config)
        for index, score in enumerate([1, 0, 1, 0]):
            set_outcome(self.bundle["results"][index], score)
        rows = self.bundle["results"][8:12]
        set_outcome(rows[0], None, "error")
        set_outcome(rows[1], None, "budget_exhausted")
        set_outcome(rows[2], None)
        set_outcome(rows[3], 1)
        original = copy.deepcopy(self.bundle)
        small = self.report()["budgets"][0]
        self.assertEqual(self.bundle, original)
        self.assertEqual(small["planned_per_arm"], 4)
        arm = small["arms"]["confidence"]
        self.assertEqual(
            arm["outcomes"],
            {"graded": 1, "ungraded": 1, "error": 1, "budget_exhausted": 1},
        )
        self.assertAlmostEqual(arm["metrics"]["quality"]["mean"], 1 / 3)
        quality = small["comparisons"]["confidence"]["metrics"]["quality"]
        self.assertEqual(quality["pairs"], 3)
        self.assertEqual(quality["mean_delta"], 0)
        self.assertEqual(quality["planned_delta_bounds"], [-0.25, 0])
        self.assertEqual(
            small["comparisons"]["confidence"]["metrics"]["full_calls"]["pairs"], 4
        )

    def test_arm_budget_item_and_seed_not_position_or_algorithm(self):
        self.config["seeds"] = [7, 9]
        self.config["arms"].append(dict(self.config["arms"][0], id="direct-alt"))
        self.config["dataset"]["items"].append(
            dict(self.config["dataset"]["items"][0], id="q2")
        )
        self.plan, self.bundle = experiment(self.config)
        cells = {c["id"]: c for c in self.plan["matrix"]}
        for row in self.bundle["results"]:
            cell = cells[row["cell_id"]]
            score = int(cell["budget_id"] == "small")
            if cell["arm_id"] == "direct":
                score = 1 - score
            if (row["item_id"], cell["seed"]) == ("q2", 9):
                score = None
            set_outcome(row, score)
        report = self.report()
        self.bundle["calls"].reverse()
        self.bundle["results"].sort(key=lambda r: r["id"])
        self.assertEqual(report, self.report())
        for group in report["budgets"]:
            delta = 1 if group["budget"]["id"] == "small" else -1
            self.assertEqual(group["planned_per_arm"], 4)
            metric = group["comparisons"]["direct-alt"]["metrics"]["quality"]
            self.assertEqual(metric["pairs"], 3)
            self.assertEqual(metric["neither"], 1)
            self.assertEqual(metric["items"], 2)
            self.assertEqual(metric["mean_delta"], delta)
            self.assertEqual(metric["delta_ci95"], [delta, delta])

    def test_cached_generation_live_error_and_retry(self):
        # The large-budget Fusion fixture has a cached generation.
        result, cached = self.bundle["results"][-1], self.bundle["calls"][-1]
        cached["usage"] = usage(100, 20, 130)
        for attempt, tokens, ms, error in [
            (1, (3, 0, 3), 5, "retry"),
            (2, (8, 1, 9), 7, None),
        ]:
            call = dict(
                cached,
                id=str(attempt),
                stage="judge",
                status="error" if error else "success",
                cache_id=None,
                attempt=attempt,
                usage=usage(*tokens),
                latency_ms=ms,
                error=error,
            )
            self.bundle["calls"].append(call)
            result["call_ids"].append(call["id"])

        summary = self.report()["budgets"][1]["arms"]["fusion"]
        self.assertEqual(summary["cached_calls"], 1)
        self.assertEqual(summary["error_calls"], 1)
        self.assertEqual(summary["outcomes"]["graded"], 1)
        metrics = summary["metrics"]
        for name, expected in {
            "full_calls": 3,
            "live_calls": 2,
            "full_total_tokens": 142,
            "live_total_tokens": 12,
            "full_prompt_tokens": 111,
            "live_completion_tokens": 1,
            "full_estimated_usd": 0.000306,
            "live_estimated_usd": 0.000026,
            "live_call_ms": 12,
        }.items():
            self.assertAlmostEqual(metrics[name]["mean"], expected, msg=name)
        self.assertIsNone(metrics["full_call_ms"]["mean"])

        cached["usage"]["prompt_tokens"] = None
        call["latency_ms"] = None
        metrics = self.report()["budgets"][1]["arms"]["fusion"]["metrics"]
        self.assertIsNone(metrics["full_estimated_usd"]["mean"])
        self.assertIsNone(metrics["live_call_ms"]["mean"])
        self.assertAlmostEqual(metrics["live_estimated_usd"]["mean"], 0.000026)
        self.assertEqual(metrics["full_total_tokens"]["mean"], 142)

    def test_no_call_exhaustion_and_cached_only(self):
        self.bundle["results"][2]["call_ids"] = []
        self.bundle["calls"].pop(2)
        small, large = self.report()["budgets"]
        for arm in (small["arms"]["confidence"], large["arms"]["fusion"]):
            for name in ("live_calls", "live_estimated_usd", "live_total_tokens"):
                self.assertEqual(arm["metrics"][name]["mean"], 0)
            self.assertIsNone(arm["metrics"]["live_call_ms"]["mean"])
        self.assertEqual(small["arms"]["confidence"]["metrics"]["quality"]["mean"], 0)
        self.assertEqual(
            large["arms"]["fusion"]["metrics"]["full_total_tokens"]["mean"], 8
        )

    def test_models_prices_and_pool_relations(self):
        models = self.config["models"]
        models.extend(
            [dict(models[0], id="alias"), dict(models[0], id="b", revision="v2")]
        )
        models[-1]["pricing"] = dict(models[0]["pricing"], input_per_million=10)
        self.config["arms"][0]["model_ids"] = ["alias"]
        self.config["arms"][1]["model_ids"] = ["b", "model-a"]
        self.config["arms"][2]["model_ids"] = ["model-a", "b"]
        self.plan, self.bundle = experiment(self.config)
        self.bundle["calls"][2]["usage"] = usage(10, 2, None)
        small = self.report()["budgets"][0]
        self.assertEqual(small["comparisons"]["fusion"]["pool_relation"], "same_model")
        comparison = small["comparisons"]["confidence"]
        self.assertEqual(comparison["pool_relation"], "different_pools")
        self.assertEqual(comparison["metrics"]["full_total_tokens"]["pairs"], 0)
        cost = comparison["metrics"]["full_estimated_usd"]
        self.assertAlmostEqual(cost["mean_delta"], 0.000108 - 0.000016)
        mixed = self.report("confidence")["budgets"][0]["comparisons"]
        self.assertEqual(mixed["remom"]["pool_relation"], "same_mixed_pool")

    def test_incremental_quality_uses_the_joint_cohort(self):
        self.config["dataset"]["items"].append(
            dict(self.config["dataset"]["items"][0], id="q2")
        )
        self.plan, self.bundle = experiment(self.config)
        # Direct scores 1 on both items. Only the first Confidence score is known.
        set_outcome(self.bundle["results"][4], 0.5)
        set_outcome(self.bundle["results"][5], None)
        self.bundle["calls"][4].update(usage=usage(8, 500, 508), latency_ms=2001)
        self.bundle["calls"][5].update(usage=usage(8, 1000, 1008), latency_ms=1)
        comparison = self.report()["budgets"][0]["comparisons"]["confidence"]
        self.assertEqual(comparison["metrics"]["full_completion_tokens"]["pairs"], 2)
        incremental = comparison["incremental"]
        for unit, expected in {
            "thousand_completion_tokens": -1,
            "estimated_usd": -250,
            "call_second": -0.25,
        }.items():
            self.assertEqual(incremental[unit]["pairs"], 1)
            self.assertAlmostEqual(incremental[unit]["quality_per_unit"], expected)
        # A reduction or no increase in consumption has no per-extra-unit rate.
        self.bundle["calls"][4].update(usage=usage(0, 0, 0), latency_ms=None)
        incremental = self.report()["budgets"][0]["comparisons"]["confidence"][
            "incremental"
        ]
        self.assertEqual(incremental["call_second"]["pairs"], 0)
        for rate in incremental.values():
            self.assertIsNone(rate["quality_per_unit"])

    def test_missing_cached_price_does_not_hide_live_expense(self):
        judge = copy.deepcopy(self.config["models"][0])
        judge["id"] = "judge"
        self.config["models"].append(judge)
        self.config["models"][0]["pricing"]["output_per_million"] = None
        fusion = self.config["arms"][-1]
        fusion["parameters"]["judge_model_id"] = "judge"
        fusion["model_ids"].append("judge")
        self.plan, self.bundle = experiment(self.config)
        cached = self.bundle["calls"][-1]
        cached["usage"] = usage(30, 2, 32)
        self.bundle["calls"].append(
            dict(
                cached,
                id="judge-call",
                stage="judge",
                model_id="judge",
                status="success",
                cache_id=None,
                latency_ms=0,
                usage=usage(4, 3, 11),
            )
        )
        self.bundle["results"][-1]["call_ids"].append("judge-call")
        metrics = self.report()["budgets"][1]["arms"]["fusion"]["metrics"]
        self.assertIsNone(metrics["full_estimated_usd"]["mean"])
        self.assertEqual(metrics["full_total_tokens"]["mean"], 43)
        self.assertEqual(metrics["live_estimated_usd"]["mean"], 0.000020)
        self.assertEqual(metrics["live_call_ms"]["mean"], 0)

    def test_equal_decimal_spend_cancels_before_division_and_resampling(self):
        self.config["seeds"] = [1, 2]
        self.config["models"][0]["pricing"]["input_per_million"] = 1
        self.config["dataset"]["items"].append(
            dict(self.config["dataset"]["items"][0], id="q2")
        )
        self.plan, self.bundle = experiment(self.config)
        cells = {c["id"]: c for c in self.plan["matrix"]}
        calls = {c["id"]: c for c in self.bundle["calls"]}
        for result in self.bundle["results"]:
            cell = cells[result["cell_id"]]
            baseline = cell["arm_id"] == "direct"
            # Each item contributes 2 + 2 vs 1 + 3 microdollars across seeds.
            count = 2 if baseline else 2 * cell["seed"] - 1
            set_outcome(result, 0 if baseline else 0.5)
            call = calls[result["call_ids"][0]]
            call.update(
                status="success",
                error=None,
                cache_id=None,
                usage=usage(count, 0, count),
                latency_ms=count / 10,
            )
        comparison = self.report()["budgets"][0]["comparisons"]["confidence"]
        for name in ("full_estimated_usd", "full_call_ms"):
            metric = comparison["metrics"][name]
            self.assertEqual(metric["mean_delta"], 0)
            self.assertEqual(metric["delta_ci95"], [0, 0])
        for name in ("estimated_usd", "call_second"):
            self.assertIsNone(comparison["incremental"][name]["quality_per_unit"])

    def test_tiny_positive_cost_increment_is_not_rounded_to_zero(self):
        self.config["models"][0]["pricing"]["input_per_million"] = 1e-16
        self.plan, self.bundle = experiment(self.config)
        self.bundle["calls"][2]["usage"] = usage(9, 0, 9)
        comparison = self.report()["budgets"][0]["comparisons"]["confidence"]
        self.assertEqual(
            comparison["metrics"]["full_estimated_usd"]["mean_delta"], 1e-22
        )
        self.assertEqual(
            comparison["incremental"]["estimated_usd"]["quality_per_unit"], -1e22
        )

    def test_cost_and_latency_deltas_and_percentiles(self):
        self.config["dataset"]["items"].append(
            dict(self.config["dataset"]["items"][0], id="q2")
        )
        self.plan, self.bundle = experiment(self.config)
        for index, ms in enumerate([0, 10, 2, 3, 4, 8]):
            call = self.bundle["calls"][index]
            call.update(latency_ms=ms, usage=usage(ms, 0, ms))
        small = self.report()["budgets"][0]
        latency = small["arms"]["confidence"]["metrics"]["full_call_ms"]
        self.assertEqual(latency["p50"], 6)
        self.assertAlmostEqual(latency["p95"], 7.8)
        self.assertEqual(latency["maximum"], 8)
        metrics = small["comparisons"]["confidence"]["metrics"]
        self.assertEqual(metrics["full_call_ms"]["delta_ci95"], [-2, 4])
        self.assertEqual(metrics["full_call_ms"]["mean_delta"], 1)
        self.assertEqual(metrics["full_total_tokens"]["delta_ci95"], [-2, 4])
        lo, hi = metrics["full_estimated_usd"]["delta_ci95"]
        self.assertAlmostEqual(lo, -0.000004)
        self.assertAlmostEqual(hi, 0.000008)

    def test_validates_before_comparing(self):
        for options in (
            {"seed": True},
            {"seed": -1},
            {"resamples": 999},
            {"resamples": 1000.5},
        ):
            with self.subTest(options=options), self.assertRaises(ContractError):
                build_report(self.plan, self.bundle, "direct", **options)
        with self.assertRaisesRegex(ContractError, "baseline"):
            self.report("absent")
        for mutation in (
            lambda p, b: p["matrix"][0].update(seed=42),
            lambda p, b: b["results"].pop(),
            lambda p, b: b["calls"][0].update(stage="verify"),
            lambda p, b: b.update(experiment_id=digest("wrong")),
            lambda p, b: b.update(evidence_kind="benchmark"),
        ):
            plan, bundle = experiment(self.config)
            mutation(plan, bundle)
            with self.subTest(mutation=mutation), self.assertRaises(ContractError):
                build_report(plan, bundle, "direct")

    def test_cli_artifact_provenance_unknowns_and_no_overwrite(self):
        plan, bundle = experiment(load_json(EXAMPLE))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            records = root / "records.json"
            output = root / "reports"
            write_json(manifest, plan)
            write_json(records, bundle)

            def run():
                return run_cli(
                    "report",
                    "--manifest",
                    str(manifest),
                    "--records",
                    str(records),
                    "--baseline",
                    "direct",
                    "--output",
                    str(output),
                    "--seed",
                    "37",
                    "--resamples",
                    "2000",
                )

            completed = run()
            self.assertEqual(completed.returncode, 0, completed.stderr)
            path = output / "report.json"
            self.assertEqual(json.loads(completed.stdout)["report"], str(path))
            report = load_json(path)
            self.assertEqual(report["experiment_id"], plan["experiment_id"])
            self.assertEqual(report["evidence_kind"], "synthetic")
            self.assertEqual(report["method"]["seed"], 37)
            self.assertEqual(report["method"]["resamples"], 2000)
            metrics = report["budgets"][0]["arms"]["direct"]["metrics"]
            self.assertIsNone(metrics["full_estimated_usd"]["mean"])
            self.assertEqual(metrics["full_completion_tokens"]["mean"], 0)
            for text in ("Synthetic fixture:", "fixture://", "synthetic answer"):
                self.assertNotIn(text, path.read_text(encoding="utf-8"))
            second = run()
            self.assertEqual(second.returncode, 2)
            self.assertIn("refusing to overwrite", second.stderr)
            records.write_text('{"x":1,"x":2}', encoding="utf-8")
            invalid = run()
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("duplicate JSON key", invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)
            self.assertEqual(report, load_json(path))
