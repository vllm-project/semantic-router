from __future__ import annotations

import contextlib
import io
import itertools
import json
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

import numpy as np

# Direct unittest discovery also runs this file without installing the package.
# ruff: noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT))

from src.training.model_selection.policy_eval.policy_eval import (
    SOLVED,
    Table,
    auroc,
    cross_validated_gain,
    evaluate,
    frontier,
    judge_auroc,
    main,
    oracle_frontier,
    points,
    read_scores,
    static_mix,
    stream_gain,
)
from src.training.model_selection.policy_eval.prepare_terminal_bench import (
    STRONG,
    build_rows,
)


def row(rid, task, **attempts):
    return {
        "id": rid,
        "task": task,
        "attempts": {m: {"ok": ok, "cost": cost} for m, (ok, cost) in attempts.items()},
    }


class StaticMixTest(unittest.TestCase):
    def test_hull_skips_a_dominated_model_and_interpolates(self):
        # mid lies below the line from cheap to strong, so random mixing of the
        # two ends beats always running mid at mid's own cost.
        rows = [row("r", "t", cheap=(0.5, 0.1), mid=(0.55, 0.2), strong=(0.9, 0.5))]
        table = Table(rows, "cheap", "strong", baselines=["mid"])
        self.assertAlmostEqual(static_mix(table, 0.2), 0.6)
        self.assertEqual(static_mix(table, 0.05), 0.0)
        self.assertAlmostEqual(static_mix(table, 1.0), 0.9)


class PolicyCostTest(unittest.TestCase):
    def setUp(self):
        # The cheap model solves tasks 0 and 2, and the score ranks the failures first.
        self.rows = [
            row(f"r{i}", f"t{i}", cheap=(ok, 0.1), strong=(1.0, 1.0))
            for i, ok in enumerate([1.0, 0.0, 1.0, 0.0])
        ]
        self.scores = {"r0": 0.1, "r1": 0.9, "r2": 0.2, "r3": 0.8}

    def test_escalation_pays_for_both_attempts(self):
        pts = points(
            Table(self.rows, "cheap", "strong", scores=self.scores), "escalate"
        )
        self.assertEqual(frontier(pts, 0.601), 1.0)
        self.assertEqual(frontier(pts, 0.599), 0.75)
        self.assertEqual(frontier(pts, 0.349), 0.5)
        self.assertEqual(frontier(pts, 0.05), 0.0)

    def test_boundary_pays_for_one_attempt(self):
        boundary = {f"t{i}": s for i, s in enumerate(self.scores.values())}
        pts = points(Table(self.rows, "cheap", "strong", boundary=boundary), "boundary")
        self.assertEqual(frontier(pts, 0.551), 1.0)

    def test_cli_writes_the_same_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, scores, out = (
                Path(tmp) / name
                for name in ("rows.jsonl", "scores.jsonl", "report.json")
            )
            rows.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
            scores.write_text(
                "".join(
                    json.dumps({"id": k, "score": v}) + "\n"
                    for k, v in self.scores.items()
                )
            )
            args = [
                "--rows",
                str(rows),
                "--cheap",
                "cheap",
                "--strong",
                "strong",
                "--scores",
                str(scores),
                "--budgets",
                "0.601",
                "--folds",
                "2",
                "--bootstrap",
                "10",
                "--json",
                str(out),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                main(args)
            report = json.loads(out.read_text())
        self.assertEqual(report["policies"]["escalate"]["resolved_at_budget"], [1.0])
        self.assertEqual(report["score_auroc"]["overall"], 1.0)


class OracleTest(unittest.TestCase):
    def test_oracle_takes_the_rescue_that_fits_the_budget(self):
        # Escalating only t2 fits $0.05 and reaches 0.75. Escalating both rescues
        # does not fit, which left the old oracle at the cheap model's 0.5.
        rows = [
            row(f"r{i}", f"t{i}", cheap=(ok, 0.01), strong=(1.0, cost))
            for i, (ok, cost) in enumerate([(1, 0.5), (1, 0.5), (0, 0.12), (0, 0.5)])
        ]
        scores = {"r0": 0.1, "r1": 0.2, "r2": 0.9, "r3": 0.3}
        table = Table(rows, "cheap", "strong", scores=scores)
        self.assertEqual(frontier(points(table, "escalate"), 0.05), 0.75)
        self.assertGreaterEqual(oracle_frontier(table, 0.05), 0.75)
        # t2 on the strong model alone costs 0.12 instead of 0.13.
        self.assertEqual(oracle_frontier(table, 0.0375), 0.75)
        self.assertEqual(oracle_frontier(table, 0.0099), 0.0)

    def test_oracle_bounds_every_choice_of_model_per_task(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            n = int(rng.integers(1, 7))
            rows = [
                row(
                    f"r{i}",
                    f"t{i}",
                    cheap=(float(rng.choice([0.0, 1.0, rng.random()])), rng.random()),
                    strong=(float(rng.choice([0.0, 1.0, rng.random()])), rng.random()),
                )
                for i in range(n)
            ]
            table = Table(rows, "cheap", "strong")
            picks = [
                (
                    np.where(pick, table.cost["strong"], table.cost["cheap"]).mean(),
                    np.where(pick, table.ok["strong"], table.ok["cheap"]).mean(),
                )
                for pick in itertools.product([False, True], repeat=n)
            ]
            for budget in np.linspace(0, 1.2, 13):
                best = max([y for x, y in picks if x <= budget] + [0.0])
                self.assertGreaterEqual(oracle_frontier(table, budget), best - 1e-12)


class AurocReportTest(unittest.TestCase):
    def test_cli_reports_an_undefined_auroc_when_the_cheap_model_never_fails(self):
        rows = [
            row(f"r{i}", f"t{i}", cheap=(1.0, 0.1), strong=(1.0, 1.0)) for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            paths = {
                n: Path(tmp) / n for n in ("rows.jsonl", "scores.jsonl", "out.json")
            }
            paths["rows.jsonl"].write_text("".join(json.dumps(r) + "\n" for r in rows))
            paths["scores.jsonl"].write_text(
                "".join(json.dumps({"id": r["id"], "score": 0.5}) + "\n" for r in rows)
            )
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                main(
                    [
                        "--rows",
                        str(paths["rows.jsonl"]),
                        "--cheap",
                        "cheap",
                        "--strong",
                        "strong",
                        "--scores",
                        str(paths["scores.jsonl"]),
                        "--folds",
                        "2",
                        "--bootstrap",
                        "10",
                        "--json",
                        str(paths["out.json"]),
                    ]
                )
            report = json.loads(paths["out.json"].read_text())
        self.assertIsNone(report["score_auroc"]["overall"])
        self.assertIn("overall n/a", printed.getvalue())


class ThresholdSelectionTest(unittest.TestCase):
    def test_cross_validation_requires_at_least_two_folds(self):
        rows = [row(t, t, cheap=(0, 0.01), strong=(1, 0.20)) for t in ("x", "y")]
        table = Table(rows, "cheap", "strong", scores={"x": 0.1, "y": 0.9})
        for folds in (-1, 0, 1):
            with self.subTest(folds=folds), self.assertRaisesRegex(
                ValueError, "at least two folds"
            ):
                cross_validated_gain(table, "escalate", 1.0, folds=folds)

    def test_default_five_folds_work_with_two_tasks(self):
        rows = [row(t, t, cheap=(0, 0.01), strong=(1, 0.20)) for t in ("x", "y")]
        table = Table(rows, "cheap", "strong", scores={"x": 0.1, "y": 0.9})
        report = evaluate(table, bootstrap=10)
        gain = report["policies"]["escalate"]["cv_gain"]["1.0"]
        self.assertAlmostEqual(gain["mean"], -0.01)
        np.testing.assert_allclose(gain["interval_95"], [-0.01, -0.01])

    def test_multiple_attempts_of_one_task_cannot_fill_two_folds(self):
        rows = [
            row("a", "x", cheap=(0, 0.01), strong=(1, 0.20)),
            row("b", "x", cheap=(0, 0.01), strong=(1, 0.20)),
            row("c", "y", cheap=(1, 0.01)),  # Missing the strong model.
        ]
        table = Table(rows, "cheap", "strong", scores={"a": 0.1, "b": 0.9, "c": 0.5})
        with self.assertRaisesRegex(ValueError, "at least two distinct tasks"):
            evaluate(table, bootstrap=10)

    def test_single_task_can_be_reported_without_scores(self):
        rows = [row("a", "t", cheap=(0, 0.01), strong=(1, 0.20))]
        report = evaluate(Table(rows, "cheap", "strong"), bootstrap=10)
        self.assertEqual(set(report["policies"]), {"oracle"})

    def test_cross_validation_chooses_thresholds_out_of_fold(self):
        # Folds are tasks[i::2]: t0 and t2, then t1 and t3, each task with two attempts.
        # Every score is 0.9. Escalating pays in the second fold and loses in the
        # first, so a threshold learned on one fold is wrong for the other. A
        # threshold chosen with the held-out rows, or folds that split a task's
        # attempts, would never lose this much.
        rows = []
        for i, ok in enumerate([1.0, 0.0, 1.0, 0.0]):
            rows += [
                row(f"r{i}{k}", f"t{i}", cheap=(ok, 0.1), strong=(1.0, 0.5))
                for k in range(2)
            ]
        scores = {r["id"]: 0.9 for r in rows}
        gain = cross_validated_gain(
            Table(rows, "cheap", "strong", scores=scores), "escalate", 2.0, folds=2
        )
        self.assertAlmostEqual(gain.mean(), -1.05)

    def test_stream_threshold_comes_from_the_first_tasks_only(self):
        # Escalation helps on a* (the cheap attempt fails) and hurts on b*. Over
        # every order of four tasks, a threshold set from the first two gains 0 on
        # the remaining two on average, and a threshold set from all four would
        # gain about +0.083.
        rows = [
            row(t, t, cheap=(ok, 0.1), strong=(1.0, 0.5))
            for t, ok in [("a1", 0.0), ("a2", 0.0), ("b1", 1.0), ("b2", 1.0)]
        ]
        scores = {"a1": 0.9, "a2": 0.9, "b1": 0.1, "b2": 0.1}
        table = Table(rows, "cheap", "strong", scores=scores)
        self.assertAlmostEqual(
            stream_gain(table, "escalate", 2.0, 2, draws=3000), 0.0, delta=0.02
        )
        self.assertIsNone(stream_gain(table, "escalate", 2.0, 4))


def pairwise_auroc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    diff = positive[:, None] - negative[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


class AurocTest(unittest.TestCase):
    def test_matches_the_pairwise_definition_on_ties_and_adjacent_scores(self):
        cases = [
            ([0.5, 0.5, 0.9], [0.5, 0.7]),
            ([0.1, 0.2, 0.2, 0.2, 0.3], [0.2]),
            (
                [np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0)],
                [0.5],
            ),
            ([0.2] * 4, [0.2] * 3),
            ([], [0.3, 0.4]),
            ([0.3], []),
        ]
        for positive, negative in cases:
            with self.subTest(positive=positive, negative=negative):
                pos, neg = np.array(positive, dtype=float), np.array(
                    negative, dtype=float
                )
                expected = pairwise_auroc(pos, neg)
                got = auroc(pos, neg)
                if expected is None:
                    self.assertIsNone(got)
                else:
                    self.assertAlmostEqual(got, expected)

    def test_within_task_ignores_what_only_tells_tasks_apart(self):
        # The score only says task H is harder than task E.
        rows, scores = [], {}
        for task, score, outcomes in (
            ("E", 0.2, [1.0, 1.0, 0.0]),
            ("H", 0.8, [0.0, 0.0, 1.0]),
        ):
            for k, ok in enumerate(outcomes):
                rows.append(row(f"{task}{k}", task, cheap=(ok, 0.1), strong=(1.0, 1.0)))
                scores[f"{task}{k}"] = score
        overall, within, pairs = judge_auroc(
            Table(rows, "cheap", "strong", scores=scores)
        )
        self.assertAlmostEqual(overall, 6 / 9)
        self.assertEqual(within, 0.5)
        self.assertEqual(pairs, 4)

    def test_within_task_pools_interleaved_tasks_by_pair_count(self):
        # A has 2 failed and 1 solved attempt; B has 1 failed and 3 solved;
        # C has only solved and D only failed attempts, so neither has pairs.
        records = [
            ("A0", "A", 0.0, 0.2),
            ("B0", "B", 0.0, 0.8),
            ("A1", "A", 0.0, 0.9),
            ("C0", "C", 1.0, 0.1),
            ("B1", "B", 1.0, 0.3),
            ("A2", "A", 1.0, 0.5),
            ("D0", "D", 0.0, 0.7),
            ("B2", "B", 1.0, 0.4),
            ("C1", "C", 1.0, 0.6),
            ("B3", "B", 1.0, 0.8),
        ]
        rows, scores = [], {}
        for rid, task, ok, score in records:
            rows.append(row(rid, task, cheap=(ok, 0.1), strong=(1.0, 1.0)))
            scores[rid] = score
        table = Table(rows, "cheap", "strong", scores=scores)
        overall, within, pairs = judge_auroc(table)

        fail = table.ok["cheap"] < SOLVED
        self.assertAlmostEqual(
            overall, pairwise_auroc(table.score[fail], table.score[~fail])
        )
        expected_credit = expected_pairs = 0
        for task in ("A", "B", "C", "D"):
            mask = table.task == task
            pos, neg = table.score[mask & fail], table.score[mask & ~fail]
            if len(pos) and len(neg):
                expected_credit += pairwise_auroc(pos, neg) * len(pos) * len(neg)
                expected_pairs += len(pos) * len(neg)
        self.assertAlmostEqual(within, expected_credit / expected_pairs)
        self.assertEqual(pairs, expected_pairs)
        self.assertEqual(pairs, 5)

    def test_within_task_is_none_when_no_task_has_both_classes(self):
        rows = [
            row("a0", "A", cheap=(0.0, 0.1), strong=(1.0, 1.0)),
            row("a1", "A", cheap=(0.0, 0.1), strong=(1.0, 1.0)),
            row("b0", "B", cheap=(1.0, 0.1), strong=(1.0, 1.0)),
        ]
        overall, within, pairs = judge_auroc(
            Table(rows, "cheap", "strong", scores={"a0": 0.9, "a1": 0.8, "b0": 0.1})
        )
        self.assertAlmostEqual(overall, 1.0)
        self.assertIsNone(within)
        self.assertEqual(pairs, 0)

    def test_preserves_non_finite_score_credit(self):
        cases = [
            ([np.inf], [np.inf], 0.0),
            ([-np.inf], [-np.inf], 0.0),
            ([np.nan], [0.0], 0.0),
            ([np.nan], [np.inf], 0.0),
            ([np.nan], [-np.inf], 0.0),
            ([0.0], [np.nan], 0.0),
            ([np.nan], [np.nan], 0.0),
            ([0.0], [np.inf], 0.0),
            ([-np.inf], [0.0], 0.0),
            ([np.inf], [0.0], 1.0),
            ([np.inf], [-np.inf], 1.0),
            ([0.0], [-np.inf], 1.0),
            ([0.2, np.inf], [0.1, 0.3], 0.75),
        ]
        for positive, negative, expected in cases:
            with self.subTest(positive=positive, negative=negative):
                got = auroc(
                    np.array(positive, dtype=float), np.array(negative, dtype=float)
                )
                self.assertEqual(got, expected)

    def test_non_finite_scores_keep_previous_overall_and_within_task_auroc(self):
        records = [
            ("A0", "A", 0.0, float("nan")),
            ("A1", "A", 1.0, 0.1),
            ("B0", "B", 0.0, 0.9),
            ("B1", "B", 1.0, 0.1),
        ]
        rows, scores = [], {}
        for rid, task, ok, score in records:
            rows.append(row(rid, task, cheap=(ok, 0.1), strong=(1.0, 1.0)))
            scores[rid] = score
        overall, within, pairs = judge_auroc(
            Table(rows, "cheap", "strong", scores=scores)
        )
        self.assertEqual(overall, 0.5)
        self.assertEqual(within, 0.5)
        self.assertEqual(pairs, 2)

    def test_large_auroc_does_not_allocate_the_pair_matrix(self):
        n = 4000
        positive = np.linspace(1.0, 2.0, n)
        negative = np.linspace(0.0, 1.0, n)
        tracemalloc.start()
        try:
            value = auroc(positive, negative)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertAlmostEqual(value, ((n * n - 1) + 0.5) / (n * n), places=12)
        self.assertLess(peak, 1_000_000)


class ReadScoresTest(unittest.TestCase):
    def write(self, tmp, name, *records):
        path = Path(tmp) / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path

    def test_cli_reports_empty_or_single_task_score_matches(self):
        rows = [
            row(rid, task, cheap=(0, 0.01), strong=(1, 0.20))
            for rid, task in (("a", "x"), ("b", "x"), ("c", "y"))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, "rows.jsonl", *rows)
            script = Path(__file__).resolve().parents[1] / "policy_eval.py"
            out = Path(tmp) / "report.json"
            args = ["--rows", path, "--cheap", "cheap", "--strong", "strong"]
            no_rows = "no rows carry every requested model and score"
            one_task = "at least two distinct tasks"
            for flag, ids, message in (
                ("--scores", ["unmatched"], no_rows),
                ("--boundary-scores", ["unmatched"], no_rows),
                ("--scores", ["a", "b"], one_task),
                ("--boundary-scores", ["x"], one_task),
            ):
                scores = self.write(
                    tmp, "scores.jsonl", *({"id": k, "score": 0.5} for k in ids)
                )
                with self.subTest(flag=flag, ids=ids):
                    cmd = [sys.executable, script, *args, flag, scores, "--json", out]
                    result = subprocess.run(
                        cmd, capture_output=True, text=True, check=False
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertFalse(out.exists())

    def test_repeated_id_is_rejected_with_file_line_and_id(self):
        cases = {
            "low first": [0.1, 0.9],
            "high first": [0.9, 0.1],
            "identical": [0.5, 0.5],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, (first, second) in cases.items():
                with self.subTest(name):
                    path = self.write(
                        tmp,
                        "scores.jsonl",
                        {"id": "a", "score": first},
                        {"id": "b", "score": 0.3},
                        {"id": "a", "score": second},
                    )
                    with self.assertRaisesRegex(
                        ValueError, f"^{path}:3: duplicate id 'a'$"
                    ):
                        read_scores(path)

    def test_reordered_unique_file_gives_the_same_mapping(self):
        records = [{"id": k, "score": s} for k, s in [("a", 0.1), ("b", 0.9)]]
        with tempfile.TemporaryDirectory() as tmp:
            forward = read_scores(self.write(tmp, "f.jsonl", *records))
            backward = read_scores(self.write(tmp, "b.jsonl", *records[::-1]))
        self.assertEqual(forward, {"a": 0.1, "b": 0.9})
        self.assertEqual(backward, forward)

    def test_cli_rejects_a_repeated_id_in_either_score_file(self):
        rows = [
            row(f"r{i}", f"t{i}", cheap=(ok, 0.1), strong=(1.0, 1.0))
            for i, ok in enumerate([1.0, 0.0, 1.0, 0.0])
        ]
        with tempfile.TemporaryDirectory() as tmp:
            base = [
                "--rows",
                str(self.write(tmp, "rows.jsonl", *rows)),
                "--cheap",
                "cheap",
                "--strong",
                "strong",
                "--folds",
                "2",
                "--bootstrap",
                "10",
            ]
            for flag, prefix in (("--scores", "r"), ("--boundary-scores", "t")):
                ids = [f"{prefix}{i}" for i in (0, 1, 2, 3, 1)]
                path = self.write(
                    tmp, "dup.jsonl", *({"id": k, "score": 0.5} for k in ids)
                )
                with (
                    self.subTest(flag),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaisesRegex(
                        ValueError, f"^{path}:5: duplicate id '{prefix}1'$"
                    ),
                ):
                    main([*base, flag, str(path)])


class TerminalBenchRowsTest(unittest.TestCase):
    def test_rows_keep_the_recorded_trials(self):
        def record(
            model, task, reward, cents, trial, agent_step=True, agent="terminus-2"
        ):
            steps = json.dumps(
                [{"src": "user"}] + ([{"src": "agent"}] if agent_step else [])
            )
            return {
                "task_name": task,
                "agent": agent,
                "model": model,
                "reward": reward,
                "cost_cents": cents,
                "trial_name": trial,
                "steps": steps,
            }

        records = [
            record("deepseek-v3.2@deepseek", "t", 1.0, 2.0, "a"),
            record("deepseek-v3.2@deepseek", "t", 0.0, 4.0, "b", agent_step=False),
            record(
                "deepseek-v3.2@deepseek", "t", 0.0, 9.0, "c", agent="other-scaffold"
            ),
            record("deepseek-v3.2@deepseek", "u", 1.0, 1.0, "a"),
        ]
        for m in STRONG:
            records += [
                record(m, "t", 1.0, 40.0, "s1"),
                record(m, "t", 0.0, 60.0, "s2"),
            ]
        records += [record(STRONG[0], "u", 1.0, 50.0, "s1")]
        rows = build_rows(records)
        # Trial b has no agent step, task u lacks three strong models, and the
        # other scaffold is not terminus-2.
        self.assertEqual([r["id"] for r in rows], ["t::deepseek-v3.2::a"])
        attempts = rows[0]["attempts"]
        self.assertEqual(attempts["deepseek-v3.2"], {"ok": 1.0, "cost": 0.02})
        self.assertEqual(attempts["deepseek-v3.2#retry"], {"ok": 0.0, "cost": 0.04})
        self.assertEqual(attempts["claude-opus-4-6"], {"ok": 0.5, "cost": 0.5})


if __name__ == "__main__":
    unittest.main()
