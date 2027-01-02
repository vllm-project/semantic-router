"""Hand-checkable counterexamples for paired estimates and uncertainty."""

import random
import unittest
from statistics import quantiles

from .paired import compare


def quality(rows, seed=41):
    base = {key: {"quality": b} for key, b, _ in rows}
    arm = {key: {"quality": a} for key, _, a in reversed(rows)}
    return compare(base, arm, seed=seed, resamples=1000)["quality"]


class PairedTests(unittest.TestCase):
    def test_different_missingness_on_each_side(self):
        result = quality(
            [
                (("a", 0), 0.25, 1),
                (("b", 0), 1, None),
                (("c", 0), None, 0.5),
                (("d", 0), None, None),
            ]
        )
        self.assertEqual(
            result,
            {
                "pairs": 1,
                "items": 1,
                "baseline_only": 1,
                "arm_only": 1,
                "neither": 1,
                "baseline_mean": 0.25,
                "arm_mean": 1,
                "mean_delta": 0.75,
                "delta_ci95": None,
                "planned_delta_bounds": [-1.75 / 4, 2.25 / 4],
            },
        )

    def test_no_joint_scores(self):
        result = quality([(("q", 0), None, None)])
        self.assertEqual(result["pairs"], 0)
        for field in ("baseline_mean", "arm_mean", "mean_delta", "delta_ci95"):
            self.assertIsNone(result[field])
        self.assertEqual(result["planned_delta_bounds"], [-1, 1])

    def test_repeated_seeds_cannot_supply_independent_items(self):
        rows = [(("a", 0), 1, 0), (("a", 1), 0, 1)]
        self.assertIsNone(quality(rows)["delta_ci95"])
        # Both items have zero mean difference despite the large seed effects.
        rows += [(("b", 0), 0, 1), (("b", 1), 1, 0)]
        self.assertEqual(quality(rows)["delta_ci95"], [0, 0])

    def test_different_numbers_of_matched_seeds(self):
        result = quality(
            [
                (("a", 1), 0, 1),
                (("a", 2), 0, 1),
                (("b", 1), 1, 0),
                (("b", 2), 1, None),
            ]
        )
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["items"], 2)
        self.assertAlmostEqual(result["mean_delta"], 1 / 3)
        self.assertEqual(result["delta_ci95"], [-1, 1])
        self.assertEqual(result["planned_delta_bounds"], [0, 0.25])

    def test_interval_matches_resampling_whole_rows(self):
        # Independent reference: expand draws to individual paired differences.
        units = [[1, -1], [0.5], [0, -0.5], [1], [1, 1], [-1], [0, 0], [0.25]]
        rows = [
            ((str(item), i), max(0, -x), max(0, x))
            for item, group in enumerate(units)
            for i, x in enumerate(group)
        ]
        state = random.getstate()
        for seed in (1, 214):
            rng = random.Random(seed)
            draws = []
            for _ in range(1000):
                items = rng.choices(units, k=len(units))
                sample = [value for item in items for value in item]
                draws.append(sum(sample) / len(sample))
            cuts = quantiles(draws, n=40, method="inclusive")
            actual = quality(rows, seed)
            lo, hi = actual["delta_ci95"]
            self.assertAlmostEqual(lo, cuts[0])
            self.assertAlmostEqual(hi, cuts[-1])
            self.assertEqual(actual, quality(rows[::-1], seed))
        self.assertEqual(random.getstate(), state)
