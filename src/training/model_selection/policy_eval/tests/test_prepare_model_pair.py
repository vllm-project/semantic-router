from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

# Direct unittest discovery also runs this file without installing the package.
# ruff: noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT))

from src.training.model_selection.policy_eval import policy_eval
from src.training.model_selection.policy_eval.prepare_model_pair import (
    build_rows,
    main,
    read_outcomes,
)


def outcomes(*items):
    return {i["id"]: i for i in items}


def item(iid, ok, group=None, tokens=None):
    r = {"id": iid, "ok": ok}
    if group is not None:
        r["group"] = group
    if tokens is not None:
        r["output_tokens"] = tokens
    return r


class BuildRowsTest(unittest.TestCase):
    def test_share_cost_keeps_one_group(self):
        small = outcomes(
            item("g1", 1, "gsm8k"), item("g2", 0, "gsm8k"), item("m1", 0, "mbpp")
        )
        large = outcomes(
            item("g1", 1, "gsm8k"), item("g2", 1, "gsm8k"), item("m1", 1, "mbpp")
        )
        rows = build_rows(small, large, group="gsm8k")
        self.assertEqual([r["id"] for r in rows], ["g1", "g2"])
        self.assertEqual(rows[1]["task"], "g2")
        self.assertEqual(
            rows[1]["attempts"],
            {"small": {"ok": 0.0, "cost": 0.0}, "large": {"ok": 1.0, "cost": 1.0}},
        )
        with self.assertRaisesRegex(ValueError, "several groups"):
            build_rows(small, large)

    def test_token_cost_scales_the_large_mean_to_one(self):
        small = outcomes(item("a", 1, tokens=100), item("b", 0, tokens=300))
        large = outcomes(item("a", 1, tokens=100), item("b", 1, tokens=300))
        rows = build_rows(
            small, large, names=("4b", "14b"), cost="tokens", params=[4, 14]
        )
        # Large mean: (100 + 300) * 14 / 2 = 2800 per item.
        self.assertEqual(rows[0]["attempts"]["14b"]["cost"], 0.5)
        self.assertEqual(rows[1]["attempts"]["14b"]["cost"], 1.5)
        self.assertAlmostEqual(
            rows[1]["attempts"]["4b"]["cost"], 300 * 4 / 2800, places=6
        )

    def test_rejects_inconsistent_inputs(self):
        small = outcomes(item("a", 1, "x"), item("b", 0, "x"))
        with self.assertRaisesRegex(ValueError, "one model only"):
            build_rows(small, outcomes(item("a", 1, "x")))
        with self.assertRaisesRegex(ValueError, "differ"):
            build_rows(small, outcomes(item("a", 1, "x"), item("b", 1, "y")))
        with self.assertRaisesRegex(ValueError, "no items"):
            build_rows(small, small, group="z")
        with self.assertRaisesRegex(ValueError, "output_tokens"):
            build_rows(small, small, cost="tokens", params=[1, 2])
        with self.assertRaisesRegex(ValueError, "--params"):
            build_rows(small, small, cost="tokens")

    def test_read_outcomes_names_the_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "small.jsonl"
            p.write_text('{"id": "a", "ok": 1}\n\n{"id": "a", "ok": 0}\n')
            with self.assertRaisesRegex(
                ValueError, r"small\.jsonl:3: duplicate id 'a'"
            ):
                read_outcomes(p)
            p.write_text('{"id": "a", "ok": 2}\n')
            with self.assertRaisesRegex(ValueError, r"small\.jsonl:1: ok 2"):
                read_outcomes(p)


class EndToEndTest(unittest.TestCase):
    def test_rows_feed_policy_eval(self):
        # The large model helps on items 0 and 1, and the boundary score ranks them first.
        rescued = 2
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small = [item(f"i{n}", 0 if n < rescued else 1, "gsm8k") for n in range(10)]
            large = [item(f"i{n}", 1, "gsm8k") for n in range(10)]
            for name, recs in (("small", small), ("large", large)):
                (d / f"{name}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in recs)
                )
            (d / "boundary.jsonl").write_text(
                "".join(
                    json.dumps({"id": f"i{n}", "score": -n}) + "\n" for n in range(10)
                )
            )
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    [
                        "--small",
                        str(d / "small.jsonl"),
                        "--large",
                        str(d / "large.jsonl"),
                        "--out",
                        str(d / "rows.jsonl"),
                        "--group",
                        "gsm8k",
                    ]
                )
            rows = policy_eval.read_jsonl(d / "rows.jsonl")
            table = policy_eval.Table(
                rows,
                "small",
                "large",
                boundary=policy_eval.read_scores(d / "boundary.jsonl"),
            )
            # At a 20% large share a random router solves 0.8 + 0.2 x 0.2, and the
            # boundary policy sends exactly the two items the large model rescues.
            self.assertAlmostEqual(policy_eval.static_mix(table, 0.2), 0.84)
            boundary = policy_eval.points(table, "boundary")
            self.assertAlmostEqual(policy_eval.frontier(boundary, 0.2), 1.0)
            self.assertAlmostEqual(policy_eval.oracle_frontier(table, 0.2), 1.0)


if __name__ == "__main__":
    unittest.main()
