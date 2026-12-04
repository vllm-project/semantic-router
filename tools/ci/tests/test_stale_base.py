"""A green PR Gate only vouches for the tree it ran on, not for later main commits."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/ci"))

import stale_base  # noqa: E402
from stale_base import FRESH, PENDING, STALE, MainCommit  # noqa: E402

STARTED = "2026-12-03T19:37:14Z"
PR = 7723


def commit(sha: str, subject: str, *files: str) -> MainCommit:
    return MainCommit(sha, subject, tuple(files))


class UnitOfTests(unittest.TestCase):
    def test_go_file_overlaps_by_package(self) -> None:
        self.assertEqual(
            stale_base.unit_of("src/semantic-router/pkg/extproc/a.go"),
            "src/semantic-router/pkg/extproc/",
        )

    def test_other_file_overlaps_by_path(self) -> None:
        self.assertEqual(stale_base.unit_of("website/docs/a.md"), "website/docs/a.md")

    def test_go_file_at_the_root_keeps_its_path(self) -> None:
        self.assertEqual(stale_base.unit_of("main.go"), "main.go")


class EvaluateTests(unittest.TestCase):
    def test_no_gate_run_is_pending(self) -> None:
        verdict = stale_base.evaluate(PR, ["a/b.go"], None, [commit("1", "x", "a/b.go")])
        self.assertEqual(verdict.state, PENDING)

    def test_main_commit_in_other_paths_is_fresh(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], STARTED, [commit("1", "docs", "website/x.md")]
        )
        self.assertEqual(verdict.state, FRESH)

    def test_no_main_commit_is_fresh(self) -> None:
        self.assertEqual(
            stale_base.evaluate(PR, ["a/b.go"], STARTED, []).state, FRESH
        )

    def test_sibling_go_file_in_the_same_package_is_stale(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["pkg/extproc/a.go"], STARTED, [commit("1", "fix", "pkg/extproc/b.go")]
        )
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, ("pkg/extproc/",))

    def test_same_non_go_path_is_stale_but_a_sibling_is_not(self) -> None:
        same = stale_base.evaluate(
            PR, ["config/x.yaml"], STARTED, [commit("1", "c", "config/x.yaml")]
        )
        sibling = stale_base.evaluate(
            PR, ["config/x.yaml"], STARTED, [commit("1", "c", "config/y.yaml")]
        )
        self.assertEqual((same.state, sibling.state), (STALE, FRESH))

    def test_the_prs_own_squash_commit_is_ignored(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], STARTED, [commit("1", f"[Feature] this PR (#{PR})", "a/b.go")]
        )
        self.assertEqual(verdict.state, FRESH)

    def test_another_pr_number_is_not_ignored(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], STARTED, [commit("1", "other (#77230)", "a/b.go")]
        )
        self.assertEqual(verdict.state, STALE)

    def test_every_overlapping_commit_is_listed(self) -> None:
        verdict = stale_base.evaluate(
            PR,
            ["a/b.go", "c/d.go"],
            STARTED,
            [commit("1", "one", "a/z.go"), commit("2", "two", "c/d.go"), commit("3", "no", "q.md")],
        )
        self.assertEqual([o.sha for o in verdict.overlaps], ["1", "2"])


class ReportTests(unittest.TestCase):
    def stale(self) -> stale_base.Verdict:
        return stale_base.evaluate(
            PR, ["a/b.go"], STARTED, [commit("abcdef0123", "fix extproc (#1)", "a/c.go")]
        )

    def test_status_description_fits_the_github_limit(self) -> None:
        verdict = stale_base.evaluate(
            PR,
            [f"d{i}/f.md" for i in range(500)],
            STARTED,
            [commit("1", "big", *(f"d{i}/f.md" for i in range(500)))],
        )
        self.assertLessEqual(
            len(verdict.description()), stale_base.STATUS_DESCRIPTION_LIMIT
        )

    def test_every_state_maps_to_a_commit_status_state(self) -> None:
        self.assertEqual(
            set(stale_base.STATE_TO_STATUS), {FRESH, STALE, PENDING}
        )
        self.assertEqual(stale_base.STATE_TO_STATUS[STALE], "failure")

    def test_stale_summary_names_the_commit_path_and_the_way_out(self) -> None:
        text = stale_base.summary_markdown(PR, "f" * 40, self.stale())
        self.assertIn("`abcdef012` fix extproc (#1)", text)
        self.assertIn("`a/`", text)
        self.assertIn("Local evidence", text)

    def test_fresh_summary_has_no_commit_list(self) -> None:
        verdict = stale_base.evaluate(PR, ["a/b.go"], STARTED, [])
        text = stale_base.summary_markdown(PR, "f" * 40, verdict)
        self.assertIn("FRESH", text)
        self.assertNotIn("main changed these paths", text)


if __name__ == "__main__":
    unittest.main()
