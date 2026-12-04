"""A green PR Gate only vouches for the tree it ran on, not for later main commits."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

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


def run(created: str, started: str, name: str = "Pull Request", conclusion="success") -> dict:
    return {
        "name": name,
        "created_at": created,
        "run_started_at": started,
        "conclusion": conclusion,
    }


class TestedAtTests(unittest.TestCase):
    """The Gate tests the merge its event made; a re-run keeps that merge."""

    def test_a_rerun_counts_from_the_original_event_not_the_rerun(self) -> None:
        rerun = run("2026-12-02T14:35:00Z", "2026-12-03T19:37:14Z")
        self.assertEqual(stale_base.tested_at([rerun]), "2026-12-02T14:35:00Z")

    def test_the_latest_event_wins(self) -> None:
        runs = [
            run("2026-12-01T10:00:00Z", "2026-12-01T10:00:05Z"),
            run("2026-12-02T10:00:00Z", "2026-12-02T10:00:05Z"),
        ]
        self.assertEqual(stale_base.tested_at(runs), "2026-12-02T10:00:00Z")

    def test_a_cancelled_run_is_superseded_and_ignored(self) -> None:
        runs = [
            run("2026-12-01T10:00:00Z", "2026-12-01T10:00:05Z"),
            run("2026-12-02T10:00:00Z", "2026-12-02T10:00:05Z", conclusion="cancelled"),
        ]
        self.assertEqual(stale_base.tested_at(runs), "2026-12-01T10:00:00Z")

    def test_a_running_run_counts(self) -> None:
        running = run("2026-12-02T10:00:00Z", "2026-12-02T10:00:05Z", conclusion=None)
        self.assertEqual(stale_base.tested_at([running]), "2026-12-02T10:00:00Z")

    def test_other_workflows_and_no_runs_give_no_time(self) -> None:
        other = run("2026-12-02T10:00:00Z", "2026-12-02T10:00:05Z", name="Community")
        self.assertIsNone(stale_base.tested_at([other]))
        self.assertIsNone(stale_base.tested_at([]))

    def test_main_commits_between_the_event_and_the_rerun_are_not_tested(self) -> None:
        tested = stale_base.tested_at([run("2026-12-02T14:35:00Z", "2026-12-03T19:37:14Z")])
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], tested, [commit("1", "landed between", "a/c.go")]
        )
        self.assertEqual(verdict.state, STALE)


class TruncationTests(unittest.TestCase):
    """An incomplete file list must never read as no overlap."""

    def test_a_commit_with_more_files_than_the_api_lists_is_an_overlap(self) -> None:
        big = stale_base.MainCommit("1", "sweep", ("x/y.md",), truncated=True)
        verdict = stale_base.evaluate(PR, ["a/b.go"], STARTED, [big])
        self.assertEqual(verdict.state, STALE)
        self.assertEqual(verdict.overlaps[0].units, (stale_base.TOO_MANY_FILES,))

    def test_a_pr_with_more_files_than_the_api_lists_overlaps_every_commit(self) -> None:
        verdict = stale_base.evaluate(
            PR, ["a/b.go"], STARTED, [commit("1", "docs", "w/x.md")], pr_files_truncated=True
        )
        self.assertEqual(verdict.state, STALE)

    def test_a_truncated_pr_with_no_main_commit_is_still_fresh(self) -> None:
        verdict = stale_base.evaluate(PR, ["a/b.go"], STARTED, [], pr_files_truncated=True)
        self.assertEqual(verdict.state, FRESH)

    def test_the_prs_own_truncated_squash_commit_is_ignored(self) -> None:
        own = stale_base.MainCommit("1", f"this PR (#{PR})", (), truncated=True)
        self.assertEqual(stale_base.evaluate(PR, ["a/b.go"], STARTED, [own]).state, FRESH)


class FetchTests(unittest.TestCase):
    def test_every_page_of_a_commit_is_read(self) -> None:
        pages = [
            {"files": [{"filename": "a.md"}, {"filename": "b.md"}]},
            {"files": [{"filename": "c.md"}]},
        ]
        item = {"sha": "s1", "commit": {"message": "subject\n\nbody"}}
        with mock.patch.object(stale_base, "gh_pages", return_value=pages):
            fetched = stale_base.fetch_commit("o/r", item)
        self.assertEqual(fetched.files, ("a.md", "b.md", "c.md"))
        self.assertEqual(fetched.subject, "subject")
        self.assertFalse(fetched.truncated)

    def test_a_commit_at_the_api_cap_is_marked_truncated(self) -> None:
        page = {"files": [{"filename": f"f{i}"} for i in range(stale_base.API_FILE_CAP)]}
        item = {"sha": "s1", "commit": {"message": "big"}}
        with mock.patch.object(stale_base, "gh_pages", return_value=[page]):
            self.assertTrue(stale_base.fetch_commit("o/r", item).truncated)

    def test_a_rename_counts_the_path_it_left(self) -> None:
        listed = [{"filename": "new/a.md", "previous_filename": "old/a.md"}, {"filename": "b.md"}]
        with mock.patch.object(stale_base, "gh_pages", return_value=listed):
            names, truncated = stale_base.fetch_pr_files("o/r", PR)
        self.assertEqual(names, ["new/a.md", "old/a.md", "b.md"])
        self.assertFalse(truncated)

    def test_a_pr_at_the_api_cap_is_marked_truncated(self) -> None:
        listed = [{"filename": f"f{i}"} for i in range(stale_base.API_FILE_CAP)]
        with mock.patch.object(stale_base, "gh_pages", return_value=listed):
            self.assertTrue(stale_base.fetch_pr_files("o/r", PR)[1])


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
