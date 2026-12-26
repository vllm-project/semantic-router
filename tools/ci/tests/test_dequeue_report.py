"""A dequeue report must trust only the Mergify bot, act once, and never guess."""

from __future__ import annotations

import contextlib
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/ci"))

import dequeue_report  # noqa: E402
import stale_base  # noqa: E402
from manual_ci import GITHUB_ACTIONS_BOT_ID as ACTIONS_ID  # noqa: E402
from manual_ci import MERGIFY_BOT_ID  # noqa: E402

LEFT_AT = "2026-12-03T23:02:30.143969+00:00"
CODE = "INCOMPATIBILITY_WITH_BRANCH_PROTECTIONS"


def body(state="dequeued", code=CODE, left_at=LEFT_AT) -> str:
    """Shape of a real queue comment: a payload block, then readable text."""
    payload = {
        "version": 1,
        "state": state,
        "queue_rule_name": "default",
        "speculative_check_pr": None,
        "left_at": left_at,
    }
    if code:
        payload["dequeue_reason"] = {"code": code, "label": "x", "message": "y"}
    return (
        "<!---\nDO NOT EDIT\n-*- Mergify Payload -*-\n"
        + json.dumps(payload)
        + "\n-*- Mergify Payload End -*-\n-->\n\n### Left the queue\n"
    )


def actions_comment(text: str) -> dict:
    """A comment the workflow itself posted (github-actions[bot])."""
    return {"user": {"id": ACTIONS_ID, "login": "github-actions[bot]"}, "body": text}


def event(**overrides) -> dict:
    base = {
        "action": "edited",
        "issue": {"number": 7723, "pull_request": {"url": "u"}},
        "comment": {
            "id": 7390974447,
            "body": body(),
            "user": {"id": MERGIFY_BOT_ID, "login": "mergify[bot]"},
        },
    }
    base.update(overrides)
    return base


class DecideTests(unittest.TestCase):
    def test_a_dequeue_for_branch_protections_is_reported(self) -> None:
        decision, payload = dequeue_report.decide(event())
        self.assertEqual(decision, "report")
        self.assertEqual(payload["left_at"], LEFT_AT)

    def test_a_created_comment_is_ignored(self) -> None:
        self.assertEqual(
            dequeue_report.decide(event(action="created"))[0], "not an edit"
        )

    def test_an_issue_that_is_not_a_pull_request_is_ignored(self) -> None:
        self.assertEqual(
            dequeue_report.decide(event(issue={"number": 1}))[0], "not a pull request"
        )

    def test_a_person_pasting_the_payload_is_not_trusted(self) -> None:
        forged = copy.deepcopy(event())
        forged["comment"]["user"] = {"id": 1, "login": "someone"}
        self.assertEqual(
            dequeue_report.decide(forged)[0], "not written by the Mergify bot"
        )

    def test_the_bot_login_alone_is_not_enough(self) -> None:
        forged = copy.deepcopy(event())
        forged["comment"]["user"] = {"id": 1, "login": "mergify[bot]"}
        self.assertEqual(
            dequeue_report.decide(forged)[0], "not written by the Mergify bot"
        )

    def test_a_comment_without_a_payload_is_ignored(self) -> None:
        forged = copy.deepcopy(event())
        forged["comment"]["body"] = "Queue requested"
        self.assertEqual(dequeue_report.decide(forged)[0], "no Mergify payload")

    def test_a_merged_queue_comment_is_not_reported(self) -> None:
        merged = copy.deepcopy(event())
        merged["comment"]["body"] = body(state="merged", code=None)
        self.assertIn("merged", dequeue_report.decide(merged)[0])
        self.assertNotEqual(dequeue_report.decide(merged)[0], "report")

    def test_an_author_push_is_not_reported(self) -> None:
        pushed = copy.deepcopy(event())
        pushed["comment"]["body"] = body(code="PULL_REQUEST_UPDATED")
        self.assertIn("needs no report", dequeue_report.decide(pushed)[0])

    def test_a_dequeue_without_left_at_is_not_reported(self) -> None:
        odd = copy.deepcopy(event())
        odd["comment"]["body"] = body(left_at="")
        self.assertNotEqual(dequeue_report.decide(odd)[0], "report")

    def test_a_broken_payload_is_ignored(self) -> None:
        odd = copy.deepcopy(event())
        odd["comment"][
            "body"
        ] = "-*- Mergify Payload -*-\n{not json}\n-*- Mergify Payload End -*-"
        self.assertEqual(dequeue_report.decide(odd)[0], "no Mergify payload")


class CommentTests(unittest.TestCase):
    def stale(self) -> stale_base.Verdict:
        return stale_base.evaluate(
            7723,
            ["pkg/extproc/a.go"],
            "2026-12-03T19:37:14Z",
            [
                stale_base.MainCommit(
                    "abcdef0123", "fix extproc (#1)", ("pkg/extproc/b.go",)
                )
            ],
        )

    def test_stale_comment_gives_reason_result_and_next_step(self) -> None:
        text = dequeue_report.build_comment(CODE, LEFT_AT, self.stale())
        self.assertIn(CODE, text)
        self.assertIn("Stale Base: **STALE**", text)
        self.assertIn("`abcdef012` fix extproc (#1)", text)
        self.assertIn("Local evidence", text)

    def fresh(self) -> stale_base.Verdict:
        return stale_base.evaluate(7723, ["a/b.go"], "c" * 40, [])

    def test_fresh_comment_recommends_a_manual_merge_only_when_the_gate_was_missing(
        self,
    ) -> None:
        confirmed = dequeue_report.build_comment(
            CODE, LEFT_AT, self.fresh(), gate_missing=True
        )
        self.assertIn("**FRESH**", confirmed)
        self.assertIn("merge it manually", confirmed)
        generic = dequeue_report.build_comment(CODE, LEFT_AT, self.fresh())
        self.assertNotIn("merge it manually", generic)
        self.assertIn("Read Mergify's reason", generic)

    def test_5661_is_named_only_when_mergify_confirms_the_missing_gate(self) -> None:
        confirmed = dequeue_report.build_comment(CODE, LEFT_AT, None, gate_missing=True)
        generic = dequeue_report.build_comment(CODE, LEFT_AT, None)
        self.assertIn("#5661", confirmed)
        self.assertNotIn("#5661", generic)
        self.assertIn("does not say whether a manual merge", generic)

    def test_the_comment_links_to_mergifys_own_explanation(self) -> None:
        url = "https://github.com/o/r/pull/7723#issuecomment-1"
        text = dequeue_report.build_comment(CODE, LEFT_AT, None, mergify_url=url)
        self.assertIn(f"Mergify's explanation: {url}", text)

    def test_a_link_off_github_is_not_posted(self) -> None:
        text = dequeue_report.build_comment(
            CODE, LEFT_AT, None, mergify_url="https://example.com/x"
        )
        self.assertNotIn("example.com", text)
        self.assertNotIn("Mergify's explanation", text)

    def test_the_missing_gate_is_confirmed_from_mergifys_details(self) -> None:
        detail = (
            "> GitHub refuses to merge because the required status check `PR Gate` "
            "has not been received, yet GitHub's own list of checks holds no run"
        )
        self.assertTrue(dequeue_report.gate_not_received(detail))
        self.assertFalse(dequeue_report.gate_not_received(body()))
        self.assertFalse(dequeue_report.gate_not_received(""))

    def test_the_missing_check_is_named_after_the_ruleset_switch(self) -> None:
        # #9969: the ruleset requires PR Qualification and CI Execution.
        for name in ("PR Gate", "PR Qualification", "CI Execution"):
            detail = (
                f"> GitHub refuses to merge because the required status check `{name}` "
                "has not been received"
            )
            with self.subTest(check=name):
                self.assertEqual(dequeue_report.missing_check(detail), name)
                self.assertTrue(dequeue_report.gate_not_received(detail))
                text = dequeue_report.build_comment(
                    CODE, LEFT_AT, None, gate_missing=True, missing=name
                )
                self.assertIn(f"required `{name}` check", text)
        self.assertEqual(
            dequeue_report.missing_check(
                "the required status check `pr qualification` has not been received"
            ),
            "PR Qualification",
        )
        self.assertIsNone(
            dequeue_report.missing_check(
                "the required status check `Stale Base` has not been received"
            )
        )

    def test_a_pending_comment_gives_the_step_for_its_reason(self) -> None:
        for reason in (
            stale_base.NO_GATE,
            stale_base.NO_GRAPH,
            stale_base.NO_HEAD_READ,
            stale_base.NO_HEAD_TIME,
            stale_base.NO_PR_FILES,
            stale_base.NO_CHECKS_READ,
            stale_base.NO_TARGET,
            stale_base.NO_COMPARE,
            stale_base.NO_PR_FILES_READ,
            stale_base.NO_COMMIT_READ,
            stale_base.NO_GRAPH_REV,
        ):
            with self.subTest(reason=reason):
                verdict = stale_base.Verdict(stale_base.PENDING, reason=reason)
                text = dequeue_report.build_comment(CODE, LEFT_AT, verdict)
                self.assertIn("Stale Base: **PENDING**", text)
                self.assertIn(stale_base.pending_step(reason), text)
        graph = dequeue_report.build_comment(
            CODE,
            LEFT_AT,
            stale_base.Verdict(stale_base.PENDING, reason=stale_base.NO_GRAPH),
        )
        self.assertNotIn("passing PR Gate", graph)

    def test_unavailable_result_points_to_the_manual_workflow(self) -> None:
        text = dequeue_report.build_comment(CODE, LEFT_AT, None)
        self.assertIn("could not be computed", text)

    def test_a_long_commit_list_is_cut(self) -> None:
        many = stale_base.evaluate(
            1,
            ["a/b.go"],
            "t",
            [
                stale_base.MainCommit(f"{i:040d}", f"c{i}", ("a/c.go",))
                for i in range(9)
            ],
        )
        text = dequeue_report.build_comment(CODE, LEFT_AT, many)
        self.assertIn("and 4 more", text)

    def test_the_marker_makes_a_second_report_a_no_op(self) -> None:
        text = dequeue_report.build_comment(CODE, LEFT_AT, None)
        mine = actions_comment(text)
        self.assertTrue(
            dequeue_report.already_reported([actions_comment("other"), mine], LEFT_AT)
        )
        self.assertFalse(
            dequeue_report.already_reported([mine], "2026-12-04T00:00:00+00:00")
        )

    def test_a_person_pasting_the_marker_cannot_silence_the_report(self) -> None:
        marker = dequeue_report.MARKER.format(left_at=LEFT_AT)
        person = {"user": {"id": 5, "login": "someone"}, "body": marker}
        spoof = {"user": {"id": 5, "login": "github-actions[bot]"}, "body": marker}
        self.assertFalse(dequeue_report.already_reported([person, spoof], LEFT_AT))


class MainTests(unittest.TestCase):
    def run_main(
        self,
        payload_event: dict,
        *flags: str,
        existing=(),
        read_pull=None,
        check=None,
        publish=None,
        publish_checking=None,
        publish_stopped=None,
        order=None,
        expect_error=None,
    ) -> tuple[str, list]:
        """Run main on this event; order, when given, collects "stopped" and
        "comment" as each is posted, and expect_error is an error main must
        raise after its comment."""
        posted: list = []
        order = order if order is not None else []
        publish_stopped = publish_stopped or mock.Mock(
            side_effect=lambda *a: order.append("stopped")
        )
        if read_pull is None:
            read_pull = mock.Mock(return_value=("h" * 40, {"base": {"ref": "main"}}))
        if check is None:
            check = mock.Mock(
                return_value=("h" * 40, stale_base.Verdict(stale_base.FRESH))
            )
        publish = publish or mock.Mock()
        publish_checking = publish_checking or mock.Mock()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "event.json"
            path.write_text(json.dumps(payload_event), encoding="utf-8")
            out = StringIO()
            with (
                mock.patch.object(stale_base, "gh_pages", return_value=list(existing)),
                mock.patch.object(stale_base, "read_pull", read_pull),
                mock.patch.object(stale_base, "check", check),
                mock.patch.object(stale_base, "publish_status", publish),
                mock.patch.object(stale_base, "publish_checking", publish_checking),
                mock.patch.object(stale_base, "publish_stopped", publish_stopped),
                mock.patch.object(
                    dequeue_report,
                    "post_comment",
                    side_effect=lambda *a: (posted.append(a), order.append("comment")),
                ),
                mock.patch("sys.stdout", out),
                mock.patch("sys.stderr", StringIO()),
                (
                    self.assertRaises(expect_error)
                    if expect_error
                    else contextlib.nullcontext()
                ),
            ):
                dequeue_report.main(["--event", str(path), "--repo", "o/r", *flags])
        return out.getvalue(), posted

    def test_without_post_the_event_is_logged_and_nothing_is_written(self) -> None:
        out, posted = self.run_main(event())
        self.assertIn("decision=report", out)
        self.assertIn("reporting is off", out)
        self.assertEqual(posted, [])

    def test_with_post_one_comment_is_written(self) -> None:
        _, posted = self.run_main(event(), "--post")
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0][1], 7723)

    def test_the_posted_comment_links_mergify_and_names_5661_only_with_the_detail(
        self,
    ) -> None:
        url = "https://github.com/o/r/pull/7723#issuecomment-7390974447"
        detail = (
            "\n> GitHub refuses to merge because the required status check `PR Gate` "
            "has not been received\n"
        )
        confirmed = event()
        confirmed["comment"] = {**confirmed["comment"], "html_url": url}
        confirmed["comment"]["body"] += detail
        generic = event()
        generic["comment"] = {**generic["comment"], "html_url": url}

        _, with_detail = self.run_main(confirmed, "--post")
        _, without = self.run_main(generic, "--post")
        self.assertIn(url, with_detail[0][2])
        self.assertIn("#5661", with_detail[0][2])
        self.assertIn(url, without[0][2])
        self.assertNotIn("#5661", without[0][2])

    def test_the_posted_comment_names_the_check_mergify_named(self) -> None:
        confirmed = event()
        confirmed["comment"]["body"] += (
            "\n> GitHub refuses to merge because the required status check "
            "`CI Execution` has not been received\n"
        )
        _, posted = self.run_main(confirmed, "--post")
        self.assertIn("required `CI Execution` check", posted[0][2])
        self.assertNotIn("`PR Gate` check", posted[0][2])

    def test_with_post_a_repeated_edit_writes_nothing(self) -> None:
        marker = dequeue_report.MARKER.format(left_at=LEFT_AT)
        out, posted = self.run_main(
            event(), "--post", existing=[actions_comment(marker)]
        )
        self.assertIn("already reported", out)
        self.assertEqual(posted, [])

    def test_with_post_a_pasted_marker_does_not_stop_the_report(self) -> None:
        marker = dequeue_report.MARKER.format(left_at=LEFT_AT)
        pasted = {"user": {"id": 5, "login": "someone"}, "body": marker}
        _, posted = self.run_main(event(), "--post", existing=[pasted])
        self.assertEqual(len(posted), 1)

    def test_a_failed_stale_base_read_still_posts_the_reason(self) -> None:
        for error in (ValueError("bad json"), KeyError("head")):
            _, posted = self.run_main(
                event(), "--post", read_pull=mock.Mock(side_effect=error)
            )
            self.assertEqual(len(posted), 1)
            self.assertIn("could not be computed", posted[0][2])

    def test_a_failed_status_post_does_not_hide_the_computed_result(self) -> None:
        stale = stale_base.Verdict(
            stale_base.STALE, (stale_base.Overlap("a" * 40, "s", ("p/",)),)
        )
        _, posted = self.run_main(
            event(),
            "--post",
            check=mock.Mock(return_value=("h" * 40, stale)),
            publish=mock.Mock(side_effect=subprocess.CalledProcessError(1, "gh")),
        )
        self.assertEqual(len(posted), 1)
        self.assertIn("**STALE**", posted[0][2])

    def test_a_compare_read_failure_reports_the_new_pending_step(self) -> None:
        pending = stale_base.Verdict(stale_base.PENDING, reason=stale_base.NO_COMPARE)
        _, posted = self.run_main(
            event(),
            "--post",
            check=mock.Mock(return_value=("h" * 40, pending)),
        )
        self.assertEqual(len(posted), 1)
        self.assertIn("failed GitHub read", posted[0][2])
        self.assertNotIn("once a passing PR Gate exists", posted[0][2])

    def test_a_failed_head_read_posts_no_status(self) -> None:
        for error in (ValueError("bad json"), KeyError("head")):
            publish_checking = mock.Mock()
            _, posted = self.run_main(
                event(),
                "--post",
                read_pull=mock.Mock(side_effect=error),
                publish_checking=publish_checking,
            )
            self.assertEqual(len(posted), 1)
            self.assertIn("could not be computed", posted[0][2])
            publish_checking.assert_not_called()

    def test_a_refused_checking_status_does_not_stop_the_comment(self) -> None:
        # Review on #8422: a 403 from a token without statuses: write, a
        # server error or a timeout on the first status ended the run before
        # the comment, which a failed status post never did before.
        stale = stale_base.Verdict(
            stale_base.STALE, (stale_base.Overlap("a" * 40, "s", ("p/",)),)
        )
        for error in (
            subprocess.CalledProcessError(1, "gh", stderr="gh: HTTP 403"),
            subprocess.TimeoutExpired("gh", 60),
        ):
            with self.subTest(error=error):
                check = mock.Mock(return_value=("h" * 40, stale))
                _, posted = self.run_main(
                    event(),
                    "--post",
                    check=check,
                    publish_checking=mock.Mock(side_effect=error),
                )
                check.assert_called_once()
                self.assertEqual(len(posted), 1)
                self.assertIn("**STALE**", posted[0][2])

    def test_a_check_that_stops_replaces_checking_and_still_comments(self) -> None:
        # Review on #8422: a check that raised after "checking" was posted
        # left that status in place, and a non-API error skipped the comment.
        # The run still shows red for an error that is not a failed read.
        for error, expect_error in (
            (subprocess.TimeoutExpired("gh", 60), None),
            (RuntimeError("boom"), RuntimeError),
        ):
            with self.subTest(error=error):
                order: list[str] = []
                publish = mock.Mock()
                _, posted = self.run_main(
                    event(),
                    "--post",
                    check=mock.Mock(side_effect=error),
                    publish=publish,
                    order=order,
                    expect_error=expect_error,
                )
                publish.assert_not_called()
                self.assertEqual(order, ["stopped", "comment"])
                self.assertEqual(len(posted), 1)
                self.assertIn("could not be computed", posted[0][2])

    def test_a_refused_stopped_status_does_not_stop_the_comment(self) -> None:
        _, posted = self.run_main(
            event(),
            "--post",
            check=mock.Mock(side_effect=subprocess.TimeoutExpired("gh", 60)),
            publish_stopped=mock.Mock(
                side_effect=subprocess.CalledProcessError(1, "gh")
            ),
        )
        self.assertEqual(len(posted), 1)
        self.assertIn("could not be computed", posted[0][2])

    def test_a_forged_event_writes_nothing_even_with_post(self) -> None:
        forged = copy.deepcopy(event())
        forged["comment"]["user"] = {"id": 1, "login": "someone"}
        _, posted = self.run_main(forged, "--post")
        self.assertEqual(posted, [])


if __name__ == "__main__":
    unittest.main()
