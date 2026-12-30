#!/usr/bin/env python3
"""Report on a pull request when the merge queue drops it.

Mergify edits its queue comment in place when a pull request leaves the queue.
The comment carries a payload with the state, the reason code, and the time it
left. For a reason this script reports, post one comment with a link to Mergify's
own explanation, the Stale Base result, and the next step.

The comment body is trusted only when the Mergify bot account wrote it. The
event is always logged; nothing is written unless --post is given.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import stale_base
from manual_ci import GITHUB_ACTIONS_BOT_ID, MERGIFY_BOT_ID

MERGIFY_LOGIN = "mergify[bot]"
ACTIONS_LOGIN = "github-actions[bot]"
PAYLOAD = re.compile(
    r"-\*- Mergify Payload -\*-\s*(\{.*?\})\s*-\*- Mergify Payload End -\*-", re.S
)
DEQUEUED = "dequeued"
MARKER = "<!-- stale-base-dequeue:{left_at} -->"
MAX_LISTED_COMMITS = 5
# Reason codes this script reports. PULL_REQUEST_UPDATED (the Author pushed) is
# left out. A code alone does not say what went wrong, so the comment links to
# Mergify's own explanation and names #5661 only when that explanation says the
# required PR Gate check was not received. After the ruleset switch (#7538,
# #9969) the required checks are PR Qualification and CI Execution, and
# Mergify names whichever one GitHub did not receive.
REPORTABLE = {"INCOMPATIBILITY_WITH_BRANCH_PROTECTIONS"}
REQUIRED_CHECKS = ("PR Gate", "PR Qualification", "CI Execution")
GATE_NOT_RECEIVED = re.compile(
    r"required status check `("
    + "|".join(map(re.escape, REQUIRED_CHECKS))
    + r")` has not been received",
    re.I,
)
MERGIFY_LINK_PREFIX = "https://github.com/"
NEXT_STEP = {
    stale_base.STALE: (
        "Update the branch so CI reruns, or post Local evidence for the "
        "pull request merged onto current `main`, before merging it."
    ),
}
FRESH_CONFIRMED = "A Merger can merge it manually once the other merge conditions hold."
FRESH_UNCONFIRMED = "Read Mergify's reason before choosing how to merge it."
GH_TIMEOUT_SECONDS = 60
# A failed read must not stop the report; the comment says the result is missing.
API_ERRORS = (
    subprocess.CalledProcessError,
    subprocess.TimeoutExpired,
    KeyError,
    ValueError,
)


def parse_payload(body: str) -> dict[str, Any] | None:
    match = PAYLOAD.search(body or "")
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def decide(event: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Return (decision, payload); a decision other than "report" says why not."""
    if event.get("action") != "edited":
        return "not an edit", None
    if "pull_request" not in (event.get("issue") or {}):
        return "not a pull request", None
    author = (event.get("comment") or {}).get("user") or {}
    if author.get("id") != MERGIFY_BOT_ID or author.get("login") != MERGIFY_LOGIN:
        return "not written by the Mergify bot", None
    payload = parse_payload((event.get("comment") or {}).get("body", ""))
    if payload is None:
        return "no Mergify payload", None
    if payload.get("state") != DEQUEUED:
        return f"state is {payload.get('state')!r}", payload
    code = (payload.get("dequeue_reason") or {}).get("code")
    if code not in REPORTABLE:
        return f"reason {code!r} needs no report", payload
    if not payload.get("left_at"):
        return "no left_at to key the report on", payload
    return "report", payload


def missing_check(comment_body: str) -> str | None:
    """The required check Mergify's own explanation says was not received."""
    match = GATE_NOT_RECEIVED.search(comment_body or "")
    if not match:
        return None
    # Name it as the ruleset does, whatever case Mergify wrote it in.
    return next(name for name in REQUIRED_CHECKS if name.lower() == match[1].lower())


def gate_not_received(comment_body: str) -> bool:
    """Whether Mergify's own explanation confirms a required check was missing."""
    return missing_check(comment_body) is not None


def build_comment(
    code: str,
    left_at: str,
    verdict: stale_base.Verdict | None,
    mergify_url: str | None = None,
    gate_missing: bool = False,
    missing: str = "PR Gate",
) -> str:
    lines = [f"This pull request left the merge queue (`{code}`)."]
    if mergify_url and mergify_url.startswith(MERGIFY_LINK_PREFIX):
        lines.append(f"Mergify's explanation: {mergify_url}")
    if gate_missing:
        lines.append(
            "Mergify's explanation says GitHub did not receive the required "
            f"`{missing}` check for the final merge (#5661), and requeueing as it is "
            "runs into the same refusal."
        )
    else:
        lines.append(
            "The code alone does not say whether a manual merge is the way out."
        )
    lines.append("")
    if verdict is None:
        lines.append(
            "Stale Base could not be computed here. Run the `Stale Base` workflow "
            "for this pull request before a manual merge."
        )
    else:
        lines.append(f"Stale Base: **{verdict.state}**. {verdict.description()}.")
        for overlap in verdict.overlaps[:MAX_LISTED_COMMITS]:
            lines.append(f"- `{overlap.sha[:9]}` {overlap.subject}")
            lines += [f"  - `{unit}`" for unit in overlap.units]
        if len(verdict.overlaps) > MAX_LISTED_COMMITS:
            lines.append(f"- and {len(verdict.overlaps) - MAX_LISTED_COMMITS} more")
        if verdict.state == stale_base.FRESH:
            step = FRESH_CONFIRMED if gate_missing else FRESH_UNCONFIRMED
        elif verdict.state == stale_base.PENDING:
            step = stale_base.pending_step(verdict.reason)
        else:
            step = NEXT_STEP[verdict.state]
        lines += ["", step]
    lines += ["", MARKER.format(left_at=left_at)]
    return "\n".join(lines) + "\n"


def already_reported(comments: list[dict[str, Any]], left_at: str) -> bool:
    """Count only reports the workflow itself posted.

    left_at is public in Mergify's comment, so anyone could paste the marker to
    silence the report; a comment by another account does not count.
    """
    marker = MARKER.format(left_at=left_at)
    for comment in comments:
        author = comment.get("user") or {}
        if (
            author.get("id") == GITHUB_ACTIONS_BOT_ID
            and author.get("login") == ACTIONS_LOGIN
            and marker in (comment.get("body") or "")
        ):
            return True
    return False


def post_comment(repo: str, number: int, body: str) -> None:
    subprocess.run(
        [
            "gh",
            "api",
            f"repos/{repo}/issues/{number}/comments",
            "--method",
            "POST",
            "--input",
            "-",
        ],
        input=json.dumps({"body": body}),
        text=True,
        capture_output=True,
        timeout=GH_TIMEOUT_SECONDS,
        check=True,
    )


def _write_github_output(path: Path | None, needs_report: bool) -> None:
    """Record whether the workflow needs full checkout, Go setup and Stale Base."""
    if path is None:
        return
    value = "true" if needs_report else "false"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"needs_report={value}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True, type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument(
        "--post", action="store_true", help="write the comment and status"
    )
    parser.add_argument(
        "--triage",
        action="store_true",
        help="only decide whether Stale Base and reporting are needed",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="file to append needs_report=true|false for GitHub Actions",
    )
    parser.add_argument(
        "--skip-duplicate-check",
        action="store_true",
        help="skip the existing-comments check already performed by --triage",
    )
    args = parser.parse_args(argv)

    event = json.loads(args.event.read_text(encoding="utf-8"))
    decision, payload = decide(event)
    comment = event.get("comment") or {}
    print(
        "event action={action} issue={issue} comment={comment} state={state} "
        "code={code} left_at={left} decision={decision}".format(
            action=event.get("action"),
            issue=(event.get("issue") or {}).get("number"),
            comment=comment.get("id"),
            state=(payload or {}).get("state"),
            code=((payload or {}).get("dequeue_reason") or {}).get("code"),
            left=(payload or {}).get("left_at"),
            decision=decision,
        )
    )
    if decision != "report" or payload is None:
        _write_github_output(args.github_output, False)
        return 0
    if not args.post:
        print("reporting is off; nothing written")
        _write_github_output(args.github_output, False)
        return 0

    number = event["issue"]["number"]
    left_at = payload["left_at"]
    if not args.skip_duplicate_check:
        existing = stale_base.gh_pages(
            f"repos/{args.repo}/issues/{number}/comments?per_page=100"
        )
        if already_reported(existing, left_at):
            print("already reported for this left_at; nothing written")
            _write_github_output(args.github_output, False)
            return 0
    if args.triage:
        _write_github_output(args.github_output, True)
        return 0
    verdict = None
    # An error that is not a failed read, raised again once the comment is
    # posted so the run shows red.
    stopped: Exception | None = None
    try:
        head, pull = stale_base.read_pull(args.repo, number)
    except API_ERRORS as error:
        print(f"Stale Base unavailable: {type(error).__name__}", file=sys.stderr)
    else:
        # The same pending-at-start status the dispatch run posts. A status
        # GitHub refuses must not stop the comment.
        _post_status(stale_base.publish_checking, args.repo, head, "checking")
        try:
            head, verdict = stale_base.check(args.repo, number, head, pull)
        except Exception as error:
            print(f"Stale Base unavailable: {type(error).__name__}", file=sys.stderr)
            # Replace "checking" so the head is not left looking in progress.
            _post_status(stale_base.publish_stopped, args.repo, head, "stopped")
            if not isinstance(error, API_ERRORS):
                stopped = error
    if verdict is not None:
        _post_status(
            lambda repo, sha: stale_base.publish_status(repo, sha, verdict),
            args.repo,
            head,
            "result",
        )
    missing = missing_check(comment.get("body", ""))
    post_comment(
        args.repo,
        number,
        build_comment(
            payload["dequeue_reason"]["code"],
            left_at,
            verdict,
            mergify_url=comment.get("html_url"),
            gate_missing=missing is not None,
            missing=missing or "PR Gate",
        ),
    )
    print("comment posted")
    if stopped is not None:
        raise stopped
    return 0


def _post_status(publish, repo: str, head: str, what: str) -> None:
    """Post a Stale Base status with publish(repo, head), logging a refusal.

    The status is secondary to the comment: a token without statuses: write,
    a server error or a timeout is logged and the report goes on.
    """
    try:
        publish(repo, head)
    except API_ERRORS as error:
        print(
            f"Stale Base {what} status not posted: {type(error).__name__}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    sys.exit(main())
