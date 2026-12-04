#!/usr/bin/env python3
"""Report on a pull request when the merge queue drops it.

Mergify edits its queue comment in place when a pull request leaves the queue.
The comment carries a payload with the state, the reason code, and the time it
left. When the reason is one where a manual merge is the way out, post one
comment with the reason, the Stale Base result, and the next step.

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
# Reason codes where a requeue runs into the same refusal, so a Merger merges
# the pull request manually. PULL_REQUEST_UPDATED (the Author pushed) is left out.
REPORTABLE = {
    "INCOMPATIBILITY_WITH_BRANCH_PROTECTIONS": (
        "GitHub did not accept the PR Gate result for the final merge (#5661). "
        "Requeueing the pull request as it is runs into the same refusal, so a "
        "Merger would merge it manually."
    ),
}
NEXT_STEP = {
    stale_base.STALE: (
        "Update the branch so PR Gate reruns, or post Local evidence for the "
        "pull request merged onto current `main`, before a manual merge."
    ),
    stale_base.FRESH: (
        "A Merger can merge it manually once the other merge conditions hold."
    ),
    stale_base.PENDING: "Wait for PR Gate to start on the head commit, then run Stale Base.",
}
GH_TIMEOUT_SECONDS = 60
# A failed read must not stop the report; the comment says the result is missing.
API_ERRORS = (subprocess.CalledProcessError, subprocess.TimeoutExpired, KeyError, ValueError)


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


def build_comment(
    code: str, left_at: str, verdict: stale_base.Verdict | None
) -> str:
    lines = [
        f"This pull request left the merge queue (`{code}`). {REPORTABLE[code]}",
        "",
    ]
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
        lines += ["", NEXT_STEP[verdict.state]]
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
        ["gh", "api", f"repos/{repo}/issues/{number}/comments", "--method", "POST",
         "--input", "-"],
        input=json.dumps({"body": body}),
        text=True,
        capture_output=True,
        timeout=GH_TIMEOUT_SECONDS,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True, type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--post", action="store_true", help="write the comment and status")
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
        return 0
    if not args.post:
        print("reporting is off; nothing written")
        return 0

    number = event["issue"]["number"]
    left_at = payload["left_at"]
    existing = stale_base.gh_pages(f"repos/{args.repo}/issues/{number}/comments?per_page=100")
    if already_reported(existing, left_at):
        print("already reported for this left_at; nothing written")
        return 0
    verdict = None
    try:
        head, verdict = stale_base.collect(args.repo, number)
    except API_ERRORS as error:
        print(f"Stale Base unavailable: {type(error).__name__}", file=sys.stderr)
    if verdict is not None:
        try:
            stale_base.publish_status(args.repo, head, verdict)
        except API_ERRORS as error:
            print(f"Stale Base status not posted: {type(error).__name__}", file=sys.stderr)
    post_comment(
        args.repo,
        number,
        build_comment(payload["dequeue_reason"]["code"], left_at, verdict),
    )
    print("comment posted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
