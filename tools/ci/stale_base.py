#!/usr/bin/env python3
"""Report whether main moved under a pull request's PR Gate run.

The PR Gate run tests the PR merged onto main as of the run's start. A main
commit that lands afterwards and touches the PR's files or Go packages was
never tested together with the PR. The merge queue covers this by testing on
a draft pull request built on current main; a manual merge does not.

A Go file overlaps by package (its directory); any other file overlaps by path.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PR_RUN_NAME = "Pull Request"
STATUS_CONTEXT = "Stale Base"
GH_TIMEOUT_SECONDS = 60
STATUS_DESCRIPTION_LIMIT = 140
FRESH = "FRESH"
STALE = "STALE"
PENDING = "PENDING"
STATE_TO_STATUS = {FRESH: "success", STALE: "failure", PENDING: "pending"}


@dataclass(frozen=True)
class MainCommit:
    sha: str
    subject: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class Overlap:
    sha: str
    subject: str
    units: tuple[str, ...]


@dataclass(frozen=True)
class Verdict:
    state: str
    overlaps: tuple[Overlap, ...] = ()
    gate_started: str | None = None

    def description(self) -> str:
        if self.state == FRESH:
            return "No main commit since PR Gate started touches this PR's files"
        if self.state == PENDING:
            return "No PR Gate run on the head commit yet"
        units = {unit for overlap in self.overlaps for unit in overlap.units}
        text = (
            f"main changed {len(units)} path(s) this PR touches after PR Gate "
            "started; update the branch"
        )
        return text[:STATUS_DESCRIPTION_LIMIT]


def unit_of(path: str) -> str:
    """Return the overlap unit of a changed file."""
    if path.endswith(".go") and "/" in path:
        return path.rsplit("/", 1)[0] + "/"
    return path


def evaluate(
    pr_number: int,
    pr_files: list[str],
    gate_started: str | None,
    main_commits: list[MainCommit],
) -> Verdict:
    """Compare the PR's units with every main commit made after the Gate began."""
    if not gate_started:
        return Verdict(PENDING)
    pr_units = {unit_of(path) for path in pr_files}
    overlaps = []
    for commit in main_commits:
        if commit.subject.endswith(f"(#{pr_number})"):
            continue  # the PR's own squash commit
        hit = sorted({unit_of(path) for path in commit.files} & pr_units)
        if hit:
            overlaps.append(Overlap(commit.sha, commit.subject, tuple(hit)))
    state = STALE if overlaps else FRESH
    return Verdict(state, tuple(overlaps), gate_started)


def summary_markdown(pr_number: int, head: str, verdict: Verdict) -> str:
    lines = [f"### Stale Base: {verdict.state}", ""]
    lines.append(f"Pull request #{pr_number}, head `{head[:9]}`.")
    if verdict.gate_started:
        lines.append(f"PR Gate run started {verdict.gate_started}.")
    if verdict.state == STALE:
        lines += ["", "main changed these paths after the run started:", ""]
        for overlap in verdict.overlaps:
            lines.append(f"- `{overlap.sha[:9]}` {overlap.subject}")
            lines += [f"  - `{unit}`" for unit in overlap.units]
        lines += [
            "",
            "Clear it with a new PR Gate on an updated branch, or with Local "
            "evidence for the PR merged onto current main.",
        ]
    elif verdict.state == PENDING:
        lines += ["", "Run this check again once PR Gate has started."]
    return "\n".join(lines) + "\n"


def gh_json(endpoint: str, *args: str):
    result = subprocess.run(
        ["gh", "api", endpoint, *args],
        capture_output=True,
        text=True,
        timeout=GH_TIMEOUT_SECONDS,
        check=True,
    )
    return json.loads(result.stdout or "null")


def gh_pages(endpoint: str) -> list:
    """Collect every page of a list endpoint into one list."""
    result = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", endpoint],
        capture_output=True,
        text=True,
        timeout=GH_TIMEOUT_SECONDS,
        check=True,
    )
    items: list = []
    for page in json.loads(result.stdout or "[]"):
        items.extend(page if isinstance(page, list) else [page])
    return items


def gate_start(repo: str, head: str) -> str | None:
    """Return the start time of the latest PR run on the head commit."""
    runs = gh_json(
        f"repos/{repo}/actions/runs?head_sha={head}&event=pull_request&per_page=50"
    )["workflow_runs"]
    starts = [r["run_started_at"] for r in runs if r["name"] == PR_RUN_NAME]
    return max(starts) if starts else None


def collect(repo: str, pr_number: int) -> tuple[str, Verdict]:
    pull = gh_json(f"repos/{repo}/pulls/{pr_number}")
    head = pull["head"]["sha"]
    base = pull["base"]["ref"]
    started = gate_start(repo, head)
    if not started:
        return head, Verdict(PENDING)
    pr_files = [f["filename"] for f in gh_pages(f"repos/{repo}/pulls/{pr_number}/files?per_page=100")]
    listed = gh_pages(f"repos/{repo}/commits?sha={base}&since={started}&per_page=100")
    commits = []
    for item in listed:
        detail = gh_json(f"repos/{repo}/commits/{item['sha']}")
        commits.append(
            MainCommit(
                item["sha"],
                item["commit"]["message"].split("\n", 1)[0],
                tuple(f["filename"] for f in detail.get("files", [])),
            )
        )
    return head, evaluate(pr_number, pr_files, started, commits)


def publish_status(repo: str, head: str, verdict: Verdict) -> None:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    run_id = os.environ.get("GITHUB_RUN_ID")
    payload = {
        "state": STATE_TO_STATUS[verdict.state],
        "context": STATUS_CONTEXT,
        "description": verdict.description(),
    }
    if run_id:
        payload["target_url"] = f"{server}/{repo}/actions/runs/{run_id}"
    subprocess.run(
        ["gh", "api", f"repos/{repo}/statuses/{head}", "--method", "POST", "--input", "-"],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=GH_TIMEOUT_SECONDS,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--publish", action="store_true", help="post the commit status")
    parser.add_argument("--summary", type=Path, help="write a Markdown summary here")
    args = parser.parse_args(argv)

    head, verdict = collect(args.repo, args.pr)
    text = summary_markdown(args.pr, head, verdict)
    print(text, end="")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text)
    if args.publish:
        publish_status(args.repo, head, verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
