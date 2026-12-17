#!/usr/bin/env python3
"""Report whether main moved under a pull request's PR Gate run.

The PR Gate that passed for the head commit tested the PR merged onto one main
commit, recorded as base_sha in that run's ci-plan artifact. A main commit that
lands after that base and touches the PR's files or Go packages was never tested
together with the PR. The merge queue covers this by testing on a draft pull
request built on current main; a manual merge does not.

The base comes from the passing Gate itself. A newer run that is queued, failed,
skipped, or re-run for another event says nothing about what the passing Gate
tested. When the passing Gate or its base cannot be found, the result is
PENDING rather than a guess.

A Go file overlaps by package (its directory); any other file overlaps by path.
When the API lists fewer files than a commit or the PR changed, the comparison
is incomplete, so that commit counts as an overlap instead of being skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GATE_CHECK = "PR Gate"
# The Gate check's external_id is semantic-router-ci:<pr>:<run id>:<attempt>.
GATE_EXTERNAL_ID = re.compile(r"semantic-router-ci:(\d+):(\d+):(\d+)")
PLAN_ARTIFACT = "ci-plan"
SHA = re.compile(r"[0-9a-f]{40}")
STATUS_CONTEXT = "Stale Base"
GH_TIMEOUT_SECONDS = 60
STATUS_DESCRIPTION_LIMIT = 140
# GitHub lists at most this many files for one commit or pull request.
API_FILE_CAP = 3000
TOO_MANY_FILES = "(more files than the API lists)"
FRESH = "FRESH"
STALE = "STALE"
PENDING = "PENDING"
STATE_TO_STATUS = {FRESH: "success", STALE: "failure", PENDING: "pending"}
NO_GATE = "no passing PR Gate on the head commit"
NO_PLAN = "the passing Gate's plan is not available"
NO_BASE = "the Gate's base is not an ancestor of the target branch"


@dataclass(frozen=True)
class MainCommit:
    sha: str
    subject: str
    files: tuple[str, ...]
    truncated: bool = False  # the API listed fewer files than the commit changed


@dataclass(frozen=True)
class Overlap:
    sha: str
    subject: str
    units: tuple[str, ...]


@dataclass(frozen=True)
class Verdict:
    state: str
    overlaps: tuple[Overlap, ...] = ()
    base_sha: str | None = None
    reason: str = ""  # why a PENDING result could not be decided

    def description(self) -> str:
        if self.state == FRESH:
            return "No main commit after the Gate's base touches this PR's files"
        if self.state == PENDING:
            return f"Cannot verify the main the Gate tested: {self.reason}"[
                :STATUS_DESCRIPTION_LIMIT
            ]
        units = {unit for overlap in self.overlaps for unit in overlap.units}
        text = (
            f"main changed {len(units)} path(s) this PR touches after the "
            "Gate's base; update the branch"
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
    base_sha: str | None,
    main_commits: list[MainCommit],
    pr_files_truncated: bool = False,
) -> Verdict:
    """Compare the PR's units with every main commit made after the Gate's base."""
    if not base_sha:
        return Verdict(PENDING, reason=NO_GATE)
    pr_units = {unit_of(path) for path in pr_files}
    overlaps = []
    for commit in main_commits:
        if commit.subject.endswith(f"(#{pr_number})"):
            continue  # the PR's own squash commit
        if commit.truncated or pr_files_truncated:
            overlaps.append(Overlap(commit.sha, commit.subject, (TOO_MANY_FILES,)))
            continue
        hit = sorted({unit_of(path) for path in commit.files} & pr_units)
        if hit:
            overlaps.append(Overlap(commit.sha, commit.subject, tuple(hit)))
    state = STALE if overlaps else FRESH
    return Verdict(state, tuple(overlaps), base_sha)


def summary_markdown(pr_number: int, head: str, verdict: Verdict) -> str:
    lines = [f"### Stale Base: {verdict.state}", ""]
    lines.append(f"Pull request #{pr_number}, head `{head[:9]}`.")
    if verdict.base_sha:
        lines.append(
            f"PR Gate tested the PR merged onto main at `{verdict.base_sha[:9]}`."
        )
    if verdict.state == STALE:
        lines += ["", "main changed these paths after that:", ""]
        for overlap in verdict.overlaps:
            lines.append(f"- `{overlap.sha[:9]}` {overlap.subject}")
            lines += [f"  - `{unit}`" for unit in overlap.units]
        lines += [
            "",
            "Clear it with a new PR Gate on an updated branch, or with Local "
            "evidence for the PR merged onto current main.",
        ]
    elif verdict.state == PENDING:
        lines += [
            "",
            f"Cannot verify the main the Gate tested: {verdict.reason}. Run this "
            "check again once a passing PR Gate exists for the head commit.",
        ]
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
    """Collect every page of an endpoint into one list.

    A list endpoint contributes its items; an object endpoint (a commit or a
    comparison, whose lists are paginated) contributes one object per page.
    """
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


def passing_gate_run(checks: list[dict], pr_number: int) -> int | None:
    """Return the run id of the latest passing PR Gate for this pull request.

    Only a successful Gate check says a revision qualified, and its external_id
    names the run that produced it. A newer failed, neutral, or pending Gate
    check does not replace an earlier pass.
    """
    best: tuple[str, int] | None = None
    for check in checks:
        if check.get("name") != GATE_CHECK or check.get("conclusion") != "success":
            continue
        match = GATE_EXTERNAL_ID.fullmatch(check.get("external_id") or "")
        if not match or int(match[1]) != pr_number:
            continue
        candidate = (check.get("completed_at") or "", int(match[2]))
        if best is None or candidate > best:
            best = candidate
    return best[1] if best else None


def read_plan(repo: str, run_id: int) -> dict | None:
    """Download the run's ci-plan artifact, or return None when it is gone."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [
                "gh",
                "run",
                "download",
                str(run_id),
                "--repo",
                repo,
                "-n",
                PLAN_ARTIFACT,
                "-D",
                tmp,
            ],
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0:
            return None
        try:
            plan = json.loads((Path(tmp) / "plan.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return plan if isinstance(plan, dict) else None


def gate_base(plan: dict | None) -> str | None:
    """Return the main commit the Gate's test merge was based on."""
    base = (plan or {}).get("base_sha")
    return base if isinstance(base, str) and SHA.fullmatch(base) else None


def commits_after(repo: str, base_sha: str, target: str) -> list[dict] | None:
    """List the target-branch commits after base_sha, or None if it cannot be done.

    Only an ahead or identical comparison means base_sha is an ancestor of the
    target. Any other status says nothing reliable about what is untested.
    """
    pages = gh_pages(f"repos/{repo}/compare/{base_sha}...{target}?per_page=100")
    if not pages or pages[0].get("status") not in {"ahead", "identical"}:
        return None
    return [commit for page in pages for commit in page.get("commits", [])]


def paths_of(listed: list[dict]) -> list[str]:
    """Return every path a file list touches; a rename also touches the old path."""
    names: list[str] = []
    for item in listed:
        names.append(item["filename"])
        if item.get("previous_filename"):
            names.append(item["previous_filename"])
    return names


def fetch_commit(repo: str, item: dict) -> MainCommit:
    pages = gh_pages(f"repos/{repo}/commits/{item['sha']}")
    listed = [f for page in pages for f in page.get("files", [])]
    return MainCommit(
        item["sha"],
        item["commit"]["message"].split("\n", 1)[0],
        tuple(paths_of(listed)),
        truncated=len(listed) >= API_FILE_CAP,
    )


def fetch_pr_files(repo: str, pr_number: int, changed: int) -> tuple[list[str], bool]:
    """Return the PR's file names and whether the list is incomplete.

    changed is the file count the pull request itself reports; fewer listed
    files than that, or a list at the API cap, means some files are missing.
    """
    listed = gh_pages(f"repos/{repo}/pulls/{pr_number}/files?per_page=100")
    return paths_of(listed), len(listed) < changed or len(listed) >= API_FILE_CAP


def collect(repo: str, pr_number: int) -> tuple[str, Verdict]:
    pull = gh_json(f"repos/{repo}/pulls/{pr_number}")
    head = pull["head"]["sha"]
    checks = gh_json(
        f"repos/{repo}/commits/{head}/check-runs"
        "?check_name=PR%20Gate&filter=all&per_page=100"
    )["check_runs"]
    run_id = passing_gate_run(checks, pr_number)
    if run_id is None:
        return head, Verdict(PENDING, reason=NO_GATE)
    base = gate_base(read_plan(repo, run_id))
    if base is None:
        return head, Verdict(PENDING, reason=NO_PLAN)
    try:
        listed = commits_after(repo, base, pull["base"]["ref"])
    except subprocess.CalledProcessError:
        listed = None
    if listed is None:
        return head, Verdict(PENDING, reason=NO_BASE)
    pr_files, pr_truncated = fetch_pr_files(repo, pr_number, pull["changed_files"])
    commits = [fetch_commit(repo, item) for item in listed]
    return head, evaluate(pr_number, pr_files, base, commits, pr_truncated)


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
        [
            "gh",
            "api",
            f"repos/{repo}/statuses/{head}",
            "--method",
            "POST",
            "--input",
            "-",
        ],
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
