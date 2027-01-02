"""Observe a narrower Recipe Preview matrix without changing qualification."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from manual_ci import GitHubClient, ManualCIError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from recipes.tools import build  # noqa: E402

COMPARE_LIMIT = 300  # The compare API only returns files on the first page.
PAGE_SIZE = 100
INPUTS = ("recipe.yaml", "probes.yaml", "recipe.dsl", "README.md")
ERRORS = (
    ManualCIError,
    OSError,
    subprocess.SubprocessError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    yaml.YAMLError,
)


class FullMatrixError(ValueError):
    """The comparison is valid but cannot localize this change."""


def effective_bundle(rid: str, files: dict[str, bytes]) -> tuple:
    """Use the same default style, reader and composer as build.bundles."""
    tree = build.compose.Recipes()
    recipe = yaml.safe_load(files["recipe.yaml"])
    if recipe["id"] != rid:
        raise FullMatrixError("changed recipe identity")
    tree.routing[rid] = recipe
    probes = yaml.safe_load(files["probes.yaml"])
    style = recipe["packs"]["default"]
    reader = probes["reader"]
    model = reader["decision_model"]
    name = f"{rid}-{style}"
    config = tree.compose(rid, style, model, reader["platform"])
    return (
        name,
        build.compose.render(config),
        tree.decision_model(model),
        build.metadata(recipe, name, style),
        probes,
        files["recipe.dsl"],
        files["README.md"],
    )


def changed_bundles(client, repo, base, files):
    changes = {}
    for change in files:
        path = change["filename"]
        if change["status"] == "renamed" or "previous_filename" in change:
            raise FullMatrixError("renamed input")
        if path.startswith(("bench/", "website/docs/", "website/i18n/")):
            continue
        if change["status"] != "modified":
            raise FullMatrixError("changed topology")
        if re.fullmatch(r"recipes/harnesses/[\w.-]+\.yaml", path):
            continue
        match = re.fullmatch(r"recipes/routing/([a-z][a-z0-9.-]*)/([^/]+)", path)
        if not match or match[2] not in INPUTS:
            # This includes shared packs, catalog, model pins, runtime and planner.
            raise FullMatrixError("shared or unknown dependency")
        changes.setdefault(match[1], set()).add(match[2])

    result = {}
    for rid, modified in changes.items():
        folder = Path("recipes/routing") / rid
        current = {name: (ROOT / folder / name).read_bytes() for name in INPUTS}
        # Only unchanged dependencies are read from the checked-out merge for both sides.
        previous = current.copy()
        for name in modified:
            path = (folder / name).as_posix()
            item = client.request(f"{repo}/contents/{path}?ref={base}")
            if item["encoding"] != "base64":
                raise ValueError("missing base input")
            previous[name] = base64.b64decode(
                "".join(item["content"].split()), validate=True
            )
        old = effective_bundle(rid, previous)
        new = effective_bundle(rid, current)
        if old[0] != new[0]:
            raise FullMatrixError("changed bundle identity")
        result[new[0]] = old != new
    return result


def propose(client, repo, base, merge, matrix):
    def full(reason):
        return {row["shard"]: (True, reason) for row in matrix}

    try:
        data = client.request(f"{repo}/compare/{base}...{merge}?per_page=1")
        if (
            data["base_commit"]["sha"] != base
            or data["merge_base_commit"]["sha"] != base
            or data["status"] != "ahead"
            or not 0 < len(data["files"]) < COMPARE_LIMIT
        ):
            return full("uncertain comparison")
        changes = changed_bundles(client, repo, base, data["files"])
        members = set()
        decisions = {}
        for row in matrix:
            names = row["recipes"].split(",")
            if row["source"] != "recipes" or not all(names):
                return full("unknown source")
            members.update(names)
            changed = any(changes.get(name) for name in names)
            reason = (
                "effective inputs changed" if changed else "effective inputs unchanged"
            )
            decisions[row["shard"]] = changed, reason
        if changes.keys() - members:
            return full("unmapped recipe")
        return decisions
    except FullMatrixError as reason:
        return full(str(reason))
    except ERRORS:
        return full("unavailable or incomplete inputs")


def attempt_jobs(client, repo, run, attempt):
    jobs = []
    for page in range(1, 11):
        result = client.request(
            f"{repo}/actions/runs/{run}/attempts/{attempt}/jobs?per_page={PAGE_SIZE}&page={page}"
        )
        jobs.extend(result["jobs"])
        if len(jobs) == result["total_count"]:
            return jobs
        if len(result["jobs"]) < PAGE_SIZE:
            break
    return []


def render(choices, jobs):
    lines = [
        "## Recipe Preview impact estimate",
        "",
        "All Preview shards remain scheduled. No checks depend on this estimate.",
        "",
        "| Shard | Proposal | Reason | Observed | Runner seconds |",
        "| --- | --- | --- | --- | ---: |",
    ]
    outside = incomplete = seconds = 0
    for shard, (keep, reason) in choices.items():
        name = f"CI / Tests / Conformance / Recipes / Preview ({shard})"
        matches = [job for job in jobs if job["name"] == name]
        job = matches[0] if len(matches) == 1 else {}
        outcome = job.get("conclusion") if job.get("status") == "completed" else None
        elapsed = None
        if job.get("started_at") and job.get("completed_at"):
            end = datetime.fromisoformat(job["completed_at"].replace("Z", "+00:00"))
            start = datetime.fromisoformat(job["started_at"].replace("Z", "+00:00"))
            elapsed = int((end - start).total_seconds())
        if outcome not in {"success", "failure"} or elapsed is None:
            incomplete += 1
        if not keep:
            outside += int(outcome == "failure")
            if outcome == "success":
                seconds += elapsed or 0
        lines.append(
            f"| {shard} | {'keep' if keep else 'omit'} | {reason} | {outcome or 'unknown'} | "
            f"{elapsed if elapsed is not None else '-'} |"
        )
    return "\n".join(
        [
            *lines,
            "",
            f"- Failures outside selection: {outside}",
            f"- Incomplete observations: {incomplete}",
            f"- Successful runner-seconds outside selection: {seconds}",
        ]
    )


def main():
    start = time.monotonic()
    client = GitHubClient()
    client.retry_budget = 0  # Never delay the report to retry optional observations.
    repo = "repos/" + os.environ["GITHUB_REPOSITORY"]
    base, merge = os.environ["BASE_SHA"], os.environ["GITHUB_SHA"]
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    matrix = json.loads(os.environ["MATRIX"])["include"]
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        == merge
    ):
        choices = propose(client, repo, base, merge, matrix)
    else:
        choices = {row["shard"]: (True, "checkout mismatch") for row in matrix}
    try:
        jobs = attempt_jobs(client, repo, run, attempt)
    except ERRORS:
        jobs = []
    summary = render(choices, jobs)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
        print(summary, file=stream)
        print(
            f"- Base {base}, tested {merge}, run {run}, attempt {attempt}", file=stream
        )
        print(f"- Analysis took {time.monotonic() - start:.2f} s", file=stream)


if __name__ == "__main__":
    main()
