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
A main commit also overlaps when it changes a Router package that the PR's
packages import, read from go list on the trusted main checkout, or the go.mod
or go.sum of a module the PR's Go files belong to. Imports the PR adds to
Router Go files are read from its diff and join that graph; files Go ignores
add none. When the graph is needed but cannot be loaded, or GitHub sent no
diff for a changed Router Go file, an overlap found anyway is still STALE and
no overlap is PENDING, never FRESH.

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
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from core_test_selection import COMPILED_SUFFIXES, MODULE_PATH, load_graph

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
NO_GRAPH = "the Go package graph could not be loaded"
NO_DIFF = (
    "GitHub sent no diff for a changed Router Go file, so the imports it adds "
    "are unknown"
)
RETRY_AFTER_GATE = (
    "Run Stale Base again once a passing PR Gate exists for the head commit."
)
PENDING_STEPS = {
    NO_GRAPH: (
        "Run Stale Base again; if it stays PENDING, its run log names the error "
        "from loading the Go package graph."
    ),
    # A rerun sees the same omitted diff; a Gate on current main has no base
    # for main to move past.
    NO_DIFF: (
        "Update the branch so PR Gate reruns on current main, or post Local "
        "evidence for the PR merged onto current main."
    ),
}
# A change to either file changes how every package of its module builds.
GO_MODULE_FILES = frozenset({"go.mod", "go.sum"})
# The checkout of trusted main whose Router package graph is read.
REPO_ROOT = Path(__file__).resolve().parents[2]
# go list may download the module's dependencies on a cold cache: a few seconds
# warm, about 7 minutes cold on a slow link. Both workflows stop after 10
# minutes; this leaves about 2 for the API reads and the status. collect logs
# each load time so this bound can be set from real runs.
GRAPH_TIMEOUT_SECONDS = 480
GRAPH_ERRORS = (OSError, ValueError, KeyError, subprocess.SubprocessError)


@dataclass(frozen=True)
class MainCommit:
    sha: str
    subject: str
    files: tuple[str, ...]
    truncated: bool = False  # the API listed fewer files than the commit changed


@dataclass(frozen=True)
class PrImports:
    """What the PR's diff says about the Router imports it adds."""

    # changed Router Go file -> import paths its diff adds
    added: Mapping[str, frozenset[str]]
    # changed Router Go files GitHub listed without a diff
    unlisted: tuple[str, ...] = ()


NO_IMPORTS = PrImports({})


@dataclass(frozen=True)
class PullFiles:
    paths: list[str]  # every path the PR touches, both sides of a rename
    truncated: bool  # the API listed fewer files than the PR changed
    imports: PrImports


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
            return (
                "No main commit after the Gate's base touches this PR's files "
                "or the Go packages they import"
            )
        if self.state == PENDING:
            return f"Cannot verify the main the Gate tested: {self.reason}"[
                :STATUS_DESCRIPTION_LIMIT
            ]
        # A hit reads "<unit>" or "<unit> (<why>)"; count each PR unit once.
        units = {
            unit.split(" (", 1)[0]
            for overlap in self.overlaps
            for unit in overlap.units
        }
        text = (
            f"main changed {len(units)} of this PR's path(s) or their Go "
            "dependencies after the Gate's base; update the branch"
        )
        return text[:STATUS_DESCRIPTION_LIMIT]


def pending_step(reason: str) -> str:
    """What to do about a PENDING result with this reason."""
    return PENDING_STEPS.get(reason, RETRY_AFTER_GATE)


def unit_of(path: str) -> str:
    """Return the overlap unit of a changed file."""
    if path.endswith(".go") and "/" in path:
        return path.rsplit("/", 1)[0] + "/"
    return path


def _directory_unit(path: str) -> str:
    return f"{PurePosixPath(path).parent.as_posix()}/"


def _go_ignores(path: str) -> bool:
    """Whether the go tool skips this path when it builds packages.

    It ignores files and directories whose names start with "_" or ".", and
    directories named testdata. go:embed can still name such a file, which go
    list then reports under EmbedFiles; callers check that first.
    """
    parts = PurePosixPath(path).parts
    return "testdata" in parts[:-1] or any(p.startswith(("_", ".")) for p in parts)


# One import spec in a line's code, comments removed and split at semicolons:
# an optional `import` keyword, an optional ( that opens a group, an optional
# name (an identifier, `_` or `.`), the path as an interpreted or raw string,
# then an optional ) that closes a group. gofmt keeps a group's ( or ) on a
# spec's line, as in `_ "p" /* why */)`, and Go lets the tokens touch, as in
# import"fmt". A string list element keeps its trailing comma under gofmt, so
# it does not match; the last argument of a call can end in ), and matching it
# only adds an edge. Escapes inside an interpreted string are not decoded: that
# is legal Go, but gofmt never writes an import path that way.
_IMPORT_SPEC = re.compile(
    r"""^\s*(?:import\s*)?(?:\(\s*)?(?:(?:[^\W\d]\w*|\.)\s*)?"""
    r"""(?:"([^"\\]*)"|`([^`]*)`)\s*\)?\s*$"""
)


def _code_of(line: str) -> str:
    """Return one line of Go, read as code from its start, with its comments
    replaced by spaces.

    Go treats a comment as whitespace wherever whitespace may appear, so
    `import /* why */ _ "p"` is an import spec. String literals are kept as
    they are, including a // or /* inside one. An unclosed /* runs to the end
    of the line.
    """
    out: list[str] = []
    quote = ""
    i = 0
    while i < len(line):
        char, pair = line[i], line[i : i + 2]
        if quote:
            if char == "\\" and quote == '"':
                out.append(line[i : i + 2])
                i += 2
                continue
            out.append(char)
            quote = "" if char == quote else quote
            i += 1
        elif char in '"`':
            quote = char
            out.append(char)
            i += 1
        elif pair == "//":
            break
        elif pair == "/*":
            end = line.find("*/", i + 2)
            if end < 0:
                break
            out.append(" ")
            i = end + 2
        else:
            out.append(char)
            i += 1
    return "".join(out)


def _code_readings(line: str) -> tuple[str, ...]:
    """Return each way one line of Go can read as code, comments removed.

    Only this line is seen, so it may begin inside a block comment opened on
    an earlier line. A quote in that comment's text starts no string, and its
    first */ closes it, so a line holding */ also reads as the code after
    that */. A line wholly inside a longer comment can still look like a
    spec; that only adds an edge.
    """
    end = line.find("*/")
    if end < 0:
        return (_code_of(line),)
    return (_code_of(line), _code_of(line[end + 2 :]))


def added_import_paths(patch: str) -> frozenset[str]:
    """Return the import paths on the lines a unified diff adds.

    Each reading of a line is split at semicolons, so a one-line group such
    as import ("a"; "b") gives both paths. The go toolchain rejects ; in an
    import path, so the split never cuts one. Over-matching only adds an edge
    to the graph, so it can make a result STALE but never FRESH;
    GoGraph.with_imports keeps only paths that name a package on main.
    """
    found = set()
    for line in patch.splitlines():
        if not line.startswith("+"):
            continue
        for code in _code_readings(line[1:].rstrip("\r")):
            for spec in code.split(";"):
                match = _IMPORT_SPEC.match(spec)
                if match:
                    found.add(match[1] if match[1] is not None else match[2])
    return frozenset(found)


def _frozen(edges: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    return {package: frozenset(others) for package, others in edges.items()}


@dataclass(frozen=True)
class GoGraph:
    """Router packages and the packages that import them, from go list on main.

    A package is named by its unit (see unit_of): its repo-relative directory
    with a trailing slash. Imports from outside the module are left out.
    """

    packages: frozenset[str]
    # package -> packages whose non-test code imports it
    importers: Mapping[str, frozenset[str]]
    # package -> packages whose tests (internal or external) import it
    test_importers: Mapping[str, frozenset[str]]
    # repo-relative files compiled into a non-test package through go:embed
    embedded: frozenset[str]
    # import path -> package, for every package in the module
    import_units: Mapping[str, str]

    @classmethod
    def from_records(cls, root: Path, records: Iterable[dict]) -> GoGraph:
        """Build the graph from go list -json records.

        Raises KeyError for a record without ImportPath or Dir, and ValueError
        for a package directory outside root.
        """
        records = list(records)
        units = {
            record["ImportPath"]: Path(record["Dir"]).relative_to(root).as_posix() + "/"
            for record in records
        }
        importers: dict[str, set[str]] = {}
        test_importers: dict[str, set[str]] = {}
        embedded: set[str] = set()
        for record in records:
            unit = units[record["ImportPath"]]
            for field, edges in (
                ("Imports", importers),
                ("TestImports", test_importers),
                ("XTestImports", test_importers),
            ):
                for dependency in record.get(field) or ():
                    target = units.get(dependency)
                    # An external test package imports its own package.
                    if target is not None and target != unit:
                        edges.setdefault(target, set()).add(unit)
            embedded.update(f"{unit}{name}" for name in record.get("EmbedFiles") or ())
        return cls(
            packages=frozenset(units.values()),
            importers=_frozen(importers),
            test_importers=_frozen(test_importers),
            embedded=frozenset(embedded),
            import_units=units,
        )

    def with_imports(self, added: Mapping[str, Iterable[str]]) -> GoGraph:
        """Return this graph plus the import edges a PR's diff adds.

        added maps a changed Go file to the import paths its diff adds. The
        file's package is its directory, even one main does not have yet, so
        a package the PR creates is covered. Import paths main has no package
        for are dropped: they are external, or new in the PR, and main changed
        neither. A *_test.go file adds a test edge, any other file an import
        edge, as in from_records. Files Go ignores add nothing. This graph is
        left unchanged.
        """
        importers = {k: set(v) for k, v in self.importers.items()}
        test_importers = {k: set(v) for k, v in self.test_importers.items()}
        for path in sorted(added):
            if not path.endswith(".go") or _go_ignores(path):
                continue
            importer = _directory_unit(path)
            edges = test_importers if path.endswith("_test.go") else importers
            for import_path in added[path]:
                target = self.import_units.get(import_path)
                if target is not None and target != importer:
                    edges.setdefault(target, set()).add(importer)
        return replace(
            self, importers=_frozen(importers), test_importers=_frozen(test_importers)
        )

    def package_of(self, path: str) -> str | None:
        """Return the package a changed file belongs to, or None.

        A Go file belongs only to its own directory, so a file of a deleted
        package is not pinned on a parent package. Any other file, and a Go
        file the toolchain ignores (under testdata, or named with a leading
        "_" or "."), belongs to the nearest package directory above it.
        """
        if path.endswith(".go") and not _go_ignores(path):
            unit = _directory_unit(path)
            return unit if unit in self.packages else None
        directory = PurePosixPath(path).parent
        while directory.as_posix() != ".":
            unit = f"{directory.as_posix()}/"
            if unit in self.packages:
                return unit
            directory = directory.parent
        return None

    def spreads(self, path: str) -> bool:
        """Whether a change to this file reaches the packages that import its own.

        True for a file built into a non-test package: an embedded file, or a
        non-test Go, assembly, C or syso file directly in a package directory.
        Matching by suffix rather than go list's per-platform file lists keeps
        a file built only for another platform, such as *_arm64.s, in scope.
        A *_test.go file, a test-only embed and a file Go ignores never reach
        importers. Embedded files are checked first: go:embed can name a file
        Go otherwise ignores, such as _defaults.json or testdata/x.txt.
        """
        if path in self.embedded:
            return True
        if path.endswith("_test.go") or _go_ignores(path):
            return False
        return (
            path.endswith(COMPILED_SUFFIXES) and _directory_unit(path) in self.packages
        )

    def dependents(self, seeds: Iterable[str]) -> dict[str, str]:
        """Map every package a change to seeds can affect to the seed reaching it.

        Each seed maps to itself. The import closure is walked first, to a
        fixed point; only then does each package in it add the packages whose
        tests import it, one step and no further. A package's tests importing
        D do not put D into what that package's own importers build. Walking
        both kinds of edge with one visited set could reach a package through
        a test edge first and never expand its importers, which would miss a
        real dependency.
        """
        reached: dict[str, str] = {}
        queue: deque[str] = deque()
        for seed in sorted(set(seeds)):
            reached[seed] = seed
            queue.append(seed)
        while queue:
            package = queue.popleft()
            for importer in sorted(self.importers.get(package, ())):
                if importer not in reached:
                    reached[importer] = reached[package]
                    queue.append(importer)
        for package in tuple(reached):
            for tester in sorted(self.test_importers.get(package, ())):
                reached.setdefault(tester, reached[package])
        return reached


def _is_own_commit(commit: MainCommit, pr_number: int) -> bool:
    """Whether this main commit is the PR's own squash commit."""
    return commit.subject.endswith(f"(#{pr_number})")


def _units(path: str, graph: GoGraph | None) -> set[str]:
    """The units a changed file overlaps by: its own, plus its Go package."""
    units = {unit_of(path)}
    package = graph.package_of(path) if graph else None
    if package:
        units.add(package)
    return units


def _hits(
    files: tuple[str, ...],
    pr_files: list[str],
    pr_units: set[str],
    graph: GoGraph | None,
) -> tuple[str, ...]:
    """Name each PR unit a main commit's files reach, once, by the closest link.

    A shared unit beats a dependency, which beats a module file change.
    """
    hits: dict[str, str] = {}
    shared = set().union(*(_units(path, graph) for path in files)) & pr_units
    for unit in shared:
        hits[unit] = unit
    if graph:
        seeds = {
            package
            for path in files
            if graph.spreads(path) and (package := graph.package_of(path))
        }
        reached = graph.dependents(seeds)
        for unit in pr_units & reached.keys():
            hits.setdefault(unit, f"{unit} (depends on {reached[unit]})")
    for module_file in sorted(
        path for path in files if PurePosixPath(path).name in GO_MODULE_FILES
    ):
        directory = PurePosixPath(module_file).parent.as_posix()
        prefix = "" if directory == "." else f"{directory}/"
        for path in pr_files:
            if path.endswith(".go") and path.startswith(prefix):
                unit = unit_of(path)
                hits.setdefault(unit, f"{unit} ({module_file} changed)")
    return tuple(hits[unit] for unit in sorted(hits))


def evaluate(
    pr_number: int,
    pr_files: list[str],
    base_sha: str | None,
    main_commits: list[MainCommit],
    pr_files_truncated: bool = False,
    *,
    graph: GoGraph | None = None,
    graph_unavailable: bool = False,
    pr_imports: PrImports | None = None,
) -> Verdict:
    """Compare the PR's units with every main commit made after the Gate's base.

    A main commit overlaps the PR when it changes a unit the PR changes, a Go
    package the PR's packages import (given graph), or the go.mod or go.sum
    of a module the PR's Go files belong to. The imports the PR's own diff
    adds (pr_imports) join main's graph first.

    Without an overlap the result is not FRESH when it cannot be ruled out:
    graph_unavailable says the graph was needed but could not be loaded, and
    a changed Router Go file without a diff may import any package a main
    commit changed in a way that reaches importers. Both give PENDING.
    """
    if not base_sha:
        return Verdict(PENDING, reason=NO_GATE)
    if graph is not None and pr_imports is not None:
        graph = graph.with_imports(pr_imports.added)
    pr_units = set().union(*(_units(path, graph) for path in pr_files))
    compared = [c for c in main_commits if not _is_own_commit(c, pr_number)]
    overlaps = []
    for commit in compared:
        if commit.truncated or pr_files_truncated:
            overlaps.append(Overlap(commit.sha, commit.subject, (TOO_MANY_FILES,)))
            continue
        hit = _hits(commit.files, pr_files, pr_units, graph)
        if hit:
            overlaps.append(Overlap(commit.sha, commit.subject, hit))
    if overlaps:
        return Verdict(STALE, tuple(overlaps), base_sha)
    if graph_unavailable:
        return Verdict(PENDING, base_sha=base_sha, reason=NO_GRAPH)
    # spreads() is true only for Router files that reach importers, the only
    # changes an import hidden in a Router Go file can pick up.
    if (
        graph is not None
        and pr_imports is not None
        and pr_imports.unlisted
        and any(graph.spreads(path) for commit in compared for path in commit.files)
    ):
        return Verdict(PENDING, base_sha=base_sha, reason=NO_DIFF)
    return Verdict(FRESH, base_sha=base_sha)


def summary_markdown(pr_number: int, head: str, verdict: Verdict) -> str:
    lines = [f"### Stale Base: {verdict.state}", ""]
    lines.append(f"Pull request #{pr_number}, head `{head[:9]}`.")
    if verdict.base_sha:
        lines.append(
            f"PR Gate tested the PR merged onto main at `{verdict.base_sha[:9]}`."
        )
    if verdict.state == STALE:
        lines += [
            "",
            "main changed these paths, or Go packages they import, after that:",
            "",
        ]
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
            f"Cannot verify the main the Gate tested: {verdict.reason}. "
            + pending_step(verdict.reason),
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


def pr_imports_of(listed: list[dict]) -> PrImports:
    """Read the imports each changed Router Go file's diff adds.

    Only Go files under the Router module that Go builds count, and a removed
    file adds nothing. GitHub omits the patch of a large diff: such a file is
    unlisted unless it adds no line at all, like a pure rename, whose old
    path's package already counts as a PR unit. A missing addition count is
    taken as a change.
    """
    added: dict[str, frozenset[str]] = {}
    unlisted: list[str] = []
    for item in listed:
        path = item["filename"]
        if (
            not path.startswith(f"{MODULE_PATH}/")
            or not path.endswith(".go")
            or _go_ignores(path)
            or item.get("status") == "removed"
        ):
            continue
        if item.get("patch") is not None:
            added[path] = added_import_paths(item["patch"])
        elif (item.get("additions") is None) or item["additions"] > 0:
            unlisted.append(path)
    return PrImports(added, tuple(sorted(unlisted)))


def fetch_pr_files(repo: str, pr_number: int, changed: int) -> PullFiles:
    """Return the PR's files, whether the list is incomplete, and their imports.

    changed is the file count the pull request itself reports; fewer listed
    files than that, or a list at the API cap, means some files are missing.
    """
    listed = gh_pages(f"repos/{repo}/pulls/{pr_number}/files?per_page=100")
    return PullFiles(
        paths_of(listed),
        len(listed) < changed or len(listed) >= API_FILE_CAP,
        pr_imports_of(listed),
    )


def needs_graph(
    pr_number: int,
    pr_files: list[str],
    main_commits: list[MainCommit],
    pr_files_truncated: bool = False,
) -> bool:
    """Whether the Router package graph can change the verdict.

    Only when both the PR and a main commit that evaluate compares file by file
    change something under the Router module. Any file kind counts, since an
    embedded file or testdata can have any extension.
    """
    prefix = f"{MODULE_PATH}/"
    if pr_files_truncated or not any(p.startswith(prefix) for p in pr_files):
        return False
    return any(
        not _is_own_commit(commit, pr_number)
        and not commit.truncated
        and any(path.startswith(prefix) for path in commit.files)
        for commit in main_commits
    )


def load_router_graph() -> GoGraph:
    """Read the Router package graph of the trusted main checkout.

    Raises one of GRAPH_ERRORS when go is missing, go list fails or times out,
    or its output is incomplete or malformed.
    """
    records = load_graph(REPO_ROOT, dict(os.environ), timeout=GRAPH_TIMEOUT_SECONDS)
    return GoGraph.from_records(REPO_ROOT, records)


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
    pull_files = fetch_pr_files(repo, pr_number, pull["changed_files"])
    pr_files, pr_truncated = pull_files.paths, pull_files.truncated
    commits = [fetch_commit(repo, item) for item in listed]
    if pull_files.imports.unlisted:
        print(
            f"GitHub sent no diff for {len(pull_files.imports.unlisted)} changed "
            "Router Go file(s): " + ", ".join(pull_files.imports.unlisted),
            file=sys.stderr,
        )
    graph, unavailable = None, False
    if needs_graph(pr_number, pr_files, commits, pr_truncated):
        started = time.monotonic()
        try:
            graph = load_router_graph()
        except GRAPH_ERRORS as error:
            detail = (getattr(error, "stderr", None) or "").strip()
            print(
                f"Go package graph unavailable after "
                f"{time.monotonic() - started:.1f}s of {GRAPH_TIMEOUT_SECONDS}s: "
                f"{type(error).__name__}: {error}" + (f"\n{detail}" if detail else ""),
                file=sys.stderr,
            )
            unavailable = True
        else:
            print(
                f"Go package graph loaded in {time.monotonic() - started:.1f}s "
                f"of {GRAPH_TIMEOUT_SECONDS}s",
                file=sys.stderr,
            )
    return head, evaluate(
        pr_number,
        pr_files,
        base,
        commits,
        pr_truncated,
        graph=graph,
        graph_unavailable=unavailable,
        pr_imports=pull_files.imports,
    )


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
