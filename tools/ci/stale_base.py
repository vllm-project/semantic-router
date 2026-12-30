#!/usr/bin/env python3
"""Report whether main moved under a pull request's qualifying CI run.

The CI run that qualified the head commit, "the Gate" below, tested the PR
merged onto one main commit, recorded as base_sha in that run's ci-plan
artifact. It is named by the head's passing PR Qualification status or, before
the ruleset switch (#7538), its passing PR Gate check. A main commit that
lands after that base and touches the PR's files or Go packages was never tested
together with the PR. The merge queue covers this by testing on a draft pull
request built on current main; a manual merge does not.

The base comes from the passing Gate itself. A newer run that is queued, failed,
skipped, or re-run for another event says nothing about what the passing Gate
tested. When the passing Gate or its base cannot be found, the result is
PENDING rather than a guess. The PR's files are what the checked head commit
changes since its merge base with the Gate's base, compared commit to commit,
so a push while they are read cannot swap in another commit's files.

A Go file Go builds overlaps by package (its directory); any other file, a Go
file Go ignores included, overlaps by path. In the Router, a file also overlaps
by each package it is an input of, on both sides alike: one that compiles it,
embeds it through go:embed, or whose tests read it from testdata or by a path
core_test_selection.INPUTS lists. A README or any other file no Router build or
test reads overlaps only a change to the same path.

A main commit also overlaps when it changes a Router package that the PR's
packages import, read from go list on the trusted main checkout. go list
builds for one platform without the tags CI sets, so the files it leaves out,
and packages only a build tag includes, are read from the checkout and join
the graph as if no constraint applied. A file a package embeds through
go:embed changes that package, even one main deleted while the pattern that
embedded it still matches other files. The imports and go:embed patterns of
each Router Go file the PR changes are read from its copy at the PR head,
through the API, and join that graph; files Go ignores add none. An import of
a Router package main no longer has, as when main deleted or moved it after
the Gate's base, joins at that package's directory, so main's change there
still overlaps.

A go.mod or go.sum change, on either side, overlaps a change to any file of
the same module (the one whose go.mod is nearest above it) that a package
builds or tests: in the Router as the graph tells, elsewhere any file but
documentation. A go.work or go.work.sum change does the same for every module
below it.

The target branch is read once, as a commit, and main commits are compared up
to it. The graph is used only when its checkout is the Gate's base or one of
those commits; a checkout outside that range can lack an import edge that no
compared commit touches. A checkout inside it has every import edge that
matters, since a commit that adds one edits the importing package and so is
compared, but not every go:embed pattern: the file a pattern names can be in
another directory. So each Router Go file the commits after the checkout
change is read through the API, at the last of them, and joins the graph.

When the graph is needed but cannot be loaded or its checkout is outside that
range, the PR head's Go files or main's after the checkout cannot all be read
in time, or a main commit's files cannot be read, an overlap found anyway is
still STALE and no overlap is PENDING, never FRESH. Any other GitHub read that fails after the head is
known gives PENDING, after a short retry for a server error. With --publish,
the status turns pending as soon as the head is read, and again if the check
stops on an error, so a run that times out, is cancelled or fails never
leaves an older result standing.

When the API lists fewer files than a main commit changed, that commit counts
as an overlap instead of being skipped. When it may not list all the PR's
files, an overlap among those listed is still STALE and no overlap is PENDING.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

from core_test_selection import COMPILED_SUFFIXES, INPUTS, MODULE_PATH, load_graph
from manual_ci import GITHUB_ACTIONS_BOT_ID, PR_QUALIFICATION_CONTEXT

GATE_CHECK = "PR Gate"
# The Gate check's external_id is semantic-router-ci:<pr>:<run id>:<attempt>.
GATE_EXTERNAL_ID = re.compile(r"semantic-router-ci:(\d+):(\d+):(\d+)")
# The commit status that replaces the PR Gate check once the ruleset requires
# it (#7538, #9969). The publisher points its target_url at the run attempt
# that qualified the head: manual_ci.qualification_status_url.
QUALIFICATION_CONTEXT = PR_QUALIFICATION_CONTEXT
QUALIFICATION_CREATOR = (GITHUB_ACTIONS_BOT_ID, "github-actions[bot]")
# The only workflow whose runs qualify a pull request.
PR_WORKFLOW = ".github/workflows/pr.yml"
QUALIFICATION_URL = re.compile(
    r"https://github\.com/([^/]+/[^/]+)/actions/runs/(\d+)/attempts/(\d+)"
)
PLAN_ARTIFACT = "ci-plan"
SHA = re.compile(r"[0-9a-f]{40}")
STATUS_CONTEXT = "Stale Base"
GH_TIMEOUT_SECONDS = 60
STATUS_DESCRIPTION_LIMIT = 140
# GitHub lists at most this many files for one commit,
API_FILE_CAP = 3000
# and this many for a comparison of two, without saying how many it left out.
COMPARE_FILE_CAP = 300
TOO_MANY_FILES = "(more files than the API lists)"
FRESH = "FRESH"
STALE = "STALE"
PENDING = "PENDING"
STATE_TO_STATUS = {FRESH: "success", STALE: "failure", PENDING: "pending"}
NO_GATE = "no passing PR Qualification or PR Gate on the head commit"
NO_PLAN = "the passing Gate's plan is not available"
NO_BASE = "the Gate's base is not an ancestor of the target branch"
NO_GRAPH = "the Go package graph could not be loaded"
NO_HEAD_READ = "a changed Router Go file could not be read at the PR head"
NO_HEAD_TIME = "the changed Router Go files at the PR head were not all read in time"
NO_PR_FILES = f"the API lists no more than {COMPARE_FILE_CAP} of the PR's files"
NO_CHECKS_READ = "the head commit's qualifying CI run could not be read"
NO_TARGET = "the target branch's tip could not be read"
NO_COMPARE = "the comparison of the Gate's base with the target could not be read"
NO_PR_FILES_READ = "the PR's changed files could not be read"
NO_COMMIT_READ = "a main commit's files could not be read"
NO_GRAPH_REV = (
    "the main checkout the Go graph is read from is not between the "
    "Gate's base and the target"
)
NO_MAIN_READ = (
    "a Router Go file main changed after the Go graph's checkout could not be read"
)
RETRY_AFTER_GATE = (
    "Run Stale Base again once the head commit has a passing PR Qualification "
    "or PR Gate."
)
# For a limit a rerun meets again. A Gate on current main has no base for main
# to move past, so nothing needs comparing or reading.
UPDATE_BRANCH = (
    "Update the branch so CI reruns on current main, or post Local "
    "evidence for the PR merged onto current main."
)
# For a GitHub read that failed or came back in the wrong shape.
RETRY_READ = (
    "Run Stale Base again; if it stays PENDING, its run log names the "
    "failed GitHub read."
)
# A new run checks out current main, which is the target or close to it.
NEW_RUN = "Run Stale Base again as a new run; a new run checks out current main."
PENDING_STEPS = {
    # A passing Gate exists, but its plan could not be downloaded or had no
    # base: the artifact may have expired, or the download failed.
    NO_PLAN: (
        "If the passing run's ci-plan artifact has expired, re-run CI for the "
        "head commit; otherwise run Stale Base again."
    ),
    NO_GRAPH: (
        "Run Stale Base again; if it stays PENDING, its run log names the error "
        "from loading the Go package graph."
    ),
    NO_HEAD_READ: (
        "Run Stale Base again; if it stays PENDING, its run log names the error "
        "from reading the file."
    ),
    NO_HEAD_TIME: UPDATE_BRANCH,
    NO_PR_FILES: UPDATE_BRANCH,
    NO_CHECKS_READ: RETRY_READ,
    NO_TARGET: RETRY_READ,
    NO_COMPARE: RETRY_READ,
    NO_PR_FILES_READ: RETRY_READ,
    NO_COMMIT_READ: RETRY_READ,
    NO_GRAPH_REV: NEW_RUN,
    NO_MAIN_READ: NEW_RUN,
}
# A change to go.mod or go.sum changes how every package of its module
# builds; to go.work or go.work.sum, every module of the workspace.
GO_MODULE_FILES = frozenset({"go.mod", "go.sum", "go.work", "go.work.sum"})
# The Router entries of core_test_selection.INPUTS: testdata that one
# package's tests read from another package by path, which no import shows.
# Each prefix maps to the units of the packages whose tests read it. Entries
# outside the module are left for a follow-up: they would make many docs
# commits STALE, and need a backtest first.
TEST_READERS = {
    prefix: frozenset(f"{MODULE_PATH}/{reader}/" for reader in readers)
    for prefix, readers in INPUTS.items()
    if prefix.startswith(f"{MODULE_PATH}/")
}
# The checkout of trusted main whose Router package graph is read.
REPO_ROOT = Path(__file__).resolve().parents[2]
# go list may download the module's dependencies on a cold cache: a few seconds
# warm, about 7 minutes cold on a slow link. Both workflows stop after 10
# minutes. The graph load and the PR head reads after it are bounded to leave
# about 90s for the job's setup, the other API reads and the status, so a slow
# run still posts a result. collect logs each load and read time so these
# bounds can be set from real runs.
GRAPH_TIMEOUT_SECONDS = 480
GRAPH_ERRORS = (OSError, ValueError, KeyError, subprocess.SubprocessError)
# Reading the PR head's changed Router Go files, and then main's after the
# graph's checkout, stops after this long in all: a few hundred files at
# GitHub's usual latency. Past it the result is PENDING.
HEAD_READ_SECONDS = 30
# Reads in flight at once: quick for a large PR and far below GitHub's limits
# on concurrent requests.
HEAD_READ_WORKERS = 4
# What a failed read raises: gh missing, failing or timing out, or a reply
# that is not the blob expected.
HEAD_READ_ERRORS = (OSError, ValueError, KeyError, subprocess.SubprocessError)
# A GitHub read that fails or returns an invalid shape. Reads after the
# head are wrapped so a failure becomes a PENDING reason, not a red run.
READ_ERRORS = (
    subprocess.CalledProcessError,
    subprocess.TimeoutExpired,
    ValueError,
    KeyError,
    TypeError,
)
# A read GitHub answers with a server error (HTTP 5xx) is tried again after
# each of these pauses. A 5xx comes back fast; a read that timed out is not
# tried again, since it already used its whole timeout.
RETRY_PAUSES_SECONDS = (2, 5)
# Retries left for the whole run, so an API that keeps failing adds at most
# this many pauses, about 20s, however many reads fail. That fits in the time
# the graph and head read bounds leave for the other reads.
RETRY_BUDGET = 4
# gh prints "gh: Server Error (HTTP 502)" for a JSON error body with a
# message, and "gh: HTTP 502" for any other, as GitHub's HTML 502 and 503
# pages.
_SERVER_ERROR = re.compile(r"\bHTTP 5\d\d\b")
# How long git may take to name the checkout's commit.
GIT_TIMEOUT_SECONDS = 30


class GitReadError(Exception):
    """A GitHub read failed or returned data of the wrong shape."""


class RetryBudget:
    """The retries left for the rest of this run, shared by every read."""

    def __init__(self, retries: int) -> None:
        self.left = retries

    def take(self) -> bool:
        """Use one retry, or return False when none is left."""
        if self.left <= 0:
            return False
        self.left -= 1
        return True


# One process checks one PR. A caller that checks several in one process
# must reset this for each.
RETRIES = RetryBudget(RETRY_BUDGET)


def _server_error(error: BaseException) -> bool:
    """Whether gh failed because GitHub answered with a 5xx."""
    return isinstance(error, subprocess.CalledProcessError) and bool(
        _SERVER_ERROR.search(error.stderr or "")
    )


def _checked(read, validate, what: str = "an endpoint"):
    """Run read, then validate its value.

    A read GitHub answers with a 5xx is tried again after each of
    RETRY_PAUSES_SECONDS while RETRIES has any left. Any other failed read,
    or an invalid shape, is logged with what was read and raises
    GitReadError, so a caller can turn the failure into a PENDING reason
    instead of a red run.
    """
    pauses = iter(RETRY_PAUSES_SECONDS)
    while True:
        try:
            return validate(read())
        except READ_ERRORS as error:
            pause = next(pauses, None)
            if pause is None or not _server_error(error) or not RETRIES.take():
                print(
                    f"GitHub read of {what} failed: {_error_text(error)}",
                    file=sys.stderr,
                )
                raise GitReadError(what) from None
            print(
                f"GitHub read of {what} failed; trying again in {pause}s: "
                + _error_text(error),
                file=sys.stderr,
            )
            time.sleep(pause)


def _check_comparison(value) -> dict:
    """Check a compare API object: a dict whose status is a string, whose
    optional files are a list of dicts with a string filename and whose
    optional commits are a list of dicts with a string sha."""
    if not isinstance(value, dict):
        raise ValueError("comparison is not an object")
    if not isinstance(value.get("status"), str):
        raise ValueError("comparison status is not a string")
    if "files" in value:
        files = value["files"]
        if not isinstance(files, list):
            raise ValueError("comparison files is not a list")
        for item in files:
            if not isinstance(item, dict) or not isinstance(item.get("filename"), str):
                raise ValueError("comparison file is not an object with a filename")
    if "commits" in value:
        commits = value["commits"]
        if not isinstance(commits, list):
            raise ValueError("comparison commits is not a list")
        for item in commits:
            if not isinstance(item, dict) or not isinstance(item.get("sha"), str):
                raise ValueError("comparison commit is not an object with a sha")
    return value


def _comparison_files(value) -> list[dict]:
    """Check a compare API object as the PR's file list, and return its files."""
    _check_comparison(value)
    files = value.get("files")
    if not isinstance(files, list):
        raise ValueError("comparison has no file list")
    return files


def _comparison_pages(value) -> list[dict]:
    """Check the pages of a compare API read, and return them."""
    if not isinstance(value, list):
        raise ValueError("comparison pages is not a list")
    for page in value:
        _check_comparison(page)
    return value


def _check_runs(value) -> list[dict]:
    """Check a check-runs read and return its runs."""
    if not isinstance(value, dict) or not isinstance(value.get("check_runs"), list):
        raise ValueError("check runs is not an object with a check_runs list")
    if not all(isinstance(run, dict) for run in value["check_runs"]):
        raise ValueError("a check run is not an object")
    return value["check_runs"]


def _target_ref(value) -> str:
    """Check a git ref read and return the object sha it names."""
    if not isinstance(value, dict):
        raise ValueError("git ref is not an object")
    obj = value.get("object")
    if not isinstance(obj, dict) or not isinstance(obj.get("sha"), str):
        raise ValueError("git ref has no object sha")
    return obj["sha"]


def _commit_pages(value) -> list[dict]:
    """Check the pages of a commit's file list read, and return them."""
    if not isinstance(value, list):
        raise ValueError("commit pages is not a list")
    for page in value:
        if not isinstance(page, dict):
            raise ValueError("commit page is not an object")
        if "files" in page:
            files = page["files"]
            if not isinstance(files, list):
                raise ValueError("commit files is not a list")
            for item in files:
                if not isinstance(item, dict) or not isinstance(
                    item.get("filename"), str
                ):
                    raise ValueError("commit file is not an object with a filename")
    return value


class HeadReadTimeoutError(Exception):
    """The PR head's Go files were not all read within HEAD_READ_SECONDS."""


@dataclass(frozen=True)
class MainCommit:
    sha: str
    subject: str
    files: tuple[str, ...]
    truncated: bool = False  # the API listed fewer files than the commit changed
    # changed Router Go file Go builds -> its blob sha at this commit (see
    # router_go_files); a removed file has none
    go_files: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PullFiles:
    paths: list[str]  # every path the PR touches, both sides of a rename
    truncated: bool  # the API may have listed fewer files than the PR changed
    # changed Router Go file Go builds -> its blob sha at the PR head
    go_files: Mapping[str, str]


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
    target_sha: str | None = None  # the comparison target the base was compared to
    graph_revision: str | None = None  # the revision the Go graph was read from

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
    """Return the overlap unit of a changed file.

    A Go file Go builds overlaps by package, its directory. Any other file,
    a Go file Go ignores included (under testdata, or named with a leading
    "_" or "."), overlaps by its path.
    """
    if path.endswith(".go") and "/" in path and not _go_ignores(path):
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


# One token of a Go file's header. Whitespace and comments, including a block
# comment over several lines, are matched first and skipped, so a quote or an
# import inside a comment is no token. A string, an identifier (keywords
# included) or ( ) . ; is a token. Anything else, such as an unclosed comment
# or string, matches nothing and ends the header.
_GO_TOKEN = re.compile(
    r"""
    (?P<skip>\s+|//[^\n]*|/\*.*?\*/)
    | (?P<string>"(?:[^"\\\n]|\\[^\n])*"|`[^`]*`)
    | (?P<name>[^\W\d]\w*)
    | (?P<punct>[().;])
    """,
    re.DOTALL | re.VERBOSE,
)
_GO_ESCAPE = re.compile(
    r"\\(?:([abfnrtv\\'\"])|([0-7]{3})|x([0-9A-Fa-f]{2})"
    r"|u([0-9A-Fa-f]{4})|U([0-9A-Fa-f]{8}))"
)
_GO_SIMPLE_ESCAPES = dict(zip("abfnrtv\\'\"", "\a\b\f\n\r\t\v\\'\"", strict=True))
_SEMICOLON, _OPEN, _CLOSE = ("punct", ";"), ("punct", "("), ("punct", ")")


def _header_tokens(source: str) -> Iterator[tuple[str, str]]:
    """Yield the (kind, text) tokens of Go source until one no header has."""
    position = 0
    while match := _GO_TOKEN.match(source, position):
        position = match.end()
        if match.lastgroup != "skip":
            yield match.lastgroup, match.group()


def _go_string(literal: str) -> str:
    """Return the value of a Go string literal, as the compiler reads it.

    A raw string drops carriage returns. In an interpreted string, \\x and
    octal escapes are bytes and \\u and \\U escapes are characters, and the
    bytes are read as UTF-8. An escape Go rejects stays as written.
    """
    body = literal[1:-1]
    if literal[0] == "`":
        return body.replace("\r", "")
    value, position = bytearray(), 0
    for escape in _GO_ESCAPE.finditer(body):
        value += body[position : escape.start()].encode()
        simple, octal, byte, rune, long_rune = escape.groups()
        if simple:
            value += _GO_SIMPLE_ESCAPES[simple].encode()
        elif octal or byte:
            value.append(min(int(octal, 8) if octal else int(byte, 16), 0xFF))
        else:
            code = int(rune or long_rune, 16)
            value += chr(min(code, 0x10FFFF)).encode(errors="replace")
        position = escape.end()
    value += body[position:].encode()
    return value.decode(errors="replace")


def _spec_path(token: tuple[str, str] | None, tokens: Iterator) -> str | None:
    """Return the path of the import spec that starts at token, or None.

    A spec is an optional name (an identifier, `_` or `.`) and a string.
    """
    if token is not None and (token[0] == "name" or token == ("punct", ".")):
        token = next(tokens, None)
    return _go_string(token[1]) if token and token[0] == "string" else None


def go_imports(source: str) -> frozenset[str]:
    """Return the import paths a Go source file declares.

    Go allows imports only in the declarations right after the package
    clause, so the file is read from its start, comments taken as whitespace
    wherever they are, and the first token that is neither an import
    declaration nor a semicolon ends it. A declaration is one spec or a
    ( ) group of them, as in import ("a"; _ "b"). Build constraints are not
    applied: a file one platform skips still adds its imports, which can make
    a result STALE but never FRESH. Source without a package clause, which
    Go cannot build, declares nothing.
    """
    tokens = _header_tokens(source.removeprefix("\ufeff"))
    if next(tokens, None) != ("name", "package") or next(tokens, ("",))[0] != "name":
        return frozenset()
    found: set[str] = set()
    token = next(tokens, None)
    while token in (_SEMICOLON, ("name", "import")):
        if token == _SEMICOLON:
            token = next(tokens, None)
            continue
        token = next(tokens, None)
        if token != _OPEN:
            path = _spec_path(token, tokens)
            if path is None:
                break
            found.add(path)
            token = next(tokens, None)
            continue
        token = next(tokens, None)
        while token not in (None, _CLOSE):
            if token != _SEMICOLON:
                path = _spec_path(token, tokens)
                if path is None:
                    return frozenset(found)
                found.add(path)
            token = next(tokens, None)
        token = next(tokens, None)
    return frozenset(found)


# A //go:embed directive line, and one pattern on it: bare, or a Go string.
_EMBED_DIRECTIVE = re.compile(r"^[ \t]*//go:embed(?:[ \t]+(.*))?$", re.M)
_EMBED_ARGUMENT = re.compile(r'"(?:[^"\\\n]|\\.)*"|`[^`]*`|[^\s"`]+')


def go_embed_patterns(source: str) -> tuple[str, ...]:
    """Return the patterns of a Go source file's //go:embed directives.

    A directive is a line comment starting //go:embed, indented or not, then
    patterns separated by spaces, each bare or a quoted Go string. One in an
    odd place, as inside a raw string, is read too, which can only add a
    match. Kept apart from go_imports, whose header reading matches go/parser.
    """
    found: list[str] = []
    for match in _EMBED_DIRECTIVE.finditer(source):
        for argument in _EMBED_ARGUMENT.findall(match.group(1) or ""):
            found.append(_go_string(argument) if argument[0] in '"`' else argument)
    return tuple(found)


@dataclass(frozen=True)
class GoSource:
    """What one Go file declares that the graph needs: the import paths of
    its header and the patterns of its go:embed directives."""

    imports: frozenset[str] = frozenset()
    embeds: tuple[str, ...] = ()

    @classmethod
    def parse(cls, source: str) -> GoSource:
        return cls(go_imports(source), go_embed_patterns(source))


def _frozen(edges: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    return {package: frozenset(others) for package, others in edges.items()}


def _glob_regex(glob: str) -> str:
    """Translate a path.Match pattern, as go:embed reads it, to a regex.

    * and ? match within one path element, [ ] is a character class of
    characters and lo-hi ranges (negated by a leading ^), and a backslash
    escapes the next character. Raises ValueError where path.Match reports
    ErrBadPattern.
    """

    bad = ValueError(f"bad go:embed pattern {glob!r}")

    def class_char(at: int) -> tuple[str, int]:
        """Read one character of a class at glob[at], as path.Match does."""
        if at >= len(glob) or glob[at] in "-]":
            raise bad
        at += glob[at] == "\\"
        if at + 1 >= len(glob):  # nothing left to close the class
            raise bad
        return glob[at], at + 1

    out, at = [], 0
    while at < len(glob):
        c, at = glob[at], at + 1
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "\\":
            if at >= len(glob):
                raise bad
            out.append(re.escape(glob[at]))
            at += 1
        elif c != "[":
            out.append(re.escape(c))
        else:
            negated = glob.startswith("^", at)
            at += negated
            ranges, count = [], 0
            while count == 0 or not glob.startswith("]", at):
                lo, at = class_char(at)
                hi = lo
                if glob.startswith("-", at):
                    hi, at = class_char(at + 1)
                if lo <= hi:  # path.Match lets lo > hi match nothing
                    ranges.append(f"{re.escape(lo)}-{re.escape(hi)}")
                count += 1
            at += 1
            body = "".join(ranges)
            out.append(f"[^/{body}]" if negated else f"[{body}]" if body else "(?!)")
    return "".join(out)


@dataclass(frozen=True)
class EmbedPattern:
    """One go:embed pattern of a package, as go list names it in EmbedPatterns.

    It names files and directories relative to the package directory. A
    directory brings every file below it, except those under a name starting
    with "." or "_", which only the all: prefix keeps. A name the pattern
    matches itself is kept either way. Nested modules and the names Go
    rejects (.git and the like) are not excluded, which can only add a match.
    """

    glob: re.Pattern[str]
    keeps_hidden: bool  # the all: prefix

    @classmethod
    def parse(cls, pattern: str) -> EmbedPattern:
        """Raises ValueError for a pattern path.Match rejects."""
        glob = pattern.removeprefix("all:")
        return cls(re.compile(_glob_regex(glob)), glob != pattern)

    def matches(self, relative: str) -> bool:
        """Whether this pattern embeds the file at this path below the package."""
        parts = relative.split("/")
        for depth in range(1, len(parts) + 1):
            if self.glob.fullmatch("/".join(parts[:depth])):
                below = parts[depth:]
                return self.keeps_hidden or not any(
                    name.startswith((".", "_")) for name in below
                )
        return False


def _pattern_embedders(
    path: str, patterns: Mapping[str, tuple[EmbedPattern, ...]]
) -> set[str]:
    """Return each package above this file with a pattern that matches it."""
    found = set()
    directory = PurePosixPath(path).parent
    while directory.as_posix() != ".":
        unit = f"{directory.as_posix()}/"
        relative = path.removeprefix(unit)
        if any(p.matches(relative) for p in patterns.get(unit, ())):
            found.add(unit)
        directory = directory.parent
    return found


@dataclass(frozen=True)
class Inputs:
    """The packages a changed file is an input of (see GoGraph.inputs_of)."""

    # packages whose non-test build reads it: a change reaches their importers
    build: frozenset[str] = frozenset()
    # packages whose tests alone read it: a change reaches no importer
    test: frozenset[str] = frozenset()


@dataclass(frozen=True)
class GoGraph:
    """Router packages and the packages that import them, from go list on main.

    A package is named by its unit (see unit_of): its repo-relative directory
    with a trailing slash. Imports from outside the module are left out.
    """

    # go list's packages on main, plus, after with_sources, each Router
    # directory the PR's files import that main has no package in
    packages: frozenset[str]
    # package -> packages whose non-test code imports it
    importers: Mapping[str, frozenset[str]]
    # package -> packages whose tests (internal or external) import it
    test_importers: Mapping[str, frozenset[str]]
    # repo-relative file on main -> the packages whose non-test code embeds it
    embedded: Mapping[str, frozenset[str]]
    # package -> the go:embed patterns of its non-test code
    embed_patterns: Mapping[str, tuple[EmbedPattern, ...]]
    # package -> the go:embed patterns of its tests, internal and external
    test_embed_patterns: Mapping[str, tuple[EmbedPattern, ...]]
    # import path -> package, for every package in the module
    import_units: Mapping[str, str]
    # the module's import path, and the unit of its root directory
    module_path: str
    module_unit: str

    @classmethod
    def from_records(
        cls,
        root: Path,
        records: Iterable[dict],
        left_out: Mapping[str, GoSource] | None = None,
    ) -> GoGraph:
        """Build the graph from go list -json records.

        left_out maps each Go file go list left out, by repo-relative path,
        to what it declares (see read_left_out_sources): every file a record
        names in IgnoredGoFiles, and any in a directory go list has no record
        for because build constraints exclude all its files. They join the
        graph through with_sources, as if no constraint applied.

        Raises KeyError for a record without ImportPath, Dir or Module, or a
        file in IgnoredGoFiles that left_out does not give, and ValueError
        for a directory outside root, records that do not all name the same
        module, or a go:embed pattern path.Match rejects.
        """
        left_out = left_out or {}
        records = list(records)
        units = {
            record["ImportPath"]: Path(record["Dir"]).relative_to(root).as_posix() + "/"
            for record in records
        }
        modules = {
            (
                record["Module"]["Path"],
                Path(record["Module"]["Dir"]).relative_to(root).as_posix() + "/",
            )
            for record in records
        }
        if len(modules) != 1:
            raise ValueError(f"go list records name {len(modules)} modules, not 1")
        ((module_path, module_unit),) = modules
        importers: dict[str, set[str]] = {}
        test_importers: dict[str, set[str]] = {}
        embedded: dict[str, set[str]] = {}
        embed_patterns: dict[str, tuple[EmbedPattern, ...]] = {}
        test_embed_patterns: dict[str, tuple[EmbedPattern, ...]] = {}

        def link(
            edges: dict[str, set[str]], unit: str, dependencies: Iterable[str]
        ) -> None:
            for dependency in dependencies:
                target = units.get(dependency)
                # An external test package imports its own package.
                if target is not None and target != unit:
                    edges.setdefault(target, set()).add(unit)

        for record in records:
            unit = units[record["ImportPath"]]
            link(importers, unit, record.get("Imports") or ())
            link(test_importers, unit, record.get("TestImports") or ())
            link(test_importers, unit, record.get("XTestImports") or ())
            for name in record.get("IgnoredGoFiles") or ():
                if f"{unit}{name}" not in left_out:
                    raise KeyError(f"no source read for left-out file {unit}{name}")
            for name in record.get("EmbedFiles") or ():
                embedded.setdefault(f"{unit}{name}", set()).add(unit)
            if record.get("EmbedPatterns"):
                embed_patterns[unit] = tuple(
                    EmbedPattern.parse(pattern) for pattern in record["EmbedPatterns"]
                )
            # go list without -test names a test's patterns but not the files
            # they match (TestEmbedFiles), so tests are matched by pattern.
            test_patterns = [
                *(record.get("TestEmbedPatterns") or ()),
                *(record.get("XTestEmbedPatterns") or ()),
            ]
            if test_patterns:
                test_embed_patterns[unit] = tuple(
                    EmbedPattern.parse(pattern) for pattern in test_patterns
                )
        return cls(
            packages=frozenset(units.values()),
            importers=_frozen(importers),
            test_importers=_frozen(test_importers),
            embedded=_frozen(embedded),
            embed_patterns=embed_patterns,
            test_embed_patterns=test_embed_patterns,
            import_units=units,
            module_path=module_path,
            module_unit=module_unit,
        ).with_sources(left_out)

    def unit_of_import(self, import_path: str) -> str | None:
        """Return the unit an import path names, or None outside the module.

        A path in the module that main has no package for names the directory
        the package would be in.
        """
        if import_path in self.import_units:
            return self.import_units[import_path]
        if import_path == self.module_path:
            return self.module_unit
        prefix = f"{self.module_path}/"
        if import_path.startswith(prefix):
            return f"{self.module_unit}{import_path.removeprefix(prefix)}/"
        return None

    def with_sources(self, sources: Mapping[str, GoSource]) -> GoGraph:
        """Return this graph plus what Go files go list did not read declare.

        sources maps a Go file, by repo-relative path, to its GoSource: a file
        main's build constraints leave out (see from_records), or a PR's
        changed file at its head. The file's package is its directory, which
        joins packages even where main has none, as for a package only a
        build tag includes or one the PR creates.

        An import of a path in the module names the package's directory,
        even one main has no package for: it is new, only a build tag
        includes it, or main deleted or moved it after the Gate's base. That
        directory joins packages, so a main commit that changed Go files
        there, as by deleting them, reaches the importer. Paths outside the
        module are dropped. A *_test.go file adds a test edge and test embed
        patterns, any other file an import edge and embed patterns. Patterns
        join the package's own from main, so one a PR removes still matches,
        which can only add an overlap; one path.Match rejects is dropped,
        since Go would not build the file. Files outside the module and files
        Go ignores add nothing. This graph is left unchanged.
        """
        packages = set(self.packages)
        importers = {k: set(v) for k, v in self.importers.items()}
        test_importers = {k: set(v) for k, v in self.test_importers.items()}
        patterns = {
            False: dict(self.embed_patterns),
            True: dict(self.test_embed_patterns),
        }
        for path in sorted(sources):
            if (
                not path.endswith(".go")
                or _go_ignores(path)
                or not path.startswith(self.module_unit)
            ):
                continue
            importer = _directory_unit(path)
            packages.add(importer)
            is_test = path.endswith("_test.go")
            edges = test_importers if is_test else importers
            for import_path in sources[path].imports:
                target = self.unit_of_import(import_path)
                if target is not None and target != importer:
                    packages.add(target)
                    edges.setdefault(target, set()).add(importer)
            parsed = []
            for pattern in sources[path].embeds:
                try:
                    parsed.append(EmbedPattern.parse(pattern))
                except ValueError:
                    continue
            if parsed:
                kind = patterns[is_test]
                kind[importer] = (*kind.get(importer, ()), *parsed)
        return replace(
            self,
            packages=frozenset(packages),
            importers=_frozen(importers),
            test_importers=_frozen(test_importers),
            embed_patterns=patterns[False],
            test_embed_patterns=patterns[True],
        )

    def embedders(self, path: str) -> frozenset[str]:
        """Return the packages whose non-test code embeds this file.

        go list names only files that exist on main. When main deletes or
        renames away one of several files a pattern matches, the pattern
        still builds and no Go file changes, so the file is also matched
        against the patterns of every package above it. A package can embed
        files under a subdirectory that is another package.
        """
        return frozenset(
            self.embedded.get(path, set())
            | _pattern_embedders(path, self.embed_patterns)
        )

    def test_embedders(self, path: str) -> frozenset[str]:
        """Return the packages whose tests embed this file, by their patterns."""
        return frozenset(_pattern_embedders(path, self.test_embed_patterns))

    def _nearest_package(self, directory: PurePosixPath) -> str | None:
        """Return the package at this directory or the nearest one above it."""
        while directory.as_posix() != ".":
            unit = f"{directory.as_posix()}/"
            if unit in self.packages:
                return unit
            directory = directory.parent
        return None

    def inputs_of(self, path: str) -> Inputs:
        """Return the packages this file is an input of.

        Both sides of the comparison go through this one function, so a main
        change and a PR change to the same file are owned alike. A file is
        an input of:

        - the build of each package whose non-test code embeds it (see
          embedders), even a file Go would otherwise ignore, since go:embed
          can name _defaults.json or testdata/x.txt;
        - the build of its own package, for a Go, assembly, C or syso file
          directly in a package directory, other than a *_test.go file.
          Matching by suffix rather than go list's per-platform file lists
          keeps a file built only for another platform, as *_arm64.s, in;
        - the tests of that package, for a *_test.go file there;
        - the tests of each package whose tests embed it (see test_embedders);
        - the tests of the nearest package above a testdata directory, for
          any file at any depth below it, Go or not;
        - the tests of the packages TEST_READERS lists for it.

        Any other file, as a README, an AGENTS.md or a Go file Go ignores,
        is an input of nothing: a change to it overlaps only a change to the
        same path. A package that builds from a file and also tests it has
        it as a build input, which reaches further.
        """
        build = set(self.embedders(path))
        test = set(self.test_embedders(path))
        unit = _directory_unit(path)
        if (
            path.endswith(COMPILED_SUFFIXES)
            and not _go_ignores(path)
            and unit in self.packages
        ):
            (test if path.endswith("_test.go") else build).add(unit)
        parts = PurePosixPath(path).parts
        if "testdata" in parts[:-1]:
            owner = self._nearest_package(
                PurePosixPath(*parts[: parts.index("testdata")])
            )
            if owner is not None:
                test.add(owner)
        for prefix, readers in TEST_READERS.items():
            if path.startswith(prefix) if prefix.endswith("/") else path == prefix:
                test |= readers
        return Inputs(frozenset(build), frozenset(test - build))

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
    """The units a changed file overlaps by: its own, plus each package it is
    an input of (see GoGraph.inputs_of)."""
    units = {unit_of(path)}
    if graph:
        inputs = graph.inputs_of(path)
        units |= inputs.build | inputs.test
    return units


def _input_hit(unit: str, path: str, inputs: Inputs) -> str:
    """Name a PR unit a main file is an input of.

    A file inside the unit's own directory needs no reason. One outside it,
    as another package's testdata that this package's tests read, says why.
    """
    if path.startswith(unit):
        return unit
    if unit in inputs.build:
        return f"{unit} (embeds {path})"
    return f"{unit} (tests read {path})"


def _hits(
    files: tuple[str, ...],
    pr_files: list[str],
    pr_units: set[str],
    graph: GoGraph | None,
    roots: frozenset[str],
) -> tuple[str, ...]:
    """Name each PR unit a main commit's files reach, once, by the closest link.

    A shared unit (a file's own, or a package it is an input of) beats a
    dependency, which beats a module file change (see _module_reaches),
    whichever side changed it. Only a build input reaches importers; a test
    input stops at the package whose tests read it.
    """
    hits: dict[str, str] = {}
    for unit in {unit_of(path) for path in files} & pr_units:
        hits[unit] = unit
    if graph:
        inputs = {path: graph.inputs_of(path) for path in files}
        for path in sorted(inputs):
            for unit in sorted((inputs[path].build | inputs[path].test) & pr_units):
                hits.setdefault(unit, _input_hit(unit, path, inputs[path]))
        reached = graph.dependents(set().union(*(i.build for i in inputs.values())))
        for unit in pr_units & reached.keys():
            hits.setdefault(unit, f"{unit} (depends on {reached[unit]})")
    # A module file main changed, against the PR's files in its scope ...
    for module_file in sorted(p for p in files if _is_module_file(p)):
        for path in pr_files:
            if _module_reaches(module_file, path, graph, roots):
                hits.setdefault(
                    unit_of(path), f"{unit_of(path)} ({module_file} changed)"
                )
    # ... and one the PR changed, against main's files in its scope.
    for module_file in sorted(p for p in pr_files if _is_module_file(p)):
        unit = unit_of(module_file)
        for path in sorted(files):
            if _module_reaches(module_file, path, graph, roots):
                hits.setdefault(unit, f"{unit} ({path} changed)")
    return tuple(hits[unit] for unit in sorted(hits))


def _is_module_file(path: str) -> bool:
    """Whether a change to this file changes how a module or workspace builds.

    A go.mod or go.work Go ignores, as a fixture under testdata, belongs to
    the module around it and is an input like any other fixture.
    """
    return PurePosixPath(path).name in GO_MODULE_FILES and not _go_ignores(path)


def _prefix(path: str) -> str:
    """The directory of a path as a unit, "" for the repository root."""
    directory = PurePosixPath(path).parent.as_posix()
    return "" if directory == "." else f"{directory}/"


def _module_of(path: str, roots: frozenset[str]) -> str | None:
    """Return the root of the module a path belongs to: the nearest
    directory above it with a go.mod, or None outside every module."""
    found = [root for root in roots if path.startswith(root)]
    return max(found, key=len) if found else None


def _is_documentation(path: str) -> bool:
    name = PurePosixPath(path).name
    return (
        name.lower().endswith(".md")
        or name.startswith("LICENSE")
        or (name in {"OWNER", "OWNERS"})
    )


def _module_reaches(
    module_file: str, path: str, graph: GoGraph | None, roots: frozenset[str]
) -> bool:
    """Whether a change to module_file and a change to path can meet.

    go.mod and go.sum change how every package of their module builds; a
    go.work or go.work.sum, every module below its directory. path is in
    scope when its module, the one whose go.mod is nearest above it, is that
    module, or is below the go.work. In scope, a change to path meets a
    module file change when path is a module file itself, or the build or
    tests of a package read it. In the Router, with the graph, that is a Go
    file Go builds (in a package main may not have yet) or an input of a
    package (see GoGraph.inputs_of). Elsewhere, or when the graph could not
    be loaded, it is any file but documentation: without a graph a file
    cannot be shown unaffected, and a false STALE costs a branch update
    where a false FRESH costs an untested merge.
    """
    if path == module_file:
        return False
    if PurePosixPath(module_file).name.startswith("go.work"):
        if not path.startswith(_prefix(module_file)) or (
            _module_of(path, roots) is None
        ):
            return False
    elif _module_of(path, roots) != _module_of(module_file, roots):
        return False
    if _is_module_file(path):
        return True
    if graph is not None and _module_of(path, roots) == graph.module_unit:
        inputs = graph.inputs_of(path)
        builds = path.endswith(".go") and not _go_ignores(path)
        return builds or bool(inputs.build or inputs.test)
    return not _is_documentation(path)


def evaluate(
    pr_number: int,
    pr_files: list[str],
    base_sha: str | None,
    main_commits: list[MainCommit],
    pr_files_truncated: bool = False,
    *,
    graph: GoGraph | None = None,
    pending_reason: str = "",
    pr_sources: Mapping[str, GoSource] | None = None,
    modules: Iterable[str] = (),
) -> Verdict:
    """Compare the PR's units with every main commit made after the Gate's base.

    A main commit overlaps the PR when it changes a unit the PR changes, a Go
    package the PR's packages import (given graph), or a module file whose
    module the other side changes (see _module_reaches). The imports and
    go:embed patterns of the PR's changed Go files at its head (pr_sources)
    join main's graph first.

    modules are the module roots of the checkout, each a directory with a
    go.mod as a unit ("" for the repository root); the directory of each
    go.mod or go.sum either side changes, and the graph's module, are added.

    pending_reason says why no overlap cannot mean FRESH: the graph was
    needed but could not be loaded, or the PR head's imports could not all be
    read. Without an overlap that gives PENDING with the reason. Main's graph
    alone can only miss an overlap, so one found anyway is still STALE. So can
    a PR file list that may be incomplete (pr_files_truncated), whose reason
    comes first when a main commit is compared: a rerun meets the same limit.
    """
    if not base_sha:
        return Verdict(PENDING, reason=NO_GATE)
    if graph is not None and pr_sources:
        graph = graph.with_sources(pr_sources)
    roots = frozenset(modules) | {
        _prefix(path)
        for path in (*pr_files, *(p for c in main_commits for p in c.files))
        if _is_module_file(path) and PurePosixPath(path).name in {"go.mod", "go.sum"}
    }
    if graph is not None:
        roots |= {graph.module_unit}
    pr_units = set().union(*(_units(path, graph) for path in pr_files))
    compared = [c for c in main_commits if not _is_own_commit(c, pr_number)]
    overlaps = []
    for commit in compared:
        if commit.truncated:
            overlaps.append(Overlap(commit.sha, commit.subject, (TOO_MANY_FILES,)))
            continue
        hit = _hits(commit.files, pr_files, pr_units, graph, roots)
        if hit:
            overlaps.append(Overlap(commit.sha, commit.subject, hit))
    if overlaps:
        return Verdict(STALE, tuple(overlaps), base_sha)
    if pr_files_truncated and compared:
        pending_reason = NO_PR_FILES
    if pending_reason:
        return Verdict(PENDING, base_sha=base_sha, reason=pending_reason)
    return Verdict(FRESH, base_sha=base_sha)


def summary_markdown(pr_number: int, head: str, verdict: Verdict) -> str:
    lines = [f"### Stale Base: {verdict.state}", ""]
    lines.append(f"Pull request #{pr_number}, head `{head[:9]}`.")
    if verdict.base_sha:
        lines.append(f"CI tested the PR merged onto main at `{verdict.base_sha[:9]}`.")
    if verdict.target_sha:
        lines.append(f"Comparison target `{verdict.target_sha[:9]}`.")
    if verdict.graph_revision:
        lines.append(f"Go graph checkout `{verdict.graph_revision[:9]}`.")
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
            "Clear it with a new CI run on an updated branch, or with Local "
            "evidence for the PR merged onto current main.",
        ]
    elif verdict.state == PENDING:
        lines += [
            "",
            f"Cannot verify the main the Gate tested: {verdict.reason}. "
            + pending_step(verdict.reason),
        ]
    return "\n".join(lines) + "\n"


def gh_json(endpoint: str, *args: str, timeout: float = GH_TIMEOUT_SECONDS):
    result = subprocess.run(
        ["gh", "api", endpoint, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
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
    """Return the run id of the latest passing PR Gate for this pull request."""
    best = passing_gate_check(checks, pr_number)
    return best[1] if best else None


def passing_gate_check(checks: list[dict], pr_number: int) -> tuple[str, int] | None:
    """Return (time, run id) of the latest passing PR Gate for this pull request.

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
    return best


def passing_qualification(statuses: list[dict], repo: str) -> tuple[str, int] | None:
    """Return (time, run id) of the latest passing PR Qualification status.

    As with the Gate, only a success says a revision qualified, and a newer
    failed or pending status does not replace an earlier pass. Only the
    GitHub Actions bot's statuses count, as for manual_ci, since anyone with
    status access can post one under the same name. The run id comes from
    the status's target_url, which must name a run of this repository.
    """
    best: tuple[str, int] | None = None
    for status in statuses:
        creator = status.get("creator") or {}
        if (
            status.get("context") != QUALIFICATION_CONTEXT
            or status.get("state") != "success"
            or (creator.get("id"), creator.get("login")) != QUALIFICATION_CREATOR
        ):
            continue
        match = QUALIFICATION_URL.fullmatch(status.get("target_url") or "")
        if not match or match[1].lower() != repo.lower():
            continue
        candidate = (
            status.get("updated_at") or status.get("created_at") or "",
            int(match[2]),
        )
        if best is None or candidate > best:
            best = candidate
    return best


def run_qualifies_head(run: dict, pr_number: int, head: str, pull: dict) -> bool:
    """Whether a workflow run is a PR workflow run of this pull request's head.

    A commit status, unlike the Gate's external_id, names no pull request, so
    the run must be a pull_request run of the PR workflow at this head, from
    the pull request's own repository and branch, as manual_ci requires.
    GitHub lists the run's pull requests only for a branch of this
    repository: an empty list (a fork's PR) is accepted on the branch match,
    and a list without this PR is refused.
    """
    source = pull.get("head") or {}
    if (
        run.get("event") != "pull_request"
        or run.get("path") != PR_WORKFLOW
        or run.get("head_sha") != head
        or (run.get("head_repository") or {}).get("full_name")
        != (source.get("repo") or {}).get("full_name")
        or run.get("head_branch") != source.get("ref")
    ):
        return False
    pulls = run.get("pull_requests") or []
    return not pulls or any(item.get("number") == pr_number for item in pulls)


def qualifying_run(repo: str, pr_number: int, head: str, pull: dict) -> int | None:
    """Return the run whose plan says what the head was tested on.

    The latest of the passing PR Gate check and the passing PR Qualification
    status, so heads from before and after the ruleset switch both resolve.
    A status's run counts only once the run itself is a PR workflow run of
    this head (run_qualifies_head). A failed read raises GitReadError, also
    when a passing Gate exists: a newer qualification may be the one that
    could not be read, so falling back to the Gate could use an older base.
    """
    candidates: list[tuple[str, int]] = []
    gate = passing_gate_check(read_check_runs(repo, head), pr_number)
    if gate is not None:
        candidates.append(gate)
    qualification = passing_qualification(read_statuses(repo, head), repo)
    if qualification is not None and run_qualifies_head(
        read_run(repo, qualification[1]), pr_number, head, pull
    ):
        candidates.append(qualification)
    return max(candidates)[1] if candidates else None


def read_plan(repo: str, run_id: int) -> dict | None:
    """Download the run's ci-plan artifact, or return None when it is gone.

    A download that fails, hangs past its timeout, or cannot start, as when
    gh is missing, is logged and gives None, so the result is PENDING.
    """
    with tempfile.TemporaryDirectory() as tmp:
        try:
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
        except (OSError, subprocess.SubprocessError) as error:
            print(
                f"The {PLAN_ARTIFACT} artifact of run {run_id} could not be "
                f"downloaded: {_error_text(error)}",
                file=sys.stderr,
            )
            return None
        if result.returncode != 0:
            print(
                f"The {PLAN_ARTIFACT} artifact of run {run_id} could not be "
                f"downloaded: {(result.stderr or '').strip()}",
                file=sys.stderr,
            )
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


def read_check_runs(repo: str, head: str) -> list[dict]:
    """Return the head commit's PR Gate check runs.

    A failed read or an invalid shape raises GitReadError.
    """
    return _checked(
        lambda: gh_json(
            f"repos/{repo}/commits/{head}/check-runs"
            "?check_name=PR%20Gate&filter=all&per_page=100"
        ),
        _check_runs,
        f"the PR Gate checks of {head}",
    )


def _statuses(value) -> list[dict]:
    """Check a commit statuses read and return its statuses."""
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("statuses is not a list of objects")
    return value


def _run(value) -> dict:
    """Check a workflow run read."""
    if not isinstance(value, dict):
        raise ValueError("the run is not an object")
    return value


def read_statuses(repo: str, head: str) -> list[dict]:
    """Return the head commit's commit statuses, newest first.

    One page of 100 is enough: the publisher and Stale Base post a few per
    run, and a pass older than the newest 100 statuses is left out, which
    leaves the Gate, if any, or PENDING: an older base at worst, never a
    newer one. A failed read or an invalid
    shape raises GitReadError.
    """
    return _checked(
        lambda: gh_json(f"repos/{repo}/commits/{head}/statuses?per_page=100"),
        _statuses,
        f"the commit statuses of {head}",
    )


def read_run(repo: str, run_id: int) -> dict:
    """Return a workflow run. A failed read raises GitReadError."""
    return _checked(
        lambda: gh_json(f"repos/{repo}/actions/runs/{run_id}"),
        _run,
        f"workflow run {run_id}",
    )


def read_target_ref(repo: str, ref: str) -> str:
    """Return the sha of a branch's tip.

    A failed read or an invalid shape raises GitReadError.
    """
    return _checked(
        lambda: gh_json(f"repos/{repo}/git/ref/heads/{ref}"),
        _target_ref,
        f"the tip of {ref}",
    )


def read_graph_revision() -> str | None:
    """Return the commit of the checkout the Go graph is read from.

    The graph is read from REPO_ROOT, so this is its HEAD. Returns None, and
    logs why, when git is missing, fails, times out or names no commit sha:
    a checkout that cannot be placed on the target branch.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(
            f"The Go graph's checkout commit could not be read: {_error_text(error)}",
            file=sys.stderr,
        )
        return None
    revision = result.stdout.strip()
    if not SHA.fullmatch(revision):
        print(
            f"The Go graph's checkout is at {revision!r}, not a commit sha",
            file=sys.stderr,
        )
        return None
    return revision


def commits_after(repo: str, base_sha: str, target: str) -> list[dict] | None:
    """List the target-branch commits after base_sha, or None if it cannot be done.

    Only an ahead or identical comparison means base_sha is an ancestor of the
    target. Any other status says nothing reliable about what is untested.
    A failed read or an invalid shape raises GitReadError.
    """
    pages = _checked(
        lambda: gh_pages(f"repos/{repo}/compare/{base_sha}...{target}?per_page=100"),
        _comparison_pages,
        f"compare/{base_sha}...{target}",
    )
    if not pages or pages[0].get("status") not in {"ahead", "identical"}:
        return None
    return [commit for page in pages for commit in (page.get("commits") or [])]


def paths_of(listed: list[dict]) -> list[str]:
    """Return every path a file list touches; a rename also touches the old path."""
    names: list[str] = []
    for item in listed:
        names.append(item["filename"])
        if item.get("previous_filename"):
            names.append(item["previous_filename"])
    return names


def fetch_commit(repo: str, item: dict) -> MainCommit:
    """Read the files of one commit commits_after listed, with the blob sha
    of each Router Go file it leaves (see router_go_files).

    A failed read or an invalid shape raises GitReadError. A listing without
    the commit's message gives an empty subject, which can only make the
    commit count, never pass as the PR's own squash commit.
    """
    pages = _checked(
        lambda: gh_pages(f"repos/{repo}/commits/{item['sha']}"),
        _commit_pages,
        f"commit {item['sha']}",
    )
    listed = [f for page in pages for f in (page.get("files") or [])]
    message = (item.get("commit") or {}).get("message")
    return MainCommit(
        item["sha"],
        message.split("\n", 1)[0] if isinstance(message, str) else "",
        tuple(paths_of(listed)),
        truncated=len(listed) >= API_FILE_CAP,
        go_files=router_go_files(listed),
    )


def router_go_files(listed: list[dict]) -> dict[str, str]:
    """Map each changed Router Go file to its blob sha at the commit listed:
    the PR head, or a main commit.

    Only Go files under the Router module that Go builds count, and a removed
    file has no copy at the head. The diff is not read: GitHub omits the
    patch of a large one, and a change can make an import take effect without
    touching its line, as by removing the comment around it. A missing sha is
    kept as "" for read_blob to reject, so only a read that is needed fails.
    """
    return {
        item["filename"]: item.get("sha") or ""
        for item in listed
        if item["filename"].startswith(f"{MODULE_PATH}/")
        and item["filename"].endswith(".go")
        and not _go_ignores(item["filename"])
        and item.get("status") != "removed"
    }


def fetch_pr_files(repo: str, base: str, head: str) -> PullFiles:
    """Return the files head changes since its merge base with base, whether
    the list may be incomplete, and its Go files.

    Both ends are commits, so the list cannot change while it is read. The
    pull request's own file list is of whatever commit the PR points at when
    each page is read, so a push between reads, even one pushed back, can
    put another commit's files in it. A comparison lists only its first
    COMPARE_FILE_CAP files and no total, so a list that long may be missing
    some.
    """
    listed = _checked(
        lambda: gh_json(f"repos/{repo}/compare/{base}...{head}"),
        _comparison_files,
        f"compare/{base}...{head}",
    )
    return PullFiles(
        paths_of(listed),
        len(listed) >= COMPARE_FILE_CAP,
        router_go_files(listed),
    )


def read_blob(repo: str, sha: str, timeout: float = GH_TIMEOUT_SECONDS) -> str:
    """Return the text of a blob. Go source is UTF-8.

    The blobs API serves files up to 100 MB, and a PR head's blobs from a
    fork too. Raises ValueError for a sha that is not a full blob sha or a
    reply without content, and what gh_json raises for a failed call.
    """
    if not SHA.fullmatch(sha):
        raise ValueError(f"not a blob sha: {sha!r}")
    blob = gh_json(f"repos/{repo}/git/blobs/{sha}", timeout=timeout)
    if not isinstance(blob, dict) or not isinstance(blob.get("content"), str):
        raise ValueError(f"blob {sha} came back without content")
    return base64.b64decode(blob["content"]).decode(errors="replace")


def read_head_sources(
    repo: str, go_files: Mapping[str, str], deadline: float | None = None
) -> dict[str, GoSource]:
    """Read the imports and go:embed patterns of each changed Router Go file
    from its blob. go_files maps the file to its blob sha (see
    router_go_files), at the PR head or at a main commit.

    Every read ends by deadline, a time.monotonic() value, by default
    HEAD_READ_SECONDS from now: each gets no more time than is left. A read
    the limit cuts off, or one it leaves no time to start, raises
    HeadReadTimeoutError. Any other failed read raises one of
    HEAD_READ_ERRORS, and the reads not yet started are dropped.
    """
    if not go_files:
        return {}
    if deadline is None:
        deadline = time.monotonic() + HEAD_READ_SECONDS

    def read(path: str) -> str:
        left = deadline - time.monotonic()
        if left <= 0:
            raise HeadReadTimeoutError
        try:
            return read_blob(repo, go_files[path], min(left, GH_TIMEOUT_SECONDS))
        except subprocess.TimeoutExpired as error:
            if left <= GH_TIMEOUT_SECONDS:  # cut off by the limit, not its own
                raise HeadReadTimeoutError from error
            raise

    paths = sorted(go_files)
    pool = ThreadPoolExecutor(max_workers=HEAD_READ_WORKERS)
    try:
        sources = list(pool.map(read, paths))
    finally:
        pool.shutdown(cancel_futures=True)
    return {
        path: GoSource.parse(source)
        for path, source in zip(paths, sources, strict=True)
    }


def _error_text(error: BaseException) -> str:
    """Name an error for the run log, with the stderr of a failed command."""
    detail = (getattr(error, "stderr", None) or "").strip()
    return f"{type(error).__name__}: {error}" + (f"\n{detail}" if detail else "")


def head_sources_or_reason(
    repo: str, go_files: Mapping[str, str], deadline: float | None = None
) -> tuple[dict[str, GoSource] | None, str]:
    """Read the PR head's Go files (see read_head_sources) and log how it went.

    Returns their sources and "", or None and why a result without them
    cannot be FRESH: a failed read (NO_HEAD_READ) or the time limit
    (NO_HEAD_TIME).
    """
    return _sources_or_reason(
        repo,
        go_files,
        deadline,
        what="changed Router Go file(s) at the PR head",
        one="A changed Router Go file at the PR head",
        reasons=(NO_HEAD_READ, NO_HEAD_TIME),
    )


def _sources_or_reason(
    repo: str,
    go_files: Mapping[str, str],
    deadline: float | None,
    *,
    what: str,
    one: str,
    reasons: tuple[str, str],
) -> tuple[dict[str, GoSource] | None, str]:
    """Read go_files (see read_head_sources), log how it went, and return
    their sources and "", or None and reasons' failed-read or time-limit
    reason."""
    started = time.monotonic()
    try:
        sources = read_head_sources(repo, go_files, deadline)
    except HeadReadTimeoutError:
        print(
            f"Not all {len(go_files)} {what} were read within {HEAD_READ_SECONDS}s",
            file=sys.stderr,
        )
        return None, reasons[1]
    except HEAD_READ_ERRORS as error:
        print(
            f"{one} could not be read after "
            f"{time.monotonic() - started:.1f}s: {_error_text(error)}",
            file=sys.stderr,
        )
        return None, reasons[0]
    print(
        f"Read {len(sources)} {what} in "
        f"{time.monotonic() - started:.1f}s of {HEAD_READ_SECONDS}s",
        file=sys.stderr,
    )
    return sources, ""


def needs_graph(
    pr_number: int, pr_files: list[str], main_commits: list[MainCommit]
) -> bool:
    """Whether the Router package graph can change the verdict.

    Only when both the PR and a main commit that evaluate compares file by file
    change something under the Router module. Any file kind counts, since an
    embedded file or testdata can have any extension. A PR file list that may
    be incomplete still counts: an overlap found through it is STALE.
    """
    prefix = f"{MODULE_PATH}/"
    if not any(p.startswith(prefix) for p in pr_files):
        return False
    return any(
        not _is_own_commit(commit, pr_number)
        and not commit.truncated
        and any(path.startswith(prefix) for path in commit.files)
        for commit in main_commits
    )


def _raise(error: OSError) -> None:
    raise error


def read_left_out_sources(root: Path, records: list[dict]) -> dict[str, GoSource]:
    """Read each Router Go file go list left out of the build.

    go list builds for one platform without the tags CI sets (integration,
    dev, race), so it names such a file in IgnoredGoFiles without its imports
    or go:embed patterns. A directory whose files all need such a tag has no
    record at all, and is found by walking the module: one with a Go file
    whose name Go builds, outside testdata, names starting with "_" or ".",
    vendor and nested modules, that no record covers. Every such file is
    read, by repo-relative path, as a PR file is whatever its build
    constraints; that can only add an edge or a pattern.

    Raises OSError for a file or directory that cannot be read.
    """
    found: dict[str, GoSource] = {}

    def read(path: Path) -> None:
        source = path.read_text(encoding="utf-8", errors="replace")
        found[path.relative_to(root).as_posix()] = GoSource.parse(source)

    for record in records:
        for name in record.get("IgnoredGoFiles") or ():
            read(Path(record["Dir"], name))
    module = root / MODULE_PATH
    covered = {Path(record["Dir"]) for record in records}
    for directory, names, files in os.walk(module, onerror=_raise):
        here = Path(directory)
        names[:] = sorted(
            name
            for name in names
            if not name.startswith(("_", "."))
            and name not in {"testdata", "vendor"}
            and not (here / name / "go.mod").exists()
        )
        if here in covered:
            continue
        for name in sorted(files):
            if name.endswith(".go") and not name.startswith(("_", ".")):
                read(here / name)
    return found


def load_router_graph() -> GoGraph:
    """Read the Router package graph of the trusted main checkout.

    Raises one of GRAPH_ERRORS when go is missing, go list fails or times out,
    its output is incomplete or malformed, or a file it left out of the build
    cannot be read.
    """
    records = load_graph(REPO_ROOT, dict(os.environ), timeout=GRAPH_TIMEOUT_SECONDS)
    return GoGraph.from_records(
        REPO_ROOT, records, read_left_out_sources(REPO_ROOT, records)
    )


def go_module_roots(root: Path = REPO_ROOT) -> frozenset[str]:
    """Return the module roots of the checkout: each directory with a tracked
    go.mod, as a unit ("" for the repository root).

    A go.mod Go would ignore, as a fixture under testdata, makes no root:
    such a file belongs to the module around it. They only refine which
    module a path is in, so a failure to list them, logged, gives none: the
    roots of the go.mod and go.sum files the PR and main change still count,
    and a nested module then counts as part of its parent, which can only
    add an overlap.
    """
    try:
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--", ":(glob)**/go.mod"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        print(
            f"The checkout's Go modules could not be listed: {_error_text(error)}",
            file=sys.stderr,
        )
        return frozenset()
    return frozenset(
        _prefix(path) for path in listed.split("\0") if path and not _go_ignores(path)
    )


def graph_aligned(revision: str | None, base: str, listed: list[dict]) -> bool:
    """Whether the Go graph's checkout lies from the Gate's base up to the target.

    listed is what commits_after returned: the commits after base up to the
    target. For import edges a checkout in that range is sound: an edge it
    has or lacks that the base or the target differ in was added or removed
    by a compared commit, which edits the importing package and so overlaps.
    That does not hold for go:embed ownership: a commit that adds a pattern
    edits the embedding package, while the PR's file the pattern names may
    be in another directory. So the Go files the commits after the checkout
    change are read too (see go_files_after_checkout). A checkout outside
    the range, or one git cannot name, can lack an edge no compared commit
    touches.

    main is squash-merged, so listed is linear. With merge commits it would
    also hold commits of a merged side branch, which do not contain base.
    """
    return revision is not None and (
        revision == base or any(item["sha"] == revision for item in listed)
    )


def go_files_after_checkout(
    revision: str, listed: list[dict], commits: list[MainCommit]
) -> dict[str, str]:
    """Map each Router Go file the commits after the graph's checkout change
    to its blob sha at the last of them, for a file that is not removed.

    revision is the checkout, the Gate's base or one of listed (see
    graph_aligned); commits are those of listed whose files were read, in
    order. None follow a checkout at the target, so nothing is read then. A
    file renamed away or removed by a later commit is dropped.
    """
    order = [item["sha"] for item in listed]
    after = set(order[order.index(revision) + 1 :] if revision in order else order)
    found: dict[str, str] = {}
    for commit in commits:
        if commit.sha not in after:
            continue
        for path in commit.files:
            if path in commit.go_files:
                found[path] = commit.go_files[path]
            else:
                found.pop(path, None)
    return found


def graph_and_head_sources(
    repo: str,
    go_files: Mapping[str, str],
    main_files: Mapping[str, str] | None = None,
) -> tuple[GoGraph | None, dict[str, GoSource] | None, str]:
    """Load the Router graph, then read the PR head's Go files, and log both.

    main_files are the Router Go files main changed after the graph's
    checkout (see go_files_after_checkout). They are read after the head's
    files, within the same HEAD_READ_SECONDS, and join the graph, so a
    go:embed pattern main added after the checkout is known. Patterns can
    only add a match, and imports only an edge.

    Returns the graph, the head's sources and "", or what could be had and
    why a result without the rest cannot be FRESH (NO_GRAPH, see
    head_sources_or_reason, or NO_MAIN_READ when main's files cannot all be
    read in time).
    """
    started = time.monotonic()
    try:
        graph = load_router_graph()
    except GRAPH_ERRORS as error:
        print(
            f"Go package graph unavailable after "
            f"{time.monotonic() - started:.1f}s of {GRAPH_TIMEOUT_SECONDS}s: "
            + _error_text(error),
            file=sys.stderr,
        )
        return None, None, NO_GRAPH
    print(
        f"Go package graph loaded in {time.monotonic() - started:.1f}s "
        f"of {GRAPH_TIMEOUT_SECONDS}s",
        file=sys.stderr,
    )
    # Only a loaded graph can use the head's sources, so they are read now.
    deadline = time.monotonic() + HEAD_READ_SECONDS
    pr_sources, reason = head_sources_or_reason(repo, go_files, deadline)
    if main_files:
        main_sources, main_reason = _sources_or_reason(
            repo,
            main_files,
            deadline,
            what="Router Go file(s) main changed after the graph's checkout",
            one="A Router Go file main changed after the graph's checkout",
            reasons=(NO_MAIN_READ, NO_MAIN_READ),
        )
        if main_sources is not None:
            graph = graph.with_sources(main_sources)
        reason = reason or main_reason
    return graph, pr_sources, reason


def read_pull(repo: str, pr_number: int) -> tuple[str, dict]:
    """Read the pull request, and return its head sha and data."""
    pull = gh_json(f"repos/{repo}/pulls/{pr_number}")
    return pull["head"]["sha"], pull


def check(repo: str, pr_number: int, head: str, pull: dict) -> tuple[str, Verdict]:
    """Check the head against main, from the head's pull request data."""
    try:
        run_id = qualifying_run(repo, pr_number, head, pull)
    except GitReadError:
        return head, Verdict(PENDING, reason=NO_CHECKS_READ)
    if run_id is None:
        return head, Verdict(PENDING, reason=NO_GATE)
    base = gate_base(read_plan(repo, run_id))
    if base is None:
        return head, Verdict(PENDING, reason=NO_PLAN)
    try:
        target = read_target_ref(repo, pull["base"]["ref"])
    except GitReadError:
        return head, Verdict(PENDING, reason=NO_TARGET)
    try:
        listed = commits_after(repo, base, target)
    except GitReadError:
        return head, Verdict(PENDING, reason=NO_COMPARE)
    if listed is None:
        return head, Verdict(PENDING, reason=NO_BASE)
    try:
        pull_files = fetch_pr_files(repo, base, head)
    except GitReadError:
        return head, Verdict(PENDING, reason=NO_PR_FILES_READ)
    pr_files, pr_truncated = pull_files.paths, pull_files.truncated
    commits: list[MainCommit] = []
    commit_read_failed = False
    for item in listed:
        try:
            commits.append(fetch_commit(repo, item))
        except GitReadError:
            commit_read_failed = True
    graph, graph_revision, pending_reason, pr_sources = None, None, "", None
    if needs_graph(pr_number, pr_files, commits):
        graph_revision = read_graph_revision()
        if graph_aligned(graph_revision, base, listed):
            graph, pr_sources, pending_reason = graph_and_head_sources(
                repo,
                pull_files.go_files,
                go_files_after_checkout(graph_revision, listed, commits),
            )
        else:
            print(
                f"The Go graph's checkout {graph_revision or '(unknown)'} is not "
                f"the Gate's base {base} or a commit after it up to the target "
                f"{target}; the graph is left out",
                file=sys.stderr,
            )
            pending_reason = NO_GRAPH_REV
    if commit_read_failed:
        pending_reason = pending_reason or NO_COMMIT_READ
    # Module roots only refine the module file rule; skip the listing when
    # neither side changed a module file.
    touched = (*pr_files, *(path for commit in commits for path in commit.files))
    modules = go_module_roots() if any(map(_is_module_file, touched)) else ()
    verdict = evaluate(
        pr_number,
        pr_files,
        base,
        commits,
        pr_truncated,
        graph=graph,
        pending_reason=pending_reason,
        pr_sources=pr_sources,
        modules=modules,
    )
    return head, replace(verdict, target_sha=target, graph_revision=graph_revision)


def collect(repo: str, pr_number: int) -> tuple[str, Verdict]:
    head, pull = read_pull(repo, pr_number)
    return check(repo, pr_number, head, pull)


# The pending status posted right after the head is read, and the one posted
# when the check stops before deciding.
CHECKING = "Stale Base is checking this head"
STOPPED = "Stale Base stopped before deciding; see the run log"


def _post_status(repo: str, head: str, state: str, description: str) -> None:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    run_id = os.environ.get("GITHUB_RUN_ID")
    payload = {
        "state": state,
        "context": STATUS_CONTEXT,
        "description": description,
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


def publish_status(repo: str, head: str, verdict: Verdict) -> None:
    _post_status(repo, head, STATE_TO_STATUS[verdict.state], verdict.description())


def publish_checking(repo: str, head: str) -> None:
    """Post the pending status that says the head is being checked."""
    _post_status(repo, head, STATE_TO_STATUS[PENDING], CHECKING)


def publish_stopped(repo: str, head: str) -> None:
    """Post the pending status for a check that stopped before deciding."""
    _post_status(repo, head, STATE_TO_STATUS[PENDING], STOPPED)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--publish", action="store_true", help="post the commit status")
    parser.add_argument("--summary", type=Path, help="write a Markdown summary here")
    args = parser.parse_args(argv)

    head, pull = read_pull(args.repo, args.pr)
    if args.publish:
        publish_checking(args.repo, head)
    try:
        head, verdict = check(args.repo, args.pr, head, pull)
    except Exception:
        if args.publish:
            publish_stopped(args.repo, head)
        raise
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
