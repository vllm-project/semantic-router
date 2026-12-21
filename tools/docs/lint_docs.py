#!/usr/bin/env python3
"""Lint the current docs pages for health.

Checks each page under website/docs for its length, agent-note smells (process
talk, version-by-version notes, PR history, internal test names), frontmatter,
headings, and a place in the sidebar, and checks that every link into the docs,
from the pages and from the rest of the repository, reaches a page and an
anchor that exist.

The rules and the pages each rule skips are in tools/docs/docs_lint.yaml.
Findings left for a follow-up are in tools/docs/docs_lint_allowlist.yaml, each
with a reason and an issue; an entry that no longer matches a finding fails,
so that list only shrinks. How to fix each finding:
website/docs/community/documentation.md#docs-lint.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import posixpath
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path("tools/docs/docs_lint.yaml")
ALLOWLIST = Path("tools/docs/docs_lint_allowlist.yaml")
GUIDE = "https://vllm-sr.ai/docs/community/documentation#docs-lint"

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
EXPLICIT_ID = re.compile(r"\s*\{#([^}\s]+)\}\s*$")
HTML_ID = re.compile(r"""\b(?:id|name)=["']([^"']+)["']""")
LINK = re.compile(
    r"(?<!!)\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)"
)
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
TAG = re.compile(r"</?[A-Za-z][^>]*>")
SITE_LINK = re.compile(
    r"https?://(?:www\.)?vllm-sr\.ai(/docs(?:/[A-Za-z0-9_.~%/-]*)?)(?:#([A-Za-z0-9_.~%-]+))?"
)
WORD = re.compile(r"[A-Za-z0-9]")
VERSIONED = re.compile(r"^/docs/(?:v\d+\.\d+|next)(?:/|$)")
INVALID = "\0invalid"
MDX_STATEMENT = re.compile(
    r"^(?:import\s.+\sfrom\s+['\"]|import\s+['\"]|export\s+(?:const|default|function|let)\b)"
)
TEXT_SUFFIXES = {
    ".go",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".cjs",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".mdx",
    ".sh",
    ".txt",
    ".html",
    ".tmpl",
    ".j2",
    ".rst",
}


@dataclass
class Page:
    rel: str
    doc_id: str
    url: str
    frontmatter: dict
    lines: list[str]
    body_start: int
    prose: list[tuple[int, str]] = field(default_factory=list)
    headings: list[tuple[int, int, str]] = field(default_factory=list)
    # Docusaurus checks links within the site against heading anchors only; a
    # browser also scrolls to an HTML id, which links from outside the site use.
    anchors: set[str] = field(default_factory=set)
    html_ids: set[str] = field(default_factory=set)
    links: list[tuple[int, str]] = field(default_factory=list)
    words: int = 0


@dataclass(frozen=True)
class Finding:
    page: str
    rule: str
    severity: str
    line: int | None
    message: str

    def render(self, docs: str) -> str:
        where = (
            f"{docs}/{self.page}" if not self.page.startswith("/") else self.page[1:]
        )
        line = f":{self.line}" if self.line else ""
        return f"{where}{line}: {self.severity} [{self.rule}] {self.message}"


def matches(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def split_frontmatter(text: str) -> tuple[dict, list[str], int]:
    lines = text.split("\n")
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                try:
                    data = yaml.safe_load("\n".join(lines[1:index])) or {}
                except yaml.YAMLError as error:
                    data = {INVALID: str(error).replace("\n", " ")}
                return (
                    (data if isinstance(data, dict) else {}),
                    lines[index + 1 :],
                    index + 2,
                )
    return {}, lines, 1


def strip_inline(text: str) -> str:
    """The text a heading renders, for its anchor: no markup, links as their text."""
    text = EXPLICIT_ID.sub("", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = INLINE_CODE.sub(lambda m: m.group(2), text)
    text = TAG.sub("", text)
    text = re.sub(r"(\*\*|__|\*|~~)(.+?)\1", r"\2", text)
    return text.strip()


def slugify(text: str) -> str:
    """github-slugger, which Docusaurus uses for heading anchors."""
    return re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")


def page_url(rel: str, frontmatter: dict) -> str:
    directory, name = posixpath.split(rel)
    stem = name.rsplit(".", 1)[0]
    slug = frontmatter.get("slug")
    if isinstance(slug, str):
        joined = slug if slug.startswith("/") else posixpath.join("/", directory, slug)
        return "/docs" + posixpath.normpath(joined).rstrip("/")
    if stem.lower() in {"index", "readme"} or stem == posixpath.basename(directory):
        return "/docs/" + directory + "/" if directory else "/docs/"
    return "/docs/" + posixpath.join(directory, stem)


def parse_page(rel: str, text: str) -> Page:
    frontmatter, lines, body_start = split_frontmatter(text)
    doc_id = rel.rsplit(".", 1)[0]
    if isinstance(frontmatter.get("id"), str):
        doc_id = posixpath.join(posixpath.dirname(doc_id), frontmatter["id"])
    page = Page(rel, doc_id, page_url(rel, frontmatter), frontmatter, lines, body_start)
    fence: str | None = None
    in_comment = False
    seen: dict[str, int] = {}
    for offset, raw_line in enumerate(lines):
        number = body_start + offset
        marker = FENCE.match(raw_line)
        if fence:
            closing = (
                marker
                and marker.group(1)[0] == fence[0]
                and len(marker.group(1)) >= len(fence)
            )
            if closing and not raw_line.strip()[len(marker.group(1)) :].strip():
                fence = None
            continue
        if marker and not in_comment:
            fence = marker.group(1)
            continue
        line, in_comment = strip_comments(raw_line, in_comment)
        if not line.strip() or MDX_STATEMENT.match(line):
            continue
        heading = HEADING.match(line)
        if heading:
            level, raw = len(heading.group(1)), heading.group(2)
            explicit = EXPLICIT_ID.search(raw)
            visible = strip_inline(raw)
            page.headings.append((number, level, visible))
            base = slugify(visible)
            count = seen.get(base, 0)
            seen[base] = count + 1
            page.anchors.add(
                explicit.group(1)
                if explicit
                else (base if count == 0 else f"{base}-{count}")
            )
        page.html_ids.update(HTML_ID.findall(line))
        page.prose.append((number, line))
        page.links.extend(
            (number, target) for target in LINK.findall(INLINE_CODE.sub(" ", line))
        )
    page.words = sum(count_words(line) for _, line in page.prose)
    return page


def strip_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    """A line without its HTML and MDX comments, and whether a comment stays open."""
    masked = INLINE_CODE.sub(lambda m: "`" * len(m.group(0)), line)
    kept, index = "", 0
    while index <= len(line):
        marks = ("-->", "*/}") if in_comment else ("<!--", "{/*")
        found = [
            (masked.find(mark, index), mark)
            for mark in marks
            if masked.find(mark, index) >= 0
        ]
        if not found:
            if not in_comment:
                kept += line[index:]
            break
        position, mark = min(found)
        if not in_comment:
            kept += line[index:position]
        index, in_comment = position + len(mark), not in_comment
    return kept, in_comment


def count_words(line: str) -> int:
    line = re.sub(r"\]\([^)]*\)", "]", line)
    line = TAG.sub(" ", line)
    line = re.sub(r"^\s*:::\w*", "", line)
    return sum(1 for token in line.replace("|", " ").split() if WORD.search(token))


def sidebar_coverage(text: str) -> tuple[set[str], list[str]]:
    referenced = set(re.findall(r"""['"]([A-Za-z0-9_./-]+)['"]""", text))
    autogenerated = re.findall(r"""dirName:\s*['"]([^'"]+)['"]""", text)
    return referenced, autogenerated


def redirect_targets(text: str) -> dict[str, str]:
    """Old docs paths the client redirects send on, from docusaurus.config.ts."""
    targets: dict[str, str] = {}
    for sources, target in re.findall(
        r"from:\s*\[([^\]]*)\]\s*,\s*to:\s*['\"]([^'\"]+)['\"]", text
    ):
        for source in re.findall(r"""['"]([^'"]+)['"]""", sources):
            targets[source.strip("/")] = target.strip("/")
    for source, target in re.findall(
        r"from:\s*['\"]([^'\"]+)['\"]\s*,\s*to:\s*['\"]([^'\"]+)['\"]", text
    ):
        if re.match(r"^/docs(/|$)", source) and target.startswith("/docs/"):
            targets[source[len("/docs") :].strip("/")] = target[len("/docs/") :].strip(
                "/"
            )
    released = re.search(r"releasedOnlyDocs\s*=\s*\[([^\]]*)\]", text)
    if released:
        for source in re.findall(r"""['"]([^'"]+)['"]""", released.group(1)):
            targets[source.strip("/")] = ""
    return targets


class Linter:
    def __init__(self, root: Path, config: dict):
        self.root = root
        self.config = config
        self.docs = config.get("docs", "website/docs")
        docs_dir = root / self.docs
        self.pages: dict[str, Page] = {}
        for path in sorted(docs_dir.rglob("*")):
            if path.suffix not in {".md", ".mdx"} or not path.is_file():
                continue
            rel = path.relative_to(docs_dir).as_posix()
            if any(part.startswith("_") for part in rel.split("/")):
                continue
            self.pages[rel] = parse_page(rel, path.read_text(encoding="utf-8"))
        self.by_url = {page.url.rstrip("/"): page for page in self.pages.values()}
        self.by_file = {
            posixpath.join("/", rel): page for rel, page in self.pages.items()
        }
        config_ts = root / config.get("redirects", "website/docusaurus.config.ts")
        self.redirects = (
            redirect_targets(config_ts.read_text(encoding="utf-8"))
            if config_ts.exists()
            else {}
        )
        self.findings: list[Finding] = []

    def skips(self, rel: str, rule: str) -> bool:
        for exemption in self.config.get("exemptions", []):
            if matches(rel, exemption["paths"]) and any(
                rule == skipped or rule.startswith(skipped + ":")
                for skipped in exemption["rules"]
            ):
                return True
        return False

    def add(self, page: str, rule: str, severity: str, line: int | None, message: str):
        if not page.startswith("/") and self.skips(page, rule):
            return
        self.findings.append(Finding(page, rule, severity, line, message))

    def run(self) -> list[Finding]:
        for page in self.pages.values():
            self.check_length(page)
            self.check_smells(page)
            self.check_frontmatter(page)
            self.check_headings(page)
            self.check_links(page)
        self.check_orphans()
        self.check_titles()
        self.check_repository_links()
        return self.findings

    def check_length(self, page: Page):
        limits = self.config["length"]
        lines = len(page.lines)
        for severity, key in (("error", "fail"), ("warning", "warn")):
            words_limit, lines_limit = limits[key]["words"], limits[key]["lines"]
            if page.words > words_limit or lines > lines_limit:
                self.add(
                    page.rel,
                    "length",
                    severity,
                    None,
                    f"{page.words} words and {lines} lines; the {key} limit is "
                    f"{words_limit} words or {lines_limit} lines. Split it by task, "
                    "or move reference detail to a reference page.",
                )
                return

    def check_smells(self, page: Page):
        for smell in self.config.get("smells", []):
            pattern = re.compile(
                smell["pattern"],
                0 if smell.get("case_sensitive", True) else re.IGNORECASE,
            )
            for number, line in page.prose:
                text = (
                    line
                    if smell.get("code_spans", False)
                    else INLINE_CODE.sub(" ", line)
                )
                hit = pattern.search(text)
                if hit:
                    self.add(
                        page.rel,
                        f"smell:{smell['id']}",
                        "error",
                        number,
                        f"\"{hit.group(0).strip()}\": {smell['message']}",
                    )

    def check_frontmatter(self, page: Page):
        if INVALID in page.frontmatter:
            self.add(
                page.rel,
                "frontmatter:yaml",
                "error",
                2,
                f"the frontmatter isn't valid YAML: {page.frontmatter[INVALID]}",
            )
            return
        for key in self.config.get("frontmatter", ["title", "description"]):
            value = page.frontmatter.get(key)
            if not isinstance(value, str) or not value.strip():
                self.add(
                    page.rel,
                    f"frontmatter:{key}",
                    "error",
                    None,
                    f"no `{key}` in the frontmatter.",
                )

    def check_headings(self, page: Page):
        h1 = [line for line, level, _ in page.headings if level == 1]
        if len(h1) > 1:
            self.add(
                page.rel,
                "headings",
                "error",
                h1[1],
                f"{len(h1)} H1 headings; a page has one, its title.",
            )
        if h1 and page.headings[0][1] != 1:
            self.add(
                page.rel,
                "headings",
                "error",
                h1[0],
                "the H1 comes after other headings; it must come first.",
            )
        previous = 1
        for line, level, text in page.headings:
            if level > previous + 1:
                self.add(
                    page.rel,
                    "headings",
                    "error",
                    line,
                    f'"{text}" is an H{level} under an H{previous}; don\'t skip a level.',
                )
            previous = level

    def check_orphans(self):
        sidebars = self.root / self.config.get("sidebars", "website/sidebars.ts")
        referenced, autogenerated = sidebar_coverage(
            sidebars.read_text(encoding="utf-8")
        )
        for page in self.pages.values():
            if page.frontmatter.get("unlisted") or page.frontmatter.get("draft"):
                continue
            if page.doc_id in referenced or any(
                page.doc_id.startswith(d.rstrip("/") + "/") for d in autogenerated
            ):
                continue
            self.add(
                page.rel,
                "orphan",
                "error",
                None,
                "no sidebar lists this page. Add it to website/sidebars.ts, or remove it with a redirect.",
            )

    def check_titles(self):
        seen: dict[str, str] = {}
        for page in self.pages.values():
            title = page.frontmatter.get("title")
            if not isinstance(title, str):
                continue
            key = title.strip().lower()
            if key in seen:
                self.add(
                    page.rel,
                    "duplicate-title",
                    "warning",
                    None,
                    f'"{title}" is also the title of {seen[key]}; search shows both alike.',
                )
            else:
                seen[key] = page.rel

    def resolve(self, url: str) -> tuple[Page | None, bool]:
        """The page a /docs URL reaches, following redirects; and whether it exists at all."""
        key = url.rstrip("/") or "/docs"
        for _ in range(5):
            if key in self.by_url:
                return self.by_url[key], True
            old = key[len("/docs/") :] if key.startswith("/docs/") else ""
            if (old or key == "/docs") and old in self.redirects:
                target = self.redirects[old]
                if not target:
                    return None, True
                key = "/docs/" + target.rstrip("/")
                continue
            return None, False
        return None, False

    def target_of(
        self, page: Page, target: str
    ) -> tuple[str | None, str | None, Page | None]:
        """The URL a link in a page reaches, its anchor, and the page when it's a file link."""
        target, _, anchor = target.partition("#")
        target = target.split("?", 1)[0]
        if not target:
            return page.url, anchor or None, page
        site = SITE_LINK.fullmatch(target)
        if site:
            return site.group(1), anchor or None, None
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
            return None, None, None
        if target.startswith("/"):
            return (
                (target if target.startswith("/docs") else None),
                anchor or None,
                None,
            )
        if target.endswith((".md", ".mdx")):
            # Docusaurus tries the linking file's folder first, then the docs root.
            for base in (posixpath.join("/", posixpath.dirname(page.rel)), "/"):
                file = posixpath.normpath(
                    posixpath.join(base, target.removeprefix("@site/docs/"))
                )
                if file in self.by_file:
                    return None, anchor or None, self.by_file[file]
            return None, anchor or None, Page(target, "", "", {}, [], 0)
        base = page.url if page.url.endswith("/") else posixpath.dirname(page.url) + "/"
        return posixpath.normpath(posixpath.join(base, target)), anchor or None, None

    def check_links(self, page: Page):
        for number, raw in page.links:
            url, anchor, file_page = self.target_of(page, raw)
            if file_page is not None and not file_page.url:
                self.add(
                    page.rel,
                    "link",
                    "error",
                    number,
                    f"{raw} links to a file that isn't a docs page.",
                )
                continue
            if file_page is None:
                if not url or not url.startswith("/docs") or VERSIONED.match(url):
                    continue
                file_page, exists = self.resolve(url)
                if not exists:
                    self.add(
                        page.rel,
                        "link",
                        "error",
                        number,
                        f"{raw} reaches {url}, which is no page and no redirect.",
                    )
                    continue
            if anchor and file_page is not None and anchor not in file_page.anchors:
                hint = (
                    " An HTML id doesn't count: Docusaurus checks links against headings."
                    if anchor in file_page.html_ids
                    else ""
                )
                self.add(
                    page.rel,
                    "link",
                    "error",
                    number,
                    f"{raw}: {file_page.rel} has no heading `{anchor}`.{hint}",
                )

    def repository_files(self) -> list[Path]:
        sources = self.config.get("link_sources", [])
        ignored = self.config.get("link_sources_ignore", [])
        try:
            listed = subprocess.run(
                ["git", "ls-files", "-z"],
                cwd=self.root,
                capture_output=True,
                check=True,
            )
            files = [name for name in listed.stdout.decode().split("\0") if name]
        except (OSError, subprocess.CalledProcessError):
            files = []
            skip = {
                ".git",
                "node_modules",
                "build",
                ".docusaurus",
                "dist",
                "__pycache__",
            }
            for directory, subdirs, names in os.walk(self.root):
                subdirs[:] = [
                    d for d in subdirs if d not in skip and not d.startswith(".venv")
                ]
                base = Path(directory).relative_to(self.root).as_posix()
                files.extend(
                    posixpath.join(base, name) if base != "." else name
                    for name in names
                )
        return [
            self.root / name
            for name in files
            if matches(name, sources)
            and not matches(name, ignored)
            and Path(name).suffix in TEXT_SUFFIXES
        ]

    def check_repository_links(self):
        for path in self.repository_files():
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel = "/" + path.relative_to(self.root).as_posix()
            for number, line in enumerate(text.split("\n"), 1):
                for match in SITE_LINK.finditer(line):
                    url, anchor = match.group(1), match.group(2)
                    if VERSIONED.match(url):
                        continue
                    page, exists = self.resolve(url)
                    if not exists:
                        self.add(
                            rel,
                            "link",
                            "error",
                            number,
                            f"{match.group(0)} is no docs page and no redirect.",
                        )
                    elif (
                        anchor
                        and page is not None
                        and anchor not in page.anchors | page.html_ids
                    ):
                        self.add(
                            rel,
                            "link",
                            "error",
                            number,
                            f"{match.group(0)}: {page.rel} has no heading or id `{anchor}`.",
                        )


def load_allowlist(text: str) -> tuple[list[dict], list[str]]:
    data = yaml.safe_load(text) or {}
    entries, problems = data.get("entries") or [], []
    for index, entry in enumerate(entries):
        for key in ("page", "rules", "reason", "issue"):
            if not entry.get(key):
                problems.append(
                    f"allowlist entry {index + 1} ({entry.get('page', '?')}) has no `{key}`."
                )
        issue = str(entry.get("issue", ""))
        if issue and not re.match(
            r"^https://github\.com/vllm-project/semantic-router/issues/\d+$", issue
        ):
            problems.append(
                f"allowlist entry for {entry.get('page')}: `issue` must link a semantic-router issue."
            )
    return entries, problems


def allowed_pairs(entries: list[dict]) -> set[tuple[str, str]]:
    return {
        (entry.get("page", ""), rule)
        for entry in entries
        for rule in entry.get("rules") or []
    }


def base_allowlist(root: Path, ref: str) -> str | None:
    try:
        shown = subprocess.run(
            ["git", "show", f"{ref}:{ALLOWLIST.as_posix()}"],
            cwd=root,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return shown.stdout.decode()


def apply_allowlist(
    findings: list[Finding], entries: list[dict], base: list[dict] | None
) -> tuple[list[Finding], list[str]]:
    allowed = allowed_pairs(entries)
    used: set[tuple[str, str]] = set()
    remaining = []
    for finding in findings:
        key = next(
            (
                (finding.page, rule)
                for page, rule in allowed
                if page == finding.page
                and (finding.rule == rule or finding.rule.startswith(rule + ":"))
            ),
            None,
        )
        if finding.severity == "error" and key:
            used.add(key)
            continue
        remaining.append(finding)
    problems = [
        f"allowlist: {page} no longer breaks `{rule}`; remove it from {ALLOWLIST.as_posix()}."
        for page, rule in sorted(allowed - used)
    ]
    if base is not None:
        problems += [
            f"allowlist: {page} `{rule}` is new. Fix the page instead; the allowlist only shrinks."
            for page, rule in sorted(allowed - allowed_pairs(base))
        ]
    return remaining, problems


def report(linter: Linter) -> dict:
    user = [p for p in linter.pages.values() if not linter.skips(p.rel, "length")]
    words = [p.words for p in user]
    limits = linter.config["length"]
    errors = [f for f in linter.findings if f.severity == "error"]
    return {
        "pages": len(linter.pages),
        "length_checked_pages": len(user),
        "median_words": int(statistics.median(words)) if words else 0,
        "max_words": max(words) if words else 0,
        "max_words_page": max(user, key=lambda p: p.words).rel if user else "",
        "over_warn": sum(
            1
            for p in user
            if p.words > limits["warn"]["words"]
            or len(p.lines) > limits["warn"]["lines"]
        ),
        "over_fail": sum(
            1
            for p in user
            if p.words > limits["fail"]["words"]
            or len(p.lines) > limits["fail"]["lines"]
        ),
        "orphans": sum(1 for f in errors if f.rule == "orphan"),
        "broken_links": sum(1 for f in errors if f.rule == "link"),
        "smells": sum(1 for f in errors if f.rule.startswith("smell:")),
        "frontmatter": sum(1 for f in errors if f.rule.startswith("frontmatter")),
        "headings": sum(1 for f in errors if f.rule == "headings"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--base-ref", help="fail on allowlist entries this ref's allowlist lacks"
    )
    parser.add_argument(
        "--report", action="store_true", help="print page metrics as JSON"
    )
    parser.add_argument(
        "--json", type=Path, help="write every finding and page metric to this file"
    )
    parser.add_argument("--quiet", action="store_true", help="print errors only")
    args = parser.parse_args(argv)

    config = yaml.safe_load((args.root / CONFIG).read_text(encoding="utf-8"))
    linter = Linter(args.root, config)
    findings = linter.run()
    entries, problems = load_allowlist(
        (args.root / ALLOWLIST).read_text(encoding="utf-8")
    )
    base = None
    if args.base_ref:
        text = base_allowlist(args.root, args.base_ref)
        base = load_allowlist(text)[0] if text is not None else None
    remaining, stale = apply_allowlist(findings, entries, base)
    problems += stale

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "metrics": report(linter),
                    "pages": {
                        p.rel: {"words": p.words, "lines": len(p.lines), "url": p.url}
                        for p in linter.pages.values()
                    },
                    "findings": [f.__dict__ for f in findings],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.report:
        print(json.dumps(report(linter), indent=2))

    errors = [f for f in remaining if f.severity == "error"]
    warnings = [f for f in remaining if f.severity == "warning"]
    for finding in sorted(
        remaining, key=lambda f: (f.severity != "error", f.page, f.line or 0)
    ):
        if finding.severity == "error" or not args.quiet:
            print(finding.render(linter.docs))
    for problem in problems:
        print(f"error {problem}")
    allowed = len(findings) - len(remaining)
    print(
        f"docs lint: {len(linter.pages)} pages, {len(errors) + len(problems)} errors, "
        f"{len(warnings)} warnings, {allowed} allowlisted findings."
    )
    if errors or problems:
        print(f"How to fix each finding: {GUIDE}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
