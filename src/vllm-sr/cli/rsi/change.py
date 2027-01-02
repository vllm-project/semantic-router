"""Measure whether a candidate changed enough of the mutable RSI surface."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from cli.rsi.digest import SKIP_NAMES

DEFAULT_CORE_PREFIXES = (
    "src/semantic-router/pkg/classification/",
    "src/semantic-router/pkg/routing/",
    "src/semantic-router/pkg/selection/",
    "src/semantic-router/pkg/upstream/",
    "src/semantic-router/pkg/cache/",
    "src/semantic-router/pkg/extproc/",
    "src/semantic-router/pkg/gateway/",
    "src/semantic-router/pkg/systemone/",
    "src/semantic-router/pkg/decision/",
    "src/semantic-router/pkg/latency/",
    "src/semantic-router/pkg/inflight/",
    "src/semantic-router/cmd/",
)


def source_change(
    incumbent_root: Path,
    candidate_root: Path,
    *,
    core_prefixes: tuple[str, ...] | list[str] = DEFAULT_CORE_PREFIXES,
) -> dict[str, Any]:
    """Diff two source trees and count core-business edits."""

    before = _index(incumbent_root)
    after = _index(candidate_root)
    prefixes = tuple(core_prefixes) or DEFAULT_CORE_PREFIXES
    changed_files: list[str] = []
    core_files: list[str] = []
    packages: set[str] = set()
    changed_lines = 0
    core_lines = 0
    for relative in sorted(set(before) | set(after)):
        old = before.get(relative)
        new = after.get(relative)
        if old == new:
            continue
        delta = _line_delta(old, new)
        changed_files.append(relative)
        changed_lines += delta
        package = _core_package(relative, prefixes)
        if package:
            core_files.append(relative)
            core_lines += delta
            packages.add(package)
    return {
        "changed_files": changed_files,
        "changed_lines": changed_lines,
        "core_files": core_files,
        "core_lines": core_lines,
        "core_packages": sorted(packages),
    }


def change_failure(intent: dict[str, Any], report: dict[str, Any]) -> str:
    layer = str(intent.get("layer") or "system")
    if layer == "model" and not report.get("adapter_changed"):
        return "model candidate did not change the adapter"
    rules = ((intent.get("constraints") or {}).get("change")) or {}
    if not rules:
        return ""
    min_lines = rules.get("min_changed_lines")
    if isinstance(min_lines, int) and min_lines > 0:
        measured = int(report.get("core_lines") or report.get("changed_lines") or 0)
        if measured < min_lines:
            return (
                f"core change {measured} lines is below min_changed_lines {min_lines}"
            )
    min_packages = rules.get("min_core_packages")
    if isinstance(min_packages, int) and min_packages > 0:
        packages = report.get("core_packages") or []
        if len(packages) < min_packages:
            return f"core packages {len(packages)} is below min_core_packages {min_packages}"
    return ""


def _index(root: Path) -> dict[str, str]:
    resolved = root.expanduser().resolve()
    files: dict[str, str] = {}
    if not resolved.is_dir():
        return files
    for path in resolved.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(resolved).as_posix()
        if any(part in SKIP_NAMES for part in Path(relative).parts):
            continue
        if relative.endswith("_test.go") or "/testdata/" in f"/{relative}/":
            continue
        try:
            files[relative] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return files


def _line_delta(before: str | None, after: str | None) -> int:
    old = [] if before is None else before.splitlines()
    new = [] if after is None else after.splitlines()
    matcher = SequenceMatcher(a=old, b=new, autojunk=False)
    changed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
    return changed


def _core_package(relative: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if relative.startswith(prefix):
            return prefix.rstrip("/")
    return ""
