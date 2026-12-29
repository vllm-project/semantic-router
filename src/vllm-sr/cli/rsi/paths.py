"""Resolve RSI paths so later commands do not depend on the agent cwd."""

from __future__ import annotations

from pathlib import Path
from typing import Any

STATE_NAME = "state.json"
DEFAULT_WORKDIR = Path(".rsi")
_PATH_KEYS = ("model_root", "router_bin", "adapter", "data")


def resolve_session_workdir(workdir: Path, *, cwd: Path | None = None) -> Path:
    """Keep the default `.rsi` session visible after the agent changes directory."""

    cwd = (cwd or Path.cwd()).expanduser().resolve()
    given = workdir.expanduser()
    if given.is_absolute():
        return given.resolve()
    local = (cwd / given).resolve()
    if given.as_posix() != DEFAULT_WORKDIR.as_posix():
        return local
    if (local / STATE_NAME).is_file():
        return local
    stop = _git_toplevel(cwd) or _project_root(cwd)
    if stop is None:
        return local
    for parent in (cwd, *cwd.parents):
        candidate = parent / DEFAULT_WORKDIR
        if (candidate / STATE_NAME).is_file():
            return candidate.resolve()
        if parent == stop:
            break
    return local


def freeze_intent_paths(
    intent: dict[str, Any], *, cwd: Path | None = None
) -> dict[str, Any]:
    """Rewrite campaign paths to absolute locations frozen at init or start."""

    cwd = (cwd or Path.cwd()).expanduser().resolve()
    paths = dict(intent.get("paths") or {})
    source = resolve_source_root(Path(str(paths.get("source_root") or ".")), cwd=cwd)
    paths["source_root"] = str(source)
    paths["config"] = str(
        resolve_config(Path(str(paths.get("config") or "config.yaml")), source, cwd=cwd)
    )
    for key in _PATH_KEYS:
        value = str(paths.get(key) or "").strip()
        if value:
            paths[key] = str(_resolve(Path(value), cwd))
    intent["paths"] = paths
    measure = dict(intent.get("measure") or {})
    manifest = str(measure.get("manifest") or "").strip()
    if manifest:
        measure["manifest"] = str(_resolve(Path(manifest), cwd))
        intent["measure"] = measure
    return intent


def resolve_source_root(source_root: Path, *, cwd: Path | None = None) -> Path:
    cwd = (cwd or Path.cwd()).expanduser().resolve()
    resolved = _resolve(source_root, cwd)
    if _looks_like_project(resolved):
        return resolved
    if source_root.as_posix() in {".", ""}:
        found = _find_project_root(resolved)
        if found is not None:
            return found
    return resolved


def resolve_config(config: Path, source_root: Path, *, cwd: Path | None = None) -> Path:
    cwd = (cwd or Path.cwd()).expanduser().resolve()
    if config.expanduser().is_absolute():
        return config.expanduser().resolve()
    cwd_candidate = (cwd / config).resolve()
    if cwd_candidate.is_file():
        return cwd_candidate
    rooted = (source_root / config).resolve()
    if rooted.is_file():
        return rooted
    return cwd_candidate


def _resolve(path: Path, cwd: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    return (cwd / expanded).resolve()


def _looks_like_project(path: Path) -> bool:
    if (path / "src" / "semantic-router").is_dir() and (
        path / "src" / "vllm-sr"
    ).is_dir():
        return True
    return (path / "go.mod").is_file() and (path / "cmd").is_dir()


def _find_project_root(start: Path) -> Path | None:
    found = _project_root(start)
    if found is not None:
        return found
    return _git_toplevel(start)


def _project_root(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if _looks_like_project(candidate):
            return candidate
    return None


def _git_toplevel(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate.resolve()
    return None
