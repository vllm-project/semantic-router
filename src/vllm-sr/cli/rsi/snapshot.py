"""Snapshot and restore the incumbent RSI workspace."""

from __future__ import annotations

import json
import shutil
from contextlib import suppress
from pathlib import Path
from typing import Any

from cli.rsi.digest import SKIP_NAMES

META_NAME = "snapshot.json"


def snapshot_incumbent(
    workdir: Path,
    name: str,
    intent: dict[str, Any],
    *,
    extra_files: tuple[str, ...] = (),
    extra_dirs: tuple[str, ...] = (),
) -> str:
    campaign = workdir.expanduser().resolve()
    destination = campaign / "snapshots" / name
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths = intent.get("paths") or {}
    config = Path(str(paths.get("config") or "config.yaml")).expanduser()
    source = Path(str(paths.get("source_root") or ".")).expanduser()
    _copy_file(config, destination / "config.yaml")
    if source.is_dir():
        _copy_tree(source, destination / "source", skip=campaign)
    for relative in extra_files:
        current = workdir / relative
        if current.is_file():
            _copy_file(current, destination / relative)
    for relative in extra_dirs:
        current = workdir / relative
        if current.is_dir():
            _copy_tree(current, destination / relative, follow_symlinks=True)
    (destination / META_NAME).write_text(
        json.dumps(
            {
                "config": str(config.resolve()),
                "source_root": str(source.resolve()),
                "extra_files": list(extra_files),
                "extra_dirs": list(extra_dirs),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return str(destination)


def restore_incumbent(workdir: Path, snapshot: str | Path) -> None:
    campaign = workdir.expanduser().resolve()
    root = Path(snapshot).expanduser().resolve()
    meta_path = root / META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"incumbent snapshot is missing: {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    config = Path(str(meta["config"]))
    source = Path(str(meta["source_root"]))
    saved_config = root / "config.yaml"
    if saved_config.is_file():
        _copy_file(saved_config, config)
    saved_source = root / "source"
    if saved_source.is_dir() and source.is_dir():
        _restore_tree(saved_source, source, skip=campaign)
        if saved_config.is_file():
            _copy_file(saved_config, config)
    for relative in meta.get("extra_files") or []:
        current = workdir / str(relative)
        saved = root / str(relative)
        if saved.is_file():
            _copy_file(saved, current)
        elif current.exists():
            current.unlink()
    for relative in meta.get("extra_dirs") or []:
        current = workdir / str(relative)
        saved = root / str(relative)
        if current.exists():
            shutil.rmtree(current)
        if saved.is_dir():
            _copy_tree(saved, current, follow_symlinks=True)


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copy_tree(
    source: Path,
    destination: Path,
    *,
    follow_symlinks: bool = False,
    skip: Path | None = None,
) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(
        source,
        destination,
        ignore=_ignore(skip),
        symlinks=not follow_symlinks,
        dirs_exist_ok=False,
    )


def _ignore(skip: Path | None):
    # The campaign directory may sit inside source_root under any name.
    def ignore(directory: str, names: list[str]) -> set[str]:
        return {
            name
            for name in names
            if name in SKIP_NAMES
            or (skip is not None and Path(directory, name).resolve() == skip)
        }

    return ignore


def _restore_tree(
    snapshot: Path, destination: Path, *, skip: Path | None = None
) -> None:
    expected = {
        path.relative_to(snapshot).as_posix()
        for path in snapshot.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    for path in sorted(destination.rglob("*"), reverse=True):
        if any(part in SKIP_NAMES for part in path.parts):
            continue
        if skip is not None:
            real = path.resolve()
            if real == skip or skip in real.parents:
                continue
        relative = path.relative_to(destination).as_posix()
        if relative in expected:
            continue
        if path.is_file() or path.is_symlink():
            path.unlink()
        elif path.is_dir():
            with suppress(OSError):
                path.rmdir()
    for path in snapshot.rglob("*"):
        target = destination / path.relative_to(snapshot)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        if path.is_symlink():
            target.symlink_to(path.readlink())
        else:
            shutil.copy2(path, target)
