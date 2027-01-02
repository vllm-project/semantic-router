"""Shared content digests for RSI identity and freeze checks."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

SKIP_NAMES = {
    ".git",
    ".rsi",
    ".venv",
    ".vllm-sr",  # router replay state, written next to the config
    "__pycache__",
    "node_modules",
    "router-runtime.json",  # router startup status, written next to the config
}


def file_digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def directory_digest(root: Path, exclude: Sequence[Path] = ()) -> str:
    checksum = hashlib.sha256()
    if not root.is_dir():
        checksum.update(b"missing")
        return checksum.hexdigest()
    resolved = root.expanduser().resolve()
    owned = tuple(path.expanduser().resolve() for path in exclude)
    for path in sorted(resolved.rglob("*")):
        relative = path.relative_to(resolved)
        if any(part in SKIP_NAMES for part in relative.parts):
            continue
        if is_owned(path, owned):
            continue
        if not path.is_file():
            continue
        checksum.update(relative.as_posix().encode())
        checksum.update(b"\0")
        checksum.update(file_digest(path).encode())
        checksum.update(b"\0")
    return checksum.hexdigest()


def optional_digest(path: Path | None) -> str:
    if path is None:
        return ""
    resolved = path.expanduser().resolve()
    if resolved.is_file():
        return file_digest(resolved)
    if resolved.is_dir():
        return directory_digest(resolved)
    return ""


def is_owned(path: Path, owned: Sequence[Path]) -> bool:
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        resolved = path.expanduser().absolute()
    return any(resolved == item or item in resolved.parents for item in owned)
