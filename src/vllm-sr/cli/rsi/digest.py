"""Shared content digests for RSI identity and freeze checks."""

from __future__ import annotations

import hashlib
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


def directory_digest(root: Path) -> str:
    checksum = hashlib.sha256()
    if not root.is_dir():
        checksum.update(b"missing")
        return checksum.hexdigest()
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_NAMES for part in path.parts):
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        checksum.update(relative.encode())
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
