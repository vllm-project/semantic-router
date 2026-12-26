"""Shared content digests for RSI identity and freeze checks."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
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


def directory_digest(root: Path, own: Iterable[Path] = ()) -> str:
    """Digest the files under root, leaving out the campaign's own paths."""

    checksum = hashlib.sha256()
    if not root.is_dir():
        checksum.update(b"missing")
        return checksum.hexdigest()
    own = tuple(own)
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in SKIP_NAMES for part in relative.parts):
            continue
        if not path.is_file() or is_own(path, own):
            continue
        checksum.update(relative.as_posix().encode())
        checksum.update(b"\0")
        checksum.update(file_digest(path).encode())
        checksum.update(b"\0")
    return checksum.hexdigest()


def is_own(path: Path, own: Iterable[Path]) -> bool:
    return any(path == other or other in path.parents for other in own)


def optional_digest(path: Path | None) -> str:
    if path is None:
        return ""
    resolved = path.expanduser().resolve()
    if resolved.is_file():
        return file_digest(resolved)
    if resolved.is_dir():
        return directory_digest(resolved)
    return ""
