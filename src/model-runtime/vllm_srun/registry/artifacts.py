"""Format-agnostic artifact checks: hashes, inventories and safetensors headers.

Nothing here imports or executes package content; weights are never read,
only safetensors headers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
import tempfile
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

from ..errors import PackageError

HUB_ADDED = (".gitattributes",)
HUB_REPOSITORY_PREFIXES = ("models--", "datasets--", "spaces--")
MAX_SAFETENSORS_HEADER = 256 << 20
HEADER_LENGTH_BYTES = 8
MIN_SAFETENSORS_HEADER = 2
MAX_HASH_THREADS = 8
SUMS_FILE = "SHA256SUMS"
DIGEST_ENV = "VLLM_SRUN_DIGEST_CACHE"
# A file changed less than this long ago is not recorded: a second write in the
# same timestamp tick would leave its stat unchanged.
RACY_NS = 2_000_000_000

log = logging.getLogger("vllm_srun")
_DIGESTS: dict[str, Any] = {}
_COUNTS = {"hashed": 0, "reused": 0}
_COUNTS_LOCK = threading.Lock()


def use_digest_cache(directory: str | None) -> Path | None:
    """Reuse a file's verified digest from ``directory`` while its stat is unchanged; None hashes every file.

    A directory that cannot be created, or that another user can write, is not
    used: the runtime warns and hashes every file.
    """
    _DIGESTS.clear()
    if not directory:
        return None
    path = Path(directory).expanduser().resolve()
    try:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        unsafe = _writable_by_others(path.stat())
    except OSError as exc:
        unsafe = str(exc)
    if unsafe:
        log.warning(
            "not using the digest cache %s: %s; every file is hashed", path, unsafe
        )
        return None
    _DIGESTS["directory"] = path
    return path


def digest_counts() -> tuple[int, int]:
    """Files hashed and digests reused by this process so far."""
    with _COUNTS_LOCK:
        return _COUNTS["hashed"], _COUNTS["reused"]


def sha256_file(path: Path) -> str:
    directory = _DIGESTS.get("directory")
    if directory is None:
        return _hash(Path(path))
    resolved = Path(path).resolve()
    before = _identity(resolved)
    record = directory / f"{hashlib.sha256(os.fsencode(resolved)).hexdigest()}.json"
    entry = _read_record(record)
    known = entry.get("sha256") if isinstance(entry, dict) else None
    if (
        isinstance(known, str)
        and entry.get("path") == str(resolved)
        and entry.get("stat") == before
    ):
        _count("reused")
        return known
    started = time.time_ns()
    digest = _hash(resolved)
    # A file changed while it was read, or too recently to tell apart, is hashed again next time.
    if _identity(resolved) == before and started - before[4] > RACY_NS:
        _record(record, {"path": str(resolved), "stat": before, "sha256": digest})
    return digest


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    _count("hashed")
    return digest.hexdigest()


def _identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _count(name: str) -> None:
    with _COUNTS_LOCK:
        _COUNTS[name] += 1


def _writable_by_others(stat: os.stat_result) -> str | None:
    """Why another user could write a cache entry with this stat, or None; Windows is not checked."""
    if not hasattr(os, "geteuid"):
        return None
    if stat.st_uid != os.geteuid():
        return "it is owned by another user"
    if stat.st_mode & 0o022:
        return "other users can write it"
    return None


def _read_record(record: Path) -> Any:
    """The record's JSON; None when it is missing, malformed or another user could have written it."""
    try:
        with record.open(encoding="utf-8") as stream:
            unsafe = _writable_by_others(os.fstat(stream.fileno()))
            if unsafe:
                log.warning("ignoring the digest record %s: %s", record, unsafe)
                return None
            return json.load(stream)
    except (OSError, ValueError):
        return None


def _record(record: Path, entry: dict[str, Any]) -> None:
    """Write ``entry`` whole or not at all; processes verifying the same file write the same record."""
    temp = None
    try:
        handle, temp = tempfile.mkstemp(dir=record.parent, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(entry, stream)
        os.replace(temp, record)
    except OSError as exc:
        if temp is not None:
            Path(temp).unlink(missing_ok=True)
        if not _DIGESTS.get("warned"):
            _DIGESTS["warned"] = True
            log.warning("cannot record verified digests in %s: %s", record.parent, exc)


def sha256_files(paths: dict[str, Path]) -> dict[str, str]:
    """SHA-256 of each named file; files are read and hashed in parallel (both release the GIL)."""
    if len(paths) <= 1:
        return {name: sha256_file(path) for name, path in paths.items()}
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else ()
    workers = min(len(paths), MAX_HASH_THREADS, len(affinity) or os.cpu_count() or 1)
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="vllm-sr-hash"
    ) as pool:
        return dict(zip(paths, pool.map(sha256_file, paths.values()), strict=True))


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def read_json(path: Path, *, mapping: bool = False) -> Any:
    """A package's JSON file; ``mapping`` requires an object."""
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackageError(f"cannot read {path.name}: {exc}") from exc
    if mapping and not isinstance(value, dict):
        raise PackageError(f"{path.name} must hold a JSON object")
    return value


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def safe_relative(name: str) -> bool:
    relative = PurePosixPath(name)
    return (
        bool(name)
        and not relative.is_absolute()
        and ".." not in relative.parts
        and relative.as_posix() == name
        and "\\" not in name
    )


def transient(relative: PurePosixPath) -> bool:
    """Bytecode and Hugging Face local-dir metadata never count as package content."""
    if relative.parts[:2] == (".cache", "huggingface"):
        return True
    return "__pycache__" in relative.parts and relative.suffix == ".pyc"


def inventory(root: Path, *, ignore_hub_added: bool = True) -> dict[str, str]:
    """SHA-256 of every regular file under ``root``; links and unsafe names are refused.

    A Hub snapshot is a tree of links into the blob store, so links are
    followed only when they resolve inside the Hugging Face cache that holds
    ``root``.
    """
    root = Path(root)
    if not root.is_dir():
        raise PackageError(f"package root is not a directory: {root}")
    store = _snapshot_store(root)
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        relative = PurePosixPath(path.relative_to(root).as_posix())
        name = relative.as_posix()
        if path.is_symlink() and (store is None or not _inside(path.resolve(), store)):
            raise PackageError(f"package contains a link: {name}")
        if path.is_dir() or transient(relative):
            continue
        if ignore_hub_added and name in HUB_ADDED:
            continue
        if not path.is_file() or not safe_relative(name):
            raise PackageError(f"unsafe package entry: {name}")
        files[name] = path
    return sha256_files(files)


def named_files(root: Path, names: Iterable[str]) -> dict[str, str]:
    """SHA-256 of each named file under ``root``, for packages whose manifest does not list them.

    Names must be safe relative paths to regular files. As in ``inventory``, a
    link is followed only inside the Hugging Face cache that holds a Hub
    snapshot; a local package may hold no links.
    """
    root = Path(root)
    if not root.is_dir():
        raise PackageError(f"package root is not a directory: {root}")
    resolved = root.resolve()
    store = _snapshot_store(root)
    files: dict[str, Path] = {}
    for name in sorted(set(names)):
        if not safe_relative(name):
            raise PackageError(f"unsafe package path: {name}")
        target = (root / name).resolve()
        linked = target != resolved / name
        if linked and (store is None or not _inside(target, store)):
            raise PackageError(f"package contains a link: {name}")
        if not target.is_file():
            raise PackageError(f"package file is missing: {name}")
        files[name] = target
    return sha256_files(files)


def _snapshot_store(root: Path) -> Path | None:
    """The Hugging Face cache directory when ``root`` is a Hub snapshot, else None.

    Snapshot files link into their repository's ``blobs/``, and Xet-backed
    caches link those blobs on into a store shared by every repository in the
    cache, so a link may resolve anywhere under the cache directory.
    """
    resolved = root.resolve()
    repository = resolved.parent.parent
    if (
        resolved.parent.name == "snapshots"
        and (repository / "blobs").is_dir()
        and repository.name.startswith(HUB_REPOSITORY_PREFIXES)
    ):
        return repository.parent
    return None


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def safetensors_header(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as stream:
        raw = stream.read(HEADER_LENGTH_BYTES)
        if len(raw) != HEADER_LENGTH_BYTES:
            raise PackageError(f"truncated safetensors header: {path.name}")
        (size,) = struct.unpack("<Q", raw)
        if not MIN_SAFETENSORS_HEADER <= size <= MAX_SAFETENSORS_HEADER:
            raise PackageError(f"invalid safetensors header: {path.name}")
        data = stream.read(size)
        if len(data) != size:
            raise PackageError(f"truncated safetensors header: {path.name}")
    try:
        header = json.loads(data)
    except ValueError as exc:
        # Undecodable bytes and invalid JSON are both permanent package-format
        # failures, not transient load errors: report them as such so the
        # runtime does not retry a header that can never parse.
        raise PackageError(
            f"invalid safetensors header: {path.name}: {str(exc).splitlines()[0]}"
        ) from exc
    if not isinstance(header, dict):
        raise PackageError(f"invalid safetensors header: {path.name}")
    return header


def safetensors_elements(path: Path, prefix: str = "") -> int:
    """Element count from the header only; weights are never read."""
    total = 0
    for name, meta in safetensors_header(path).items():
        if name == "__metadata__" or not name.startswith(prefix):
            continue
        shape = meta.get("shape") if isinstance(meta, dict) else None
        if not isinstance(shape, list) or any(
            type(dim) is not int or dim < 0 for dim in shape
        ):
            raise PackageError(f"invalid tensor shape in {Path(path).name}: {name}")
        total += math.prod(shape)
    return total


def package_file(value: Any, where: str) -> str:
    """``value`` as a file of the package (a safe relative path), or a ``PackageError`` naming ``where``."""
    if not isinstance(value, str) or not safe_relative(value):
        raise PackageError(f"{where} must name a file in the package")
    return value


def read_sums(root: Path, *, required: bool = False) -> dict[str, str]:
    """A package's ``SHA256SUMS`` by file name; empty when it has none, a ``PackageError`` if ``required``."""
    path = Path(root) / SUMS_FILE
    if not path.is_file():
        if required:
            raise PackageError(f"the package has no {SUMS_FILE}")
        return {}
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.strip().partition(" ")
        name = name.strip().lstrip("*")
        if digest and name:
            sums[name] = digest
    return sums
