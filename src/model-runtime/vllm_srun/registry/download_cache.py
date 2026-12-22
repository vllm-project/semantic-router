"""Reclaim Hub download attempts left on the model volume after a crash."""

from __future__ import annotations

import logging
import os
import re
import stat
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

log = logging.getLogger("vllm_srun")

# The Hub gives each new attempt an eight-hex nonce. Older Hub clients use
# <etag>.incomplete for resumable downloads, so leave those files alone.
ATTEMPT_FILE = re.compile(r"([0-9a-f]{40}|[0-9a-f]{64})\.[0-9a-f]{8}\.incomplete\Z")
LOCAL_FLOCK_FILESYSTEMS = {"btrfs", "ext4", "overlay", "tmpfs", "xfs", "zfs"}


def reclaim_abandoned_downloads(cache_dir: Path, repo_id: str) -> None:
    """Remove disposable partials only while holding the Hub's existing blob lock."""
    if sys.platform != "linux":
        return

    from huggingface_hub.file_download import repo_folder_name

    repo = repo_folder_name(repo_id=repo_id, repo_type="model")
    try:
        with ExitStack() as opened:
            cache = _open_directory(opened, cache_dir)
            storage = _open_directory(opened, repo, parent=cache)
            blobs = _open_directory(opened, "blobs", parent=storage)
            attempts: dict[str, list[str]] = defaultdict(list)
            for name in os.listdir(blobs):
                if match := ATTEMPT_FILE.fullmatch(name):
                    attempts[match[1]].append(name)
            if not attempts:
                return

            lock_root = _open_directory(opened, ".locks", parent=cache)
            locks = _open_directory(opened, repo, parent=lock_root)
            if not _has_shared_flock(blobs, locks):
                log.debug(
                    "Skipping partial download cleanup in %s: no shared flock",
                    cache_dir,
                )
                return
            removed = sum(
                _reclaim_blob_attempts(blobs, locks, etag, names)
                for etag, names in attempts.items()
            )
    except FileNotFoundError:
        return  # The Hub has not created this cache or its lock directory yet.
    except OSError as exc:
        log.debug("Could not inspect the Hub cache for %s: %s", repo_id, exc)
        return
    if removed:
        log.info("Removed %d abandoned Hub download files for %s", removed, repo_id)


def _open_directory(
    opened: ExitStack, name: str | Path, *, parent: int | None = None
) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY
    if parent is not None:
        flags |= os.O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent)
    opened.callback(os.close, fd)
    return fd


def _mount_id(fd: int) -> str | None:
    with open(f"/proc/self/fdinfo/{fd}", encoding="ascii") as info:
        for line in info:
            if line.startswith("mnt_id:"):
                return line.split()[1]
    return None


def _has_shared_flock(blobs: int, locks: int) -> bool:
    # On NFS, flock can report success for an exclusively client-local lock.
    # Check the actual mount of both directories, including bind mounts.
    mount_id = _mount_id(blobs)
    if mount_id is None or mount_id != _mount_id(locks):
        return False
    with open(
        "/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape"
    ) as mounts:
        for entry in mounts:
            if entry.startswith(f"{mount_id} "):
                _, _, details = entry.partition(" - ")
                match details.split():
                    case [filesystem, _, options]:
                        return _mount_supports_flock(filesystem, options)
                    case _:
                        return False
    return False


def _mount_supports_flock(filesystem: str, options: str) -> bool:
    if filesystem in LOCAL_FLOCK_FILESYSTEMS:
        return True
    mount_options = options.split(",")
    return (
        filesystem in {"nfs", "nfs4"}
        and "local_lock=none" in mount_options
        and "nolock" not in mount_options
    )


def _reclaim_blob_attempts(blobs: int, locks: int, etag: str, names: list[str]) -> int:
    from fcntl import LOCK_EX, LOCK_NB, flock

    lock_name = f"{etag}.lock"
    removed = 0
    try:
        # Do not manufacture a lock for an unrecognized cache entry, follow a
        # symlink, or replace the lock inode the Hub uses to serialize writers.
        fd = os.open(lock_name, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=locks)
        try:
            lock_stat = os.fstat(fd)
            if not stat.S_ISREG(lock_stat.st_mode):
                return 0
            flock(fd, LOCK_EX | LOCK_NB)
            # A Hub client can unlink its lock file on release. If it did so
            # between open and flock, this descriptor cannot guard the blob.
            current = os.stat(lock_name, dir_fd=locks, follow_symlinks=False)
            # A soft-lock marker contains the writer's identity and is not
            # protected by flock, even if the kernel supports flock now.
            if current.st_size or not os.path.samestat(lock_stat, current):
                return 0
            for name in names:
                try:
                    entry = os.stat(name, dir_fd=blobs, follow_symlinks=False)
                    if stat.S_ISREG(entry.st_mode):
                        os.unlink(name, dir_fd=blobs)
                        removed += 1
                except FileNotFoundError:
                    continue
        finally:
            os.close(fd)
    except (BlockingIOError, FileNotFoundError):
        pass  # A writer holds the lock, or the file no longer needs cleanup.
    except OSError as exc:
        log.debug("Could not reclaim partial downloads for Hub blob %s: %s", etag, exc)
    return removed
