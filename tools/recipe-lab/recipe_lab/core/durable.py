"""Commit dependencies before their receipts, including directory entries."""

import os
import tempfile
from pathlib import Path


def sync_directory(path):
    if os.name == "nt":  # No directory fsync in the Windows stdlib.
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_files(paths):
    """The producer has closed these files. Persist nested proof directories too."""
    directories = set()
    for name in paths:
        path = Path(name).absolute()
        # Windows _commit requires a writable handle even without a write.
        with path.open("r+b" if os.name == "nt" else "rb") as source:
            os.fsync(source.fileno())
        directories.update(path.parents)
    for folder in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        sync_directory(folder)


def publish(path, data, *, replace=False):
    """Publish complete bytes on the same filesystem. Default is create-only."""
    path = Path(path)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            staged = Path(output.name)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if replace:
            os.replace(staged, path)
        else:
            os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    sync_directory(path.parent)
