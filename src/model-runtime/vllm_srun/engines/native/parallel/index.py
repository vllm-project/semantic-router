"""A verified checkpoint inventory for native tensor-parallel loading.

The family supplies resolved files and expected digests. Only logical file
names and content determine the snapshot, independently of cache location.
"""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import torch

from ....registry.artifacts import safe_relative, sha256_file, sha256_json

_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


class TensorSlice(Protocol):
    def get_shape(self) -> list[int]: ...
    def get_dtype(self) -> str: ...
    def __getitem__(self, key: slice | tuple[slice, ...], /) -> torch.Tensor: ...


class SliceReader(Protocol):
    def keys(self) -> list[str]: ...
    def get_slice(self, key: str, /) -> TensorSlice: ...


@dataclass(frozen=True, slots=True)
class TensorInfo:
    file: str
    key: str
    shape: tuple[int, ...]
    dtype: torch.dtype


def _identity(info: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular checkpoint file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True, slots=True)
class _Source:
    name: str
    path: Path
    identity: tuple[int, ...]

    def check(self, fd: int) -> None:
        if (
            _identity(os.fstat(fd)) != self.identity
            or _identity(self.path.stat()) != self.identity
        ):
            raise ValueError(f"checkpoint file changed: {self.name}")

    @contextmanager
    def open(self) -> Iterator[SliceReader]:
        from safetensors import safe_open

        with self.path.open("rb") as stream:
            fd = stream.fileno()
            self.check(fd)
            # safe_open takes a path. On Linux pin its mapping to this exact
            # descriptor even if the original name is concurrently replaced.
            path = f"/proc/self/fd/{fd}" if sys.platform == "linux" else str(self.path)
            with safe_open(path, framework="pt", device="cpu") as reader:
                self.check(fd)
                yield cast(SliceReader, reader)
            self.check(fd)


@dataclass(frozen=True, slots=True)
class TensorIndex:
    digest: str
    tensors: tuple[TensorInfo, ...]
    _sources: tuple[_Source, ...]

    def revalidate(self) -> None:
        """Reject changed files on each worker before authorizing any allocation."""
        for source in self._sources:
            with source.path.open("rb") as stream:
                source.check(stream.fileno())

    @contextmanager
    def open(self, file: str) -> Iterator[SliceReader]:
        """Open one indexed file for copying slices within this scope."""
        for source in self._sources:
            if source.name == file:
                with source.open() as reader:
                    yield reader
                return
        raise ValueError(f"unindexed checkpoint file: {file}")


def inspect_headers(files: Mapping[str, tuple[Path, str]]) -> TensorIndex:
    """Verify the snapshot once and index shapes without constructing tensors."""
    if not files:
        raise ValueError("empty checkpoint file list")
    digests: dict[str, str] = {}
    sources: list[_Source] = []
    tensors: list[TensorInfo] = []
    for name, (path, expected) in sorted(files.items()):
        if not safe_relative(name) or name == "." or "\0" in name:
            raise ValueError(f"unsafe checkpoint file name: {name!r}")
        source = _Source(name, path, _identity(path.stat()))
        if sha256_file(path) != expected:
            raise ValueError(f"checkpoint digest mismatch: {name}")
        digests[name] = expected
        sources.append(source)
        with source.open() as reader:
            for key in sorted(reader.keys()):
                view = reader.get_slice(key)
                dtype = _DTYPES.get(view.get_dtype())
                if dtype is None:
                    raise ValueError(f"unsupported checkpoint dtype for {name}:{key}")
                tensors.append(TensorInfo(name, key, tuple(view.get_shape()), dtype))
    return TensorIndex(sha256_json(digests), tuple(tensors), tuple(sources))
