"""Native worker placement, TP group and memory accounting, independent of model layout."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ....distributed.cuda import CUDADevices
from ....distributed.gloo import GlooTPGroup
from ....distributed.nccl import NCCLTPGroup
from ....distributed.topology import Replica
from ....execution.bootstrap import DeviceBudgetError, DeviceGroup, RankMemory
from .linear import TPGroup


class MemoryMonitor(Protocol):
    def loaded(self) -> None: ...

    def workspace_bytes(self, estimate: int) -> int: ...

    def available(self, required: int) -> int: ...

    def completed(self, kv: int) -> None: ...

    def report(self, live: int) -> RankMemory: ...


@dataclass(frozen=True)
class RankDevice:
    device: torch.device
    tp: TPGroup
    free: Callable[[], int]
    initialized: int = 0
    monitor: MemoryMonitor | None = None
    total_bytes: int | None = None


class NativeBackend(Protocol):
    """The same backend selects worker devices and binds their group to local layers."""

    @property
    def placement(self) -> DeviceGroup | None: ...

    def bind(
        self, replica: Replica, rank: int, group: Any, weights: int, limit: int
    ) -> RankDevice: ...


def _free() -> int:
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


class CPUBackend:
    placement = None

    def bind(
        self, replica: Replica, rank: int, group: Any, weights: int, limit: int
    ) -> RankDevice:
        return RankDevice(torch.device("cpu"), GlooTPGroup(replica, rank, group), _free)


@dataclass
class _Memory:
    rank: int
    ordinal: int
    weight_bytes: int
    initialized: int
    initial_reserved: int
    limit: int
    loaded_bytes: int = 0
    peak_kv: int = 0

    def free(self) -> int:
        return int(torch.cuda.mem_get_info(self.ordinal)[0])

    def workspace_bytes(self, estimate: int) -> int:
        # Leave 25% for allocator rounding, library scratch and fragmentation.
        # This is headroom, not a guarantee. Keep the post-run peak check.
        return estimate + (estimate + 3) // 4

    def _room(self) -> int:
        free, total = torch.cuda.mem_get_info(self.ordinal)
        growth = torch.cuda.memory_reserved(self.ordinal) - self.initial_reserved
        used = max(total - free, self.initialized + growth)
        return max(0, min(free, self.limit - used))

    def available(self, required: int) -> int:
        # The driver already excludes cached blocks. Do not count all idle
        # bytes as reusable: they may be split, pinned or the wrong size.
        room = self._room()
        if room < required:
            reserved = torch.cuda.memory_reserved(self.ordinal)
            idle = reserved - torch.cuda.memory_allocated(self.ordinal)
            if room + idle >= required:
                # Only under pressure, before RUN, with the preceding step
                # synchronized. Never reset the high-water mark or drop live KV.
                torch.cuda.empty_cache()
                room = self._room()
        return room

    def _check(self) -> None:
        torch.cuda.synchronize(self.ordinal)
        growth = torch.cuda.max_memory_reserved(self.ordinal) - self.initial_reserved
        free, total = torch.cuda.mem_get_info(self.ordinal)
        if max(total - free, self.initialized + growth) > self.limit:
            raise DeviceBudgetError("CUDA worker exceeded its memory budget")

    def loaded(self) -> None:
        self._check()
        self.loaded_bytes = torch.cuda.memory_allocated(self.ordinal)

    def completed(self, kv: int) -> None:
        # Even non-output ranks must observe asynchronous errors before COMMIT.
        self._check()
        self.peak_kv = max(self.peak_kv, kv)

    def report(self, live: int) -> RankMemory:
        return RankMemory(
            self.rank,
            self.ordinal,
            self.weight_bytes,
            self.initialized,
            self.loaded_bytes,
            torch.cuda.max_memory_allocated(self.ordinal),
            torch.cuda.max_memory_reserved(self.ordinal),
            self.peak_kv,
            live,
        )


@dataclass(frozen=True)
class CUDABackend:
    placement: CUDADevices

    def bind(
        self, replica: Replica, rank: int, group: Any, weights: int, limit: int
    ) -> RankDevice:
        ordinal = self.placement.devices[rank]
        device = torch.device("cuda", ordinal)
        tp = NCCLTPGroup(replica, rank, group, device)
        free, total = torch.cuda.mem_get_info(device)
        # Includes the context and communicator and conservatively counts unrelated
        # allocations. The free snapshot already excludes them.
        initialized = total - free
        monitor = _Memory(
            rank,
            ordinal,
            weights,
            initialized,
            torch.cuda.memory_reserved(device),
            min(limit, total),
        )
        return RankDevice(device, tp, monitor.free, initialized, monitor, total)
