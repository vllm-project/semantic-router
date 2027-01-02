"""Bind local projections to the worker's HCCL group and observe its HBM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ....distributed.hccl import CHANNEL_SIZES, HCCLTPGroup
from ....distributed.npu import NPUDevices
from ....distributed.topology import Replica
from ....execution.bootstrap import DeviceBudgetError, RankMemory
from .devices import RankDevice


def _memory_info(npu: Any, ordinal: int) -> tuple[int, int]:
    free, total = npu.mem_get_info(ordinal)
    if not 0 <= free <= total or total <= 0:
        raise DeviceBudgetError("invalid NPU memory snapshot")
    return int(free), int(total)


@dataclass
class _Memory:
    npu: Any
    rank: int
    ordinal: int
    weight_bytes: int
    initialized: int
    limit: int
    loaded_bytes: int = 0
    peak_kv: int = 0
    peak_allocated: int = 0
    peak_reserved: int = 0
    reduction_bytes: int = 0

    def workspace_bytes(self, estimate: int) -> int:
        # The model counts the input and result. Only the collective knows
        # whether it also needs a bounded buffer for gathered partials.
        return estimate + self.reduction_bytes

    def free(self) -> int:
        free, total = _memory_info(self.npu, self.ordinal)
        # Driver usage includes HCCL and normally the allocator's whole pool.
        # Never add reserved bytes to that usage or promise cached blocks.
        used = max(total - free, int(self.npu.memory_reserved(self.ordinal)))
        return max(0, min(free, self.limit - used))

    def _remember_peaks(self) -> None:
        self.peak_allocated = max(
            self.peak_allocated, int(self.npu.max_memory_allocated(self.ordinal))
        )
        self.peak_reserved = max(
            self.peak_reserved, int(self.npu.max_memory_reserved(self.ordinal))
        )

    def available(self, required: int) -> int:
        room = self.free()
        if room < required:
            idle = self.npu.memory_reserved(self.ordinal) - self.npu.memory_allocated(
                self.ordinal
            )
            if room + idle >= required:
                # Only between synchronized steps, before entering RUN. A split
                # block may be unreclaimable, so always remeasure.
                self.npu.empty_cache()
                room = self.free()
        if room >= required:
            # This worker owns one device. Start the next measurement after
            # any reclamation, preserving lifetime peaks for diagnostics.
            self._remember_peaks()
            self.npu.reset_peak_memory_stats(self.ordinal)
        return room

    def _check(self) -> None:
        self.npu.synchronize(self.ordinal)
        free, total = _memory_info(self.npu, self.ordinal)
        reserved = int(self.npu.memory_reserved(self.ordinal))
        peak = int(self.npu.max_memory_reserved(self.ordinal))
        # Current driver usage includes the remaining pool. Charge only the
        # scratch released since this step's peak. A smaller peak can still
        # exceed the budget if other users now occupy more of the device.
        used = max(0, total - free - reserved) + max(peak, reserved)
        if used > self.limit:
            raise DeviceBudgetError("NPU worker exceeded its memory budget")

    def loaded(self) -> None:
        self._check()
        self.loaded_bytes = int(self.npu.memory_allocated(self.ordinal))

    def completed(self, kv: int) -> None:
        # Every rank observes asynchronous failures before the group can commit.
        self._check()
        self.peak_kv = max(self.peak_kv, kv)

    def report(self, live: int) -> RankMemory:
        self._remember_peaks()
        return RankMemory(
            self.rank,
            self.ordinal,
            self.weight_bytes,
            self.initialized,
            self.loaded_bytes,
            self.peak_allocated,
            self.peak_reserved,
            self.peak_kv,
            live,
        )


@dataclass(frozen=True)
class NPUBackend:
    placement: NPUDevices

    def preserve_inner_product(self, size: int) -> bool:
        """Use output shards only on groups with a checked channel exchange."""
        return size in CHANNEL_SIZES

    def bind(
        self, replica: Replica, rank: int, group: Any, weights: int, limit: int
    ) -> RankDevice:
        # Only the worker has loaded torch_npu and opened the communicator.
        ordinal = self.placement.devices[rank]
        device = torch.device("npu", ordinal)
        tp = HCCLTPGroup(replica, rank, group, device)
        npu = getattr(torch, "npu", None)
        if npu is None:
            raise RuntimeError("NPU worker has no registered device backend")
        free, total = _memory_info(npu, ordinal)
        monitor = _Memory(npu, rank, ordinal, weights, total - free, min(limit, total))
        monitor.reduction_bytes = tp.scratch_bytes
        # Only live allocations owned by this process enter the fixed size test.
        # Other processes and cached blocks affect the current free snapshot.
        held = int(npu.memory_allocated(ordinal))
        return RankDevice(device, tp, monitor.free, held, monitor, total)
