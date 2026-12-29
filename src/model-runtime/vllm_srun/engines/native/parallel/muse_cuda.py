"""Internal CUDA/NCCL binding for the same FP32 Muse steps as Gloo."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from ....distributed.cuda import CUDADevices
from ....distributed.nccl import NCCLTPGroup
from ....distributed.topology import Replica
from ....execution.bootstrap import RankMemory
from ....execution.multiproc import WorkerGroupExecutor
from ..models.branch import Context
from .adapters import BranchAdapter
from .index import TensorIndex
from .muse_workers import MuseLimits, MuseQuestion, RankDevice, muse_executor

__all__ = ["MuseLimits", "cuda_muse_executor"]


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

    def _check(self) -> None:
        torch.cuda.synchronize(self.ordinal)
        growth = torch.cuda.max_memory_reserved(self.ordinal) - self.initial_reserved
        free, total = torch.cuda.mem_get_info(self.ordinal)
        if max(total - free, self.initialized + growth) > self.limit:
            raise RuntimeError("CUDA worker exceeded its memory budget")

    def loaded(self) -> None:
        self._check()
        self.loaded_bytes = torch.cuda.memory_allocated(self.ordinal)

    def completed(self, kv: int) -> None:
        # Even non-output ranks must observe asynchronous errors before COMMIT.
        self._check()
        self.peak_kv = max(self.peak_kv, kv)

    def report(self, states: Mapping[tuple[int, int], object]) -> RankMemory:
        live = sum(s.nbytes for s in states.values() if isinstance(s, Context))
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


def _bind(
    devices: CUDADevices,
    limit: int,
    replica: Replica,
    rank: int,
    group: Any,
    weights: int,
) -> RankDevice:
    ordinal = devices.devices[rank]
    device = torch.device("cuda", ordinal)
    tp = NCCLTPGroup(replica, rank, group, device)
    free, total = torch.cuda.mem_get_info(device)
    # Includes the context and communicator and conservatively counts unrelated
    # allocations. The free snapshot already excludes them.
    initialized = total - free
    monitor = _Memory(
        rank, ordinal, weights, initialized, torch.cuda.memory_reserved(device), limit
    )
    return RankDevice(device, tp, monitor.free, initialized, monitor)


def cuda_muse_executor(
    config: Mapping[str, Any],
    index: TensorIndex,
    *,
    replica_id: int,
    size: int,
    output_rank: int,
    limits: MuseLimits,
    devices: tuple[int, ...],
    adapters: tuple[BranchAdapter, ...] = (),
) -> WorkerGroupExecutor[MuseQuestion]:
    """Use exactly the selected visible ordinals. The host never initializes CUDA."""
    backend = CUDADevices(devices)
    if len(devices) != size:
        raise ValueError("expected one CUDA device per rank")
    return muse_executor(
        config,
        index,
        replica_id=replica_id,
        size=size,
        output_rank=output_rank,
        limits=limits,
        adapters=adapters,
        bind=partial(_bind, backend, limits.limit_bytes),
        backend=backend,
    )
