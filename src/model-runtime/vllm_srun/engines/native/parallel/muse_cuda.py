"""Internal CUDA/NCCL binding for the same FP32 Muse steps as Gloo."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ....distributed.cuda import CUDADevices
from ....execution.multiproc import WorkerGroupExecutor
from .adapters import BranchAdapter
from .devices import CUDABackend
from .index import TensorIndex
from .muse_workers import MuseLimits, MuseQuestion, muse_executor

__all__ = ["MuseLimits", "cuda_muse_executor"]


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
        backend=CUDABackend(backend),
    )
