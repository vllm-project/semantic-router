"""Internal CPU/Gloo binding. No device allocation in the parent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ....execution.multiproc import WorkerGroupExecutor
from .adapters import BranchAdapter
from .devices import CPUBackend
from .index import TensorIndex
from .muse_workers import MuseLimits as CPULimits
from .muse_workers import MuseQuestion, muse_executor

__all__ = ["CPULimits", "MuseQuestion", "cpu_muse_executor"]


def cpu_muse_executor(
    config: Mapping[str, Any],
    index: TensorIndex,
    *,
    replica_id: int,
    size: int,
    output_rank: int,
    limits: CPULimits,
    adapters: tuple[BranchAdapter, ...] = (),
) -> WorkerGroupExecutor[MuseQuestion]:
    return muse_executor(
        config,
        index,
        replica_id=replica_id,
        size=size,
        output_rank=output_rank,
        limits=limits,
        adapters=adapters,
        backend=CPUBackend(),
    )
