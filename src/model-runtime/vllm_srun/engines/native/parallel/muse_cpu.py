"""Internal CPU/Gloo binding. No device allocation in the parent."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import torch

from ....distributed.gloo import GlooTPGroup
from ....distributed.topology import Replica
from ....execution.multiproc import WorkerGroupExecutor
from .adapters import BranchAdapter
from .index import TensorIndex
from .muse_workers import MuseLimits as CPULimits
from .muse_workers import MuseQuestion, RankDevice, muse_executor

__all__ = ["CPULimits", "MuseQuestion", "cpu_muse_executor"]


def _free() -> int:
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _bind(replica: Replica, rank: int, group: Any, weights: int) -> RankDevice:
    return RankDevice(torch.device("cpu"), GlooTPGroup(replica, rank, group), _free)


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
        bind=_bind,
    )
