"""Checked sums for GPU tensor-parallel workers on a borrowed NCCL group."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from .collectives import CheckedTPGroup
from .topology import Replica


class NCCLTPGroup(CheckedTPGroup):
    """Results are ready on the calling stream. Workers fence before replying."""

    def __init__(
        self, replica: Replica, rank: int, group: Any, device: torch.device
    ) -> None:
        super().__init__(replica, rank, group, device, "NCCL")
        if (
            device.type != "cuda"
            or device.index is None
            or device.index != torch.cuda.current_device()
            or getattr(group, "bound_device_id", None) not in (None, device)
        ):
            raise ValueError("incompatible NCCL group device")

    def _agree(self, header: torch.Tensor) -> bool:
        # Only one scalar crosses back to the host. Do not synchronize each
        # peer separately or copy the input activations through host memory.
        local = header.to(self._device, non_blocking=True)
        reports = local.new_empty((self.size * local.numel(),))
        dist.all_gather_into_tensor(reports, local, group=self._group)
        return bool(reports.view(self.size, -1).eq(local).all().item())
