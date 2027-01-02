"""Checked sums for GPU tensor-parallel workers on a borrowed NCCL group."""

from __future__ import annotations

from typing import Any

import torch

from .collectives import DeviceTPGroup
from .topology import Replica


class NCCLTPGroup(DeviceTPGroup):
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
