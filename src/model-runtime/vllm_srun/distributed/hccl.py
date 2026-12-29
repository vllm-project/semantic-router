"""Checked tensor-parallel sums on a borrowed Ascend process group."""

from __future__ import annotations

from typing import Any

import torch

from .collectives import DeviceTPGroup
from .topology import Replica


class HCCLTPGroup(DeviceTPGroup):
    """Only allow reductions exercised by this worker's startup probe."""

    supported_dtypes = (torch.float32, torch.bfloat16)

    def __init__(
        self, replica: Replica, rank: int, group: Any, device: torch.device
    ) -> None:
        super().__init__(replica, rank, group, device, "HCCL")
        npu = getattr(torch, "npu", None)
        if (
            device.type != "npu"
            or device.index is None
            or npu is None
            or npu.current_device() != device.index
            or getattr(group, "bound_device_id", None) not in (None, device)
        ):
            raise ValueError("incompatible HCCL group device")
