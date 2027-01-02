"""One private NCCL group, entered only by dedicated spawn workers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID

import torch
import torch.distributed as dist

from .topology import Replica

_MIN_BF16_CAPABILITY_MAJOR = 8


@dataclass(frozen=True)
class CUDADevices:
    """Ordered logical ordinals in the caller's existing CUDA visibility mask."""

    devices: tuple[int, ...]
    require_bf16: bool = False
    accelerator = "cuda"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.devices, tuple)
            or not self.devices
            or any(type(d) is not int or d < 0 for d in self.devices)
            or len(set(self.devices)) != len(self.devices)
        ):
            raise ValueError("expected distinct CUDA device ordinals")

    def discover(self, replica: Replica, rank: int) -> tuple[int, ...]:
        if (
            torch.version.hip is not None
            or not dist.is_nccl_available()
            or len(self.devices) != replica.size
            or max(self.devices) >= torch.cuda.device_count()
        ):
            raise ValueError("CUDA/NCCL placement is unavailable")
        device = torch.device("cuda", self.devices[rank])
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        if self.require_bf16 and props.major < _MIN_BF16_CAPABILITY_MAJOR:
            raise ValueError("MOBIUS-1 TP requires native CUDA BF16 support")
        uid = UUID(str(getattr(props, "uuid", "")).removeprefix("GPU-"))
        return (torch.cuda.current_device(), *uid.bytes)

    @contextmanager
    def open(
        self, replica: Replica, rank: int, rendezvous: str, timeout: float
    ) -> Iterator[Any]:
        device = torch.device("cuda", self.devices[rank])
        if torch.cuda.current_device() != self.devices[rank]:
            raise RuntimeError("CUDA device changed after discovery")
        dist.init_process_group(
            backend="nccl",
            init_method=rendezvous,
            rank=rank,
            world_size=replica.size,
            timeout=timedelta(seconds=timeout),
        )
        try:
            group = dist.group.WORLD
            # Force lazy communicator setup before measuring free memory.
            probe = torch.tensor([rank + 1], device=device)
            dist.all_reduce(probe, group=group)
            if probe.item() != replica.size * (replica.size + 1) // 2:
                raise RuntimeError("NCCL group self-test failed")
            del probe
            torch.cuda.synchronize(device)
            yield group
        finally:
            dist.destroy_process_group()
