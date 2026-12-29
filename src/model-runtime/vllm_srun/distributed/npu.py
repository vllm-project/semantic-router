"""One private HCCL group per replica, opened only by its spawn workers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from importlib import import_module
from typing import Any
from uuid import UUID

import torch
import torch.distributed as dist

from .hccl import PAIR_SIZE, HCCLTPGroup
from .topology import Replica


def _runtime() -> Any:
    # Register the device and the c10d backend in the worker, never at import.
    import_module("torch_npu")
    return getattr(torch, "npu", None)


@dataclass(frozen=True)
class NPUDevices:
    """Visible ordinals in rank order. Only device UUIDs identify physical cards."""

    devices: tuple[int, ...]
    required_arch: str | None = None
    accelerator = "npu"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.devices, tuple)
            or not self.devices
            or any(type(d) is not int or d < 0 for d in self.devices)
            or len(set(self.devices)) != len(self.devices)
        ):
            raise ValueError("expected distinct NPU device ordinals")

    def discover(self, replica: Replica, rank: int) -> tuple[int, ...]:
        # Before opening the NPU in this private worker. More than two
        # summands admit multiple rounding orders in native HCCL reductions.
        if replica.size > PAIR_SIZE:
            mode = os.environ.setdefault("HCCL_DETERMINISTIC", "true")
            if mode not in ("true", "strict"):
                raise ValueError("TP > 2 requires HCCL_DETERMINISTIC=true or strict")
        npu = _runtime()
        if (
            npu is None
            or not dist.is_backend_available("hccl")
            or len(self.devices) != replica.size
            or max(self.devices) >= npu.device_count()
        ):
            raise ValueError("NPU/HCCL placement is unavailable")
        ordinal = self.devices[rank]
        npu.set_device(ordinal)
        if npu.current_device() != ordinal:
            raise RuntimeError("NPU device binding failed")
        if self.required_arch is not None:
            from ..accel.npu_fused import soc_name

            if soc_name(npu.get_device_name(ordinal)) != self.required_arch:
                raise ValueError(f"this TP deployment requires {self.required_arch}")
        # Neither rank nor a visible ordinal is unique across visibility masks.
        properties = npu.get_device_properties(ordinal)
        uid = UUID(str(getattr(properties, "uuid", "")))
        if not uid.int:
            raise ValueError("missing physical NPU UUID")
        return (ordinal, *uid.bytes)

    @contextmanager
    def open(
        self, replica: Replica, rank: int, rendezvous: str, timeout: float
    ) -> Iterator[Any]:
        npu = _runtime()
        ordinal = self.devices[rank]
        if npu.current_device() != ordinal:
            raise RuntimeError("NPU device changed after discovery")
        device = torch.device("npu", ordinal)
        dist.init_process_group(
            backend="hccl",
            init_method=rendezvous,
            rank=rank,
            world_size=replica.size,
            timeout=timedelta(seconds=timeout),
        )
        try:
            group = dist.group.WORLD
            tp = HCCLTPGroup(replica, rank, group, device)
            # Exercise the actual metadata exchange and SUM before LOAD. A
            # one-hot vector stays exact in BF16 even at the maximum TP size.
            for dtype in tp.supported_dtypes:
                probe = torch.zeros(replica.size, device=device, dtype=dtype)
                probe[rank] = 1
                result = tp.all_reduce_sum(probe, tag="startup")
                if not result.eq(1).all().item():
                    raise RuntimeError("HCCL group self-test failed")
                del probe, result
            npu.synchronize(ordinal)
            yield group
        finally:
            dist.destroy_process_group()
