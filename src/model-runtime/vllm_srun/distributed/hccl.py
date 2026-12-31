"""Checked tensor-parallel sums on a borrowed Ascend process group."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist

from .channel_gather import (
    ChannelPlan,
    ChannelProjection,
    agree_channels,
    project_channels,
)
from .collectives import DeviceTPGroup
from .topology import Replica

PAIR_SIZE = 2
CHANNEL_SIZES = (PAIR_SIZE, 4)
_SCRATCH_BYTES = 32 << 20


def _pairwise_sum(result: torch.Tensor, size: int, group: Any) -> None:
    """Reduce adjacent logical shards in a fixed tree, including a possible odd tail."""
    flat = result.view(-1)
    gathered = flat.new_empty(size * flat.numel())
    dist.all_gather_into_tensor(gathered, flat, group=group)
    rows = gathered.view(size, -1)
    stride = 1
    while stride < size:
        for left in range(0, size - stride, 2 * stride):
            rows[left].add_(rows[left + stride])
        stride *= 2
    flat.copy_(rows[0])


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

    @property
    def scratch_bytes(self) -> int:
        return _SCRATCH_BYTES if self.size > PAIR_SIZE else 0

    _channels: ChannelPlan | None = None
    _failed = False

    @contextmanager
    def planned_channels(
        self, operations: Iterable[ChannelProjection]
    ) -> Iterator[None]:
        """Only this TP group participates in the schedule and the transfers."""
        if self._failed or self._channels is not None or self.size not in CHANNEL_SIZES:
            raise RuntimeError("invalid HCCL channel scope")
        try:
            with torch.inference_mode(False), torch.no_grad():
                plan = agree_channels(self._sequence, tuple(operations), self._agree)
            self._channels = plan
            yield
            if self._failed or plan.position != len(plan.entries):
                raise RuntimeError("incomplete HCCL channel plan")
        except BaseException:
            # A peer may have submitted the next gather. Never retry in place.
            self._failed = True
            raise
        finally:
            self._channels = None

    def all_reduce_sum(self, value: torch.Tensor, *, tag: str) -> torch.Tensor:
        if self._failed or self._channels is not None:
            self._failed = True
            raise RuntimeError("unexpected SUM during HCCL channel exchange")
        return super().all_reduce_sum(value, tag=tag)

    def gather_projection(
        self,
        operation: ChannelProjection,
        value: torch.Tensor,
        project: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self._failed or self._channels is None:
            raise RuntimeError("channel projection requires an agreed HCCL plan")
        try:
            self._channels.consume(operation)
            self._sequence += 1
            with torch.inference_mode(False), torch.no_grad():
                return project_channels(
                    operation, value, project, self._device, self._group, self.size
                )
        except BaseException:
            self._failed = True
            raise

    def _use_pairwise(self, value: torch.Tensor) -> bool:
        return (
            value.dtype == torch.float32
            and value.numel() * value.element_size() * self.size <= self.scratch_bytes
        )

    def check_reductions(self) -> None:
        """Exercise every reduction path before the worker acknowledges CONNECT."""
        for dtype in self.supported_dtypes:
            # A one-hot vector stays exact in BF16 at any supported TP size.
            probe = torch.zeros(self.size, device=self._device, dtype=dtype)
            probe[self.rank] = 1
            result = self.all_reduce_sum(probe, tag="startup")
            if not result.eq(1).all().item():
                raise RuntimeError("HCCL group self-test failed")
            if self._use_pairwise(probe):
                # Large FP32 activations use native SUM. Probe it with the
                # same input without first allocating a large activation.
                super()._sum(probe)
                if not probe.eq(1).all().item():
                    raise RuntimeError("HCCL native SUM self-test failed")

    def _sum(self, result: torch.Tensor) -> None:
        # Small FP32 messages can be gathered in one bounded transfer and
        # summed in logical shard order before BF16 rounding. For large
        # activations avoid materializing P copies on each member. Pairs
        # have a single addition and always use native AllReduce.
        if self._use_pairwise(result):
            _pairwise_sum(result, self.size, self._group)
        else:
            super()._sum(result)
