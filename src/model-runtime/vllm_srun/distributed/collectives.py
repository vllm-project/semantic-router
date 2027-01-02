"""Checked sums on a borrowed process group. The worker owns the rendezvous."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.distributed as dist

from .topology import Replica

_DTYPES = (
    torch.float32,
    torch.float64,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int64,
)
_MAX_DIMS = 8
MAX_TAG = 256
HEADER_WORDS = 4 + _MAX_DIMS + MAX_TAG


def _descriptor(
    value: torch.Tensor,
    tag: str,
    sequence: int,
    device: torch.device,
    supported_dtypes: tuple[torch.dtype, ...],
) -> torch.Tensor:
    """Fixed-size agreement before any variable-sized reduction.

    Even an invalid input participates, so its peers see the refusal instead
    of entering an unmatched collective. The tag is exact, not a process hash.
    """
    words = torch.zeros(HEADER_WORDS, dtype=torch.int64, device="cpu")
    if (
        value.device != device
        or value.layout != torch.strided
        or value.dtype not in supported_dtypes
        or value.ndim > _MAX_DIMS
        or not value.numel()
        or not isinstance(tag, str)
        or not 0 < len(tag) <= MAX_TAG
    ):
        return words
    fields = [
        sequence,
        _DTYPES.index(value.dtype),
        value.ndim,
        len(tag),
        *value.shape,
        *map(ord, tag),
    ]
    words[: len(fields)] = torch.tensor(fields, dtype=torch.int64, device="cpu")
    return words


class CheckedTPGroup(ABC):
    """One ordered stream of reductions for this rank of one replica."""

    supported_dtypes: tuple[torch.dtype, ...] = _DTYPES

    def __init__(
        self,
        replica: Replica,
        rank: int,
        group: Any,
        device: torch.device,
        backend: str,
    ) -> None:
        if (
            group is None
            or type(rank) is not int
            or not 0 <= rank < replica.size
            or dist.get_backend(group) != backend.lower()
            or dist.get_rank(group) != rank
            or dist.get_world_size(group) != replica.size
        ):
            raise ValueError(f"incompatible {backend} group membership")
        self.rank = rank
        self.size = replica.size
        self._group = group
        self._device = device
        self._backend = backend
        self._sequence = 0

    @abstractmethod
    def _agree(self, header: torch.Tensor) -> bool:
        """Exchange fixed-size headers, including refusals, on the group device."""

    def all_reduce_sum(self, value: torch.Tensor, *, tag: str) -> torch.Tensor:
        # The backend may mutate storage from another thread. Use ordinary
        # contiguous storage even in inference mode and preserve caller inputs.
        with torch.inference_mode(False), torch.no_grad():
            self._sequence += 1
            local = _descriptor(
                value, tag, self._sequence, self._device, self.supported_dtypes
            )
            if not self._agree(local) or not local[0].item():
                raise RuntimeError(f"incompatible {self._backend} collective metadata")
            result = value.clone(memory_format=torch.contiguous_format)
            self._sum(result)
            return result

    def _sum(self, result: torch.Tensor) -> None:
        """The group owns the order of additions on this contiguous copy."""
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=self._group)


class DeviceTPGroup(CheckedTPGroup):
    """Compare the fixed-size descriptors on the device running the reduction."""

    def _agree(self, header: torch.Tensor) -> bool:
        local = header.to(self._device, non_blocking=True)
        reports = local.new_empty((self.size * local.numel(),))
        dist.all_gather_into_tensor(reports, local, group=self._group)
        return bool(reports.view(self.size, -1).eq(local).all().item())
