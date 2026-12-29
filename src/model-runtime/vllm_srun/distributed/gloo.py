"""Checked sums for CPU tensor-parallel workers on a borrowed Gloo group."""

from __future__ import annotations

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
_MAX_TAG = 256


def _descriptor(value: torch.Tensor, tag: str, sequence: int) -> torch.Tensor:
    """Fixed-size agreement before any variable-sized reduction.

    Even an invalid input participates, so its peers see the refusal instead
    of entering an unmatched collective. The tag is exact, not a process hash.
    """
    words = torch.zeros(4 + _MAX_DIMS + _MAX_TAG, dtype=torch.int64, device="cpu")
    if (
        value.device.type != "cpu"
        or value.layout != torch.strided
        or value.dtype not in _DTYPES
        or value.ndim > _MAX_DIMS
        or not value.numel()
        or not isinstance(tag, str)
        or not 0 < len(tag) <= _MAX_TAG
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


class GlooTPGroup:
    """One ordered stream of CPU reductions. The worker owns the rendezvous."""

    def __init__(self, replica: Replica, rank: int, group: Any) -> None:
        if (
            group is None
            or type(rank) is not int
            or not 0 <= rank < replica.size
            or dist.get_backend(group) != "gloo"
            or dist.get_rank(group) != rank
            or dist.get_world_size(group) != replica.size
        ):
            raise ValueError("incompatible Gloo group membership")
        self.rank = rank
        self.size = replica.size
        self._group = group
        self._sequence = 0

    def all_reduce_sum(self, value: torch.Tensor, *, tag: str) -> torch.Tensor:
        # Gloo mutates its destination from a worker thread. Give it ordinary
        # contiguous storage even when the caller is in inference mode.
        with torch.inference_mode(False), torch.no_grad():
            self._sequence += 1
            local = _descriptor(value, tag, self._sequence)
            reports = [torch.empty_like(local) for _ in range(self.size)]
            dist.all_gather(reports, local, group=self._group)
            if not local[0].item() or any(not torch.equal(local, r) for r in reports):
                raise RuntimeError("incompatible Gloo collective metadata")
            result = value.clone(memory_format=torch.contiguous_format)
            dist.all_reduce(result, op=dist.ReduceOp.SUM, group=self._group)
            return result
