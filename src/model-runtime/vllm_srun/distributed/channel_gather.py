"""Gather input channels and return disjoint output channels in rank order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from .collectives import HEADER_WORDS, MAX_TAG

_MATRIX_NDIM = 2
_MAX_PLAN_ENTRIES = 4096


@dataclass(frozen=True, slots=True)
class ChannelProjection:
    """One input gather, local projection and output gather, optionally tiled."""

    tag: str
    shape: tuple[int, int]
    dtype: torch.dtype
    output_channels: int
    tile_rows: int = 0

    def valid(self) -> bool:
        tile = self.tile_rows
        return (
            self.dtype == torch.bfloat16
            and isinstance(self.tag, str)
            and 0 < len(self.tag) <= MAX_TAG
            and len(self.shape) == _MATRIX_NDIM
            and all(
                type(n) is int and 0 < n < 2**31
                for n in (*self.shape, self.output_channels)
            )
            and type(tile) is int
            and (tile == 0 or 0 < 2 * tile <= self.shape[0] <= 32 * tile)
        )


@dataclass
class ChannelPlan:
    entries: tuple[ChannelProjection, ...]
    position: int = 0

    def consume(self, operation: ChannelProjection) -> None:
        if (
            self.position >= len(self.entries)
            or operation != self.entries[self.position]
        ):
            raise RuntimeError("unexpected TP channel projection")
        self.position += 1


def agree_channels(
    sequence: int,
    entries: tuple[ChannelProjection, ...],
    agree: Callable[[torch.Tensor], bool],
) -> ChannelPlan:
    """Check an entire forward before submitting any activation transfers."""
    # Match the ordinary SUM descriptor width. Zero in word zero is invalid
    # for a SUM, so even disagreement over the kind of operation is safe.
    header = torch.zeros(HEADER_WORDS, dtype=torch.int64, device="cpu")
    if (
        not entries
        or len(entries) > _MAX_PLAN_ENTRIES
        or not all(e.valid() for e in entries)
    ):
        agree(header)
        raise RuntimeError("invalid TP channel plan")
    words: list[int] = []
    for entry in entries:
        words.extend(
            (*entry.shape, entry.output_channels, entry.tile_rows, len(entry.tag))
        )
        words.extend(map(ord, entry.tag))
    header[1:5] = torch.tensor([-1, sequence, len(entries), len(words)], device="cpu")
    if not agree(header) or not agree(
        torch.tensor(words, dtype=torch.int64, device="cpu")
    ):
        raise RuntimeError("incompatible TP channel plan")
    return ChannelPlan(entries)


@dataclass
class _Gather:
    work: dist.Work
    source: torch.Tensor
    buffer: torch.Tensor

    def finish(self, target: torch.Tensor | None = None) -> torch.Tensor:
        self.work.wait()
        # Rank-major receive storage becomes contiguous feature columns.
        return torch.cat(self.buffer.unbind(0), dim=1, out=target)


def tile_sizes(rows: int, tile: int) -> list[int]:
    """Keep a full last tile. A tiny tail may change the reduction order."""
    if not 0 < tile <= rows:
        raise ValueError("invalid projection tile")
    sizes = [tile] * (rows // tile - 1)
    sizes.append(rows - len(sizes) * tile)
    return sizes


def project_channels(
    operation: ChannelProjection,
    value: torch.Tensor,
    project: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    group: Any,
    size: int,
) -> torch.Tensor:
    """One projection on the agreed TP group. No partial dot product crosses the wire."""
    rows, width = operation.shape
    local_out = operation.output_channels

    def submit(x: torch.Tensor, count: int, channels: int) -> _Gather:
        if (
            x.shape != (count, channels)
            or x.device != device
            or x.dtype != operation.dtype
            or x.layout != torch.strided
        ):
            raise RuntimeError("invalid channel gather")
        x = x.contiguous()
        buffer = x.new_empty((size, count, channels))
        work = dist.all_gather_into_tensor(
            buffer.view(-1), x.view(-1), group=group, async_op=True
        )
        if work is None:
            raise RuntimeError("missing asynchronous channel gather")
        return _Gather(work, x, buffer)

    if not operation.tile_rows:
        local = project(submit(value, rows, width).finish())
        return submit(local, rows, local_out).finish()

    if value.shape != operation.shape or value.layout != torch.strided:
        raise RuntimeError("unexpected channel projection shape")
    sizes = tile_sizes(rows, operation.tile_rows)
    inputs = torch.split(value, sizes)
    result = value.new_empty((rows, size * local_out))
    outputs = torch.split(result, sizes)
    current = submit(inputs[0], sizes[0], width)
    pending: _Gather | None = None
    for i, count in enumerate(sizes):
        # I0, I1, O0, I2, O1, ..., Olast. Each send lives through its wait.
        following = (
            submit(inputs[i + 1], sizes[i + 1], width) if i + 1 < len(inputs) else None
        )
        local = project(current.finish())
        finished = submit(local, count, local_out)
        if pending is not None:
            pending.finish(outputs[i - 1])
        pending = finished
        if following is not None:
            current = following
    assert pending is not None
    pending.finish(outputs[-1])
    return result
