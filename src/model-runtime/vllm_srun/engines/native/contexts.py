"""States kept between forwards, so the questions of one request may run in several without encoding it again.

A state's keys and values are small beside its forward: 53 KB a token on
MOBIUS-1, whose layers hold two key heads, so an 18,000-token state keeps
about 1 GB. The engine holds the states its batches asked to keep
(``BranchBatch.keys``) up to a byte limit and drops the least recently used
first. A dropped state is encoded again by the next batch that names it.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable
from typing import Generic, Protocol, TypeVar

import torch

GIB = 1 << 30
# The most device memory kept states take, and the share of what is free when the first one is kept.
MAX_BYTES = 8 * GIB
FREE_SHARE = 0.25


def byte_limit(device: torch.device) -> int:
    """How many bytes of kept states ``device`` holds: a quarter of its free memory, at most ``MAX_BYTES``."""
    if device.type == "cpu":
        return MAX_BYTES // 8
    mod = getattr(torch, device.type, None)
    has_mod = mod is not None and all(
        hasattr(mod, name)
        for name in ("mem_get_info", "memory_reserved", "memory_allocated")
    )
    acc = getattr(torch, "accelerator", None)
    if (
        acc is not None
        and acc.is_available()
        and (current := acc.current_accelerator()) is not None
        and current.type == device.type
        and all(
            hasattr(acc, name)
            for name in ("get_memory_info", "memory_reserved", "memory_allocated")
        )
    ):
        try:
            free, _ = acc.get_memory_info(device)
            cached = acc.memory_reserved(device) - acc.memory_allocated(device)
            return min(MAX_BYTES, int(FREE_SHARE * (free + cached)))
        except NotImplementedError:
            pass
        except RuntimeError:
            # Backends whose allocator does not yet inherit from c10::DeviceAllocator
            # (e.g. torch_npu on PyTorch 2.10) fail in torch.accelerator memory hooks;
            # fall back to torch.<device> when present.
            if not has_mod:
                raise
    if has_mod and mod is not None:
        free, _ = mod.mem_get_info(device)
        cached = mod.memory_reserved(device) - mod.memory_allocated(device)
        return min(MAX_BYTES, int(FREE_SHARE * (free + cached)))
    return MAX_BYTES // 8


class Held(Protocol):
    """A kept state, as its backbone keeps it (``models/branch.py``'s ``Context``, ``models/segments.py``'s ``Kept``)."""

    @property
    def nbytes(self) -> int: ...


Kind = TypeVar("Kind", bound=Held)


class Contexts(Generic[Kind]):
    """The kept states by key, least recently used first."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.bytes = 0
        self._held: OrderedDict[Hashable, Kind] = OrderedDict()

    def __len__(self) -> int:
        return len(self._held)

    def get(self, key: Hashable) -> Kind | None:
        context = self._held.get(key)
        if context is not None:
            self._held.move_to_end(key)
        return context

    def put(self, key: Hashable, context: Kind) -> None:
        """Keep ``context``, dropping older ones past the limit; one larger than the limit is not kept."""
        self.drop(key)
        size = context.nbytes
        if size > self.limit:
            return
        while self._held and self.bytes + size > self.limit:
            self.drop(next(iter(self._held)))
        self._held[key] = context
        self.bytes += size

    def drop(self, key: Hashable) -> None:
        context = self._held.pop(key, None)
        if context is not None:
            self.bytes -= context.nbytes

    def clear(self) -> None:
        self._held.clear()
        self.bytes = 0
