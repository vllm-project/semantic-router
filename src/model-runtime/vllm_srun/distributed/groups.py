"""One private CPU rendezvous per replica. No distributed import on local startup."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import Any

from .topology import Replica


@contextmanager
def cpu_group(
    replica: Replica, rank: int, rendezvous: str, timeout: float
) -> Iterator[Any]:
    import torch.distributed as dist

    # Dedicated children own their communication context. Never initialize the
    # scheduler process's default group or inherit an application's environment.
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=replica.size,
        timeout=timedelta(seconds=timeout),
    )
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()
