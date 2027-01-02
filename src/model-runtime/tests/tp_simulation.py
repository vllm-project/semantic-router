"""Single-process CPU rendezvous for exercising rank-local model code."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TypeVar

import torch

T = TypeVar("T")


class _Rendezvous:
    def __init__(self, size: int) -> None:
        self.gate = threading.Barrier(size)
        self.inputs: list[tuple[str, torch.Tensor] | None] = [None] * size
        self.result: torch.Tensor | None = None

    def arrive(self, rank: int, entry: tuple[str, torch.Tensor] | None) -> None:
        # A final None participates in the same rendezvous as a reduction.
        # A rank finishing early thus fails the round without waiting for timeout.
        self.inputs[rank] = entry
        self.gate.wait()
        if rank == 0:
            active = [item for item in self.inputs if item is not None]
            if active:
                if len(active) != len(self.inputs):
                    raise RuntimeError("collective count mismatch")
                specs = {(tag, x.shape, x.dtype) for tag, x in active}
                if len(specs) != 1:
                    raise RuntimeError(f"collective metadata mismatch: {specs}")
                values = [x for _, x in active]
                self.result = torch.stack(values).sum(0, dtype=values[0].dtype)
        self.gate.wait()


class SimulatedGroup:
    def __init__(self, rank: int, shared: _Rendezvous) -> None:
        self.rank = rank
        self.size = len(shared.inputs)
        self.calls: list[str] = []
        self._shared = shared

    def all_reduce_sum(self, value: torch.Tensor, *, tag: str) -> torch.Tensor:
        if value.device.type != "cpu":
            raise ValueError("simulation expects CPU tensors")
        self.calls.append(tag)
        self._shared.arrive(self.rank, (tag, value))
        # The next sum cannot begin until every rank has copied this result.
        assert self._shared.result is not None
        return self._shared.result.clone()


def simulate(
    size: int, run: Callable[[SimulatedGroup], T], *, timeout: float = 30
) -> tuple[T, ...]:
    """Run one callback per rank. Return in rank order or propagate the first error."""
    if type(size) is not int or size < 1:
        raise ValueError("invalid group size")
    shared = _Rendezvous(size)
    results: dict[int, T] = {}
    failures: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            results[rank] = run(SimulatedGroup(rank, shared))
            shared.arrive(rank, None)
        except BaseException as error:
            failures.append(error)
            shared.gate.abort()

    threads = [
        threading.Thread(target=worker, args=(rank,), daemon=True)
        for rank in range(size)
    ]
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0, deadline - time.monotonic()))
        if thread.is_alive():
            shared.gate.abort()
            raise TimeoutError("rank simulation timed out")
    if failures:
        raise failures[0]
    return tuple(results[i] for i in range(size))
