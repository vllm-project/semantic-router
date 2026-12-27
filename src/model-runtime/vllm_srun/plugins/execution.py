"""The in-process boundary between scheduling and executing one batch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from .base import ItemT, ResultT

T = TypeVar("T")


@dataclass(slots=True)
class BatchInput(Generic[ItemT]):
    """One physical batch in result order.

    Borrow items only for this call. Do not mutate, reorder or retain them.
    The lane describes coalescing. An exact or reference batch may have
    the default lane even when its items include media.
    """

    items: list[ItemT]
    exact: bool
    shared_prefix: int
    lane: str
    reference: bool


class RunControl(Protocol):
    """Scheduler-owned controls valid only during this call."""

    @property
    def nested(self) -> bool:
        """Whether the caller already holds the device execution context."""
        ...

    def wrap(self, work: Callable[[], T]) -> Callable[[], T]:
        """Install cancellation and optional layer yielding on the thread running work."""
        ...


class BatchExecutor(Protocol[ItemT, ResultT]):
    """Synchronously return one result per item in order, or propagate the failure.

    Run the callable returned by control.wrap on the device thread so the
    scheduler can stop or yield the forward. A nested batch is already in
    that context and must not dispatch to the same device thread again.
    """

    def run(self, batch: BatchInput[ItemT], control: RunControl) -> list[ResultT]: ...
