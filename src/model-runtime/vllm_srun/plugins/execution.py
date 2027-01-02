"""The in-process boundary between scheduling and executing one batch."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from .base import ItemT, ResultT

T = TypeVar("T")


class BatchRejectedError(RuntimeError):
    """Execution declined cleanly. Only a hard limit can rule out a job alone."""

    def __init__(self, message: str, *, exceeds_limit: bool = False):
        super().__init__(message)
        self.exceeds_limit = exceeds_limit


class BatchPolicy(Protocol[ItemT]):
    """Live planning decisions borrowed from the family.

    Existing loaded models implement this view directly. A planner can read
    budgets again on each turn without needing execution or device access.
    """

    @property
    def device_thread(self) -> bool: ...

    @property
    def batch_invariant(self) -> bool: ...

    @property
    def shared_context_default(self) -> bool: ...

    @property
    def packs_rows(self) -> bool: ...

    @property
    def packs_merged_rows(self) -> bool: ...

    @property
    def merges_shared_batches(self) -> bool: ...

    @property
    def splits_forwards(self) -> bool: ...

    @property
    def length_cut_tokens(self) -> int | None: ...

    def forward_token_budget(self) -> int | None: ...

    def lane(self, item: ItemT) -> str: ...

    def coalesced_token_budget(self, lane: str = "text") -> int | None: ...

    def calibration_items(self, rows: int, row_tokens: int) -> list[ItemT] | None: ...

    def shared_context(
        self, items: list[ItemT], token_budget: int | None
    ) -> int | None: ...

    def context_split(
        self, items: list[ItemT], token_budget: int
    ) -> list[tuple[list[int], int]] | None: ...

    def packing_key(self, item: ItemT) -> Hashable | None: ...

    def exact_batches(self, items: list[ItemT]) -> list[list[int]] | None: ...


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
