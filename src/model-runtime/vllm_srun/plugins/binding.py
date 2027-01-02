"""Internal views of one loaded model. Existing family plugins supply both views."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Generic, Protocol

from ..supervision.readiness import GoldenResult
from .base import ItemT, ModelInfo, Results, ResultT, SurfacePlan, SurfaceRequest
from .execution import BatchExecutor, BatchPolicy

Reference = Callable[[str, dict[str, Any]], dict[str, Any]]
GroupVerifier = Callable[[Reference], GoldenResult]


class FamilyFrontend(Protocol[ItemT, ResultT]):
    """Request handling and verification borrow these operations from a binding."""

    @property
    def info(self) -> ModelInfo: ...

    @property
    def reads_assets(self) -> bool: ...

    @property
    def request_options(self) -> frozenset[str]: ...

    @property
    def plans_run_forwards(self) -> bool: ...

    def plan_surface(
        self, surface: str, request: SurfaceRequest
    ) -> SurfacePlan[ItemT]: ...

    def plan_cached_surface(
        self,
        surface: str,
        request: SurfaceRequest,
        lookup: Callable[[str], tuple[bool, Any]],
    ) -> SurfacePlan[ItemT]: ...

    def finish_surface(
        self, plan: SurfacePlan[ItemT], results: Results[ResultT]
    ) -> dict[str, Any]: ...

    def golden_values(
        self, surface: str, response: dict[str, Any]
    ) -> dict[str, Any]: ...

    def golden_compare(
        self,
        surface: str,
        values: dict[str, Any],
        reference: dict[str, Any],
        tolerance: float,
    ) -> tuple[int, int] | None: ...

    def outcomes(
        self, surface: str, body: dict[str, Any]
    ) -> Iterable[tuple[str, str]]: ...


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """Facts of this load, independent of live budgets and device allocations."""

    engine: str
    accelerator: str
    device_label: str
    accelerator_validated: bool
    precision: str
    supports_shared_context: bool


class ManagedExecutor(BatchExecutor[ItemT, ResultT], Protocol[ItemT, ResultT]):
    """The service owns this executor. Only batch execution is lent to the scheduler."""

    def start(
        self,
        *,
        engine: str,
        accelerator: str,
        device_label: str,
        accelerator_validated: bool,
        precision: str,
    ) -> ExecutionReport: ...

    def probe_invariance(self, items: list[ItemT]) -> bool: ...

    def invariant_gaps(self) -> tuple[str, ...]: ...

    def shared_context_inputs(self) -> tuple[dict[str, Any], bool]: ...

    def approximate_kernels(self) -> bool: ...

    def run_calibration(self, items: list[ItemT]) -> None: ...

    def begin_traffic(self) -> None: ...

    def memory_bytes(self) -> int: ...

    def close(self, deadline: float) -> None: ...


@dataclass(frozen=True, slots=True)
class ExecutionBinding(Generic[ItemT, ResultT]):
    """Stable views of a single load attempt. Only the executor closes the model."""

    frontend: FamilyFrontend[ItemT, ResultT]
    policy: BatchPolicy[ItemT]
    executor: ManagedExecutor[ItemT, ResultT]
    report: ExecutionReport


class GroupExecutor(ManagedExecutor[ItemT, ResultT], Protocol[ItemT, ResultT]):
    """Extra lifetime operations needed only by a supervised replica."""

    @property
    def capacity(self) -> int: ...

    @property
    def max_batch_rows(self) -> int:
        """Upper bound on scheduled rows, independent of the token budget."""
        ...

    def set_failure_handler(self, handler: Callable[[Exception], None]) -> None: ...

    def check_alive(self) -> None: ...

    def publish_cache(self, write: Callable[[], None]) -> None:
        """Run a short cache write only while this generation is valid."""
        ...


@dataclass(frozen=True, slots=True)
class GroupBinding(ExecutionBinding[ItemT, ResultT]):
    """An internal factory supplies an unstarted owner and a reference check.

    The initial report describes the requested execution environment. The
    runtime replaces it with the facts returned after all workers start.
    The verifier runs uncached requests through the group. Its result counts
    actual comparisons, independently of the number of forwards performed.
    """

    executor: GroupExecutor[ItemT, ResultT]
    verify: GroupVerifier
