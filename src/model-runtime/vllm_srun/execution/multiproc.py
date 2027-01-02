"""An opt-in, single-replica executor. No device or model placement here."""

from __future__ import annotations

import math
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, Generic

from ..distributed.topology import Replica
from ..plugins.base import ItemT, ResultT
from ..plugins.binding import ExecutionReport
from ..plugins.execution import BatchInput, RunControl
from ..supervision.group import GroupSupervisor
from .bootstrap import RankMemory, StagedLoad
from .coordinator import Coordinator, ReservationError, Work
from .payload import RowValue
from .protocol import MAX_ROWS
from .steps import Step
from .worker import RunnerFactory, worker_main


class WorkerGroup(ABC, Generic[ItemT, ResultT]):
    """One load owns one generation. Recovery constructs a fresh executor."""

    def __init__(
        self,
        plan: Callable[[BatchInput[ItemT]], Generator[Step[Work], int | None, None]],
        runner: RunnerFactory | StagedLoad,
        *,
        replica_id: int,
        size: int,
        output_rank: int,
        startup_timeout: float = 60,
        step_timeout: float = 15,
    ) -> None:
        if not all(math.isfinite(t) and t > 0 for t in (startup_timeout, step_timeout)):
            raise ValueError("worker deadlines must be finite and positive")
        self.replica = Replica(replica_id, size, output_rank)
        self._plan = plan
        self._runner = runner
        self._startup_timeout = startup_timeout
        self._step_timeout = step_timeout
        self._lock = threading.Lock()
        self._active = threading.Lock()
        self._notify: Callable[[Exception], None] | None = None
        self._failure: Exception | None = None
        self._closed = False
        self._traffic = False
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._group = GroupSupervisor(self._failed)
        self._control = Coordinator(self.replica, self._group, step_timeout)

    @property
    def capacity(self) -> int:
        return self._control.capacity

    @property
    def max_batch_rows(self) -> int:
        if isinstance(self._runner, StagedLoad):
            return min(self._runner.max_batch_rows, MAX_ROWS)
        return MAX_ROWS

    def set_failure_handler(self, handler: Callable[[Exception], None]) -> None:
        with self._lock:
            self._notify = handler

    def _failed(self, error: Exception) -> None:
        with self._lock:
            if self._failure is not None or self._closed:
                return
            self._failure = error
            notify = self._notify
        if notify is not None:
            notify(error)

    def _abort(self, exc: BaseException) -> None:
        error = exc if isinstance(exc, Exception) else RuntimeError("group interrupted")
        self._group.fail(error)
        # A simultaneous monitor notification may still be in flight.
        self._failed(self._group.failure or error)

    def check_alive(self) -> None:
        self._group.check_alive()
        with self._lock:
            if self._closed or not self.capacity:
                raise RuntimeError("worker group is not running")

    def publish_cache(self, write: Callable[[], None]) -> None:
        with self._lock:
            if self._failure is None and not self._closed and self._traffic:
                self._group.publish_if_live(write)

    def start(
        self,
        *,
        engine: str,
        accelerator: str,
        device_label: str,
        accelerator_validated: bool,
        precision: str,
    ) -> ExecutionReport:
        if self._closed or self._directory is not None or self._failure is not None:
            raise RuntimeError("worker group cannot be restarted")
        load = self._runner if isinstance(self._runner, StagedLoad) else None
        expected = load.precision if load is not None else "int64"
        backend = load.backend if load is not None else None
        kind = backend.accelerator if backend is not None else "cpu"
        if accelerator != kind or precision != expected:
            raise ValueError(
                f"this worker backend supports {kind.upper()} {expected} only"
            )
        if backend is not None and len(backend.devices) != self.replica.size:
            raise ValueError("expected one device per worker")
        deadline = time.monotonic() + self._startup_timeout
        self._directory = tempfile.TemporaryDirectory(prefix="srun-replica-")
        url = (Path(self._directory.name).absolute() / "store").as_uri()
        try:
            self._group.start(
                worker_main,
                [
                    (
                        self.replica,
                        rank,
                        url,
                        max(self._startup_timeout, self._step_timeout),
                        self._runner,
                    )
                    for rank in range(self.replica.size)
                ],
                deadline,
            )
            self._control.start(deadline, load)
            self.check_alive()
        except BaseException as exc:
            self._abort(exc)
            raise
        return ExecutionReport(
            engine, accelerator, device_label, accelerator_validated, precision, False
        )

    def begin_traffic(self) -> None:
        self.check_alive()
        # Reference batches and diagnostics already use the same sequence
        # before traffic opens. Never insert a barrier in the middle of one.
        if not self._active.acquire(blocking=False):
            raise RuntimeError("cannot begin traffic during dispatch")
        try:
            self._control.begin_traffic()
            self.check_alive()
            self._traffic = True
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._active.release()

    @abstractmethod
    def decode(self, items: list[ItemT], rows: list[RowValue]) -> list[ResultT]:
        """Interpret validated, ordered wire values on the owning host."""

    def run(self, batch: BatchInput[ItemT], control: RunControl) -> list[ResultT]:
        self.check_alive()
        if control.nested or batch.shared_prefix:
            raise ValueError("nested or shared forwards are unsupported by workers")
        if not self._traffic and not batch.reference:
            raise RuntimeError("worker group has not begun traffic")
        if not self._active.acquire(blocking=False):
            raise RuntimeError("concurrent dispatch on one replica")
        try:

            def execute() -> list[ResultT]:
                rows = self._control.execute(len(batch.items), self._plan(batch))
                return self.decode(batch.items, rows)

            result = control.wrap(execute)()
            self.check_alive()
            return result
        except ReservationError:
            self.check_alive()
            raise
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._active.release()

    def close(self, deadline: float) -> None:
        # Runtime drains the scheduler first. Keep the rendezvous until all
        # children have been joined, including when a first close times out.
        with self._lock:
            self._closed = True
        self._group.close(deadline)
        self._control.claim.release()
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None

    def memory_stats(self) -> tuple[RankMemory, ...]:
        """Explicit diagnostic between batches, never interleave with dispatch."""
        backend = self._runner.backend if isinstance(self._runner, StagedLoad) else None
        if backend is None:
            return ()
        self.check_alive()
        if not self._active.acquire(blocking=False):
            raise RuntimeError("cannot sample memory during dispatch")
        try:
            return self._control.memory_stats(backend.devices)
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._active.release()

    def memory_bytes(self) -> int:
        return sum(report.weight_bytes for report in self.memory_stats())

    def probe_invariance(self, items: list[ItemT]) -> bool:
        raise NotImplementedError("worker invariance requires an explicit reference")

    def invariant_gaps(self) -> tuple[str, ...]:
        return ()

    def shared_context_inputs(self) -> tuple[dict[str, Any], bool]:
        return {}, False

    def approximate_kernels(self) -> bool:
        return False

    def run_calibration(self, items: list[ItemT]) -> None:
        raise NotImplementedError("worker capacity comes from the handshake")


class WorkerGroupExecutor(WorkerGroup[ItemT, RowValue]):
    """The arithmetic and backbone verifiers consume raw worker rows."""

    def decode(self, items: list[ItemT], rows: list[RowValue]) -> list[RowValue]:
        return rows
