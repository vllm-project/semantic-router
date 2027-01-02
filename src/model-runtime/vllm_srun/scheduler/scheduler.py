"""Admission, deadlines and the model worker thread.

Requests are validated and rendered before they reach the queue, so the
queue only holds runnable work. One worker thread owns the model's device:
it takes queued jobs, drops those whose deadline passed, asks the model's
batcher (``batching.Batcher``, from its engine arguments) to form batches
and runs the batches one at a time. A job is answered as soon as its own
batches have run.

Planned batches run in order of their jobs' expected finish: the time a job
was queued plus its tokens at the measured cost per token of their lane
(``LoadedModel.lane``), each lane measured from its own forwards, so slow
image forwards do not make text rows look slow. The batches of different
lanes that one planning round makes share a turn (``Batch.sub``): each runs
as its own forward, the one expected to take least first, and its jobs are
answered as soon as it ran, so text rows never wait for an image forward and
a round never leaves more turns behind than it runs. Short work goes
first, yet a long job still runs once the work queued before its expected
finish is done, so nothing starves. Between two forwards the worker takes the
jobs that arrived meanwhile (on a model whose batcher coalesces, once they
have waited one batching window), so a short request waits for the forward in
flight, not for the rest of a long request, and plans them together with the
jobs of planned batches that have not started, so concurrent requests fill
forwards up to their budget instead of keeping the batches their arrival
formed. The order of forwards never changes what a batch contains, so answers
are unchanged.

With ``SchedulerLimits.layer_yield_tokens`` set, a batch of more tokens than
that may pause between its backbone layers (``yielding``): after each layer,
the worker runs, inside the paused forward, the waiting batches whose jobs are
expected to finish before it and which would not pause themselves, then lets
it continue. A forward's own time, which its lane's cost learns and
its jobs' timing records, excludes that work.

A model whose batches need no device thread may also run a request on the
thread that planned it (``run_now``), but only when the scheduler is idle:
nothing queued or planned and the worker not running a batch. Whoever runs
batches owns the model until they are done, so the caller and the worker
never run one model at once. Once other jobs are queued the caller stops
after its forward in flight and leaves its remaining batches to the worker,
so arrivals still wait for one forward, not for the rest of the request.
A caller that left (``run_now``'s ``left``) has its jobs cancelled before the
next batch.

A forward stops at its next layer (``EngineModel.stop_points``) once none of
its jobs still wants it: each was cancelled (the client left) or is past its
deadline. A job whose deadline passed before its last forward ended is
answered ``DEADLINE``, never its late results.
"""

from __future__ import annotations

import contextlib
import heapq
import itertools
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, TypeVar, cast

from ..errors import RuntimeServiceError
from ..execution.local import LocalExecutor
from ..plugins.base import DEADLINE, Batch, Job, LoadedModel, Results
from ..plugins.execution import (
    BatchExecutor,
    BatchInput,
    BatchPolicy,
    BatchRejectedError,
)
from ..timing import RunTiming
from . import yielding
from .batching import Batcher, _turn, reference
from .planner import cost

__all__ = ["DEADLINE", "Forward", "Scheduler", "SchedulerLimits"]

log = logging.getLogger(__name__)

# Seconds per token assumed until a lane's first forward is measured, and the
# weight of each later forward in the lane's running estimate.
INITIAL_TOKEN_COST = 2e-5
COST_SMOOTHING = 0.1
# A batching window waits for requests still being planned when it opened for
# at most this many windows, checking every BURST_POLL_S once its own has passed.
BURST_WINDOWS = 3
BURST_POLL_S = 0.00025
# How long ``stop`` waits for the worker by default.
STOP_SECONDS = 10.0

# The jobs of the forward this thread runs for a scheduler, while it runs.
_running = threading.local()


class _Stopped(BaseException):
    """A forward stopped at a layer because none of its jobs still wants it.

    A BaseException, like ``asyncio.CancelledError``: code that catches
    Exception around a forward (a graph capture's eager fallback, a family's
    per-item errors) lets it through, and no ``device_fault`` sees it.
    """


@dataclass
class SchedulerLimits:
    max_queue: int = 256
    max_queued_tokens: int = 1 << 22
    batch_window_ms: float = 2.0
    # A batch of more tokens than this yields between its layers; 0 never yields.
    layer_yield_tokens: int = 0


@dataclass(frozen=True, eq=False)
class Forward:
    """A forward in flight: when it started, its rows and tokens, and the requests whose rows it holds."""

    started: float
    rows: int
    tokens: int
    requests: int

    def describe(self) -> str:
        counts = (
            (self.rows, "row"),
            (self.tokens, "token"),
            (self.requests, "request"),
        )
        return ", ".join(f"{n} {noun}{'' if n == 1 else 's'}" for n, noun in counts)


@dataclass
class _Pending:
    job: Job
    future: Future[Results[Any]]
    tokens: int
    lanes: dict[str, int] = field(default_factory=dict)
    results: list[Any] = field(default_factory=list)
    remaining: int = 0
    # Items whose forward started, finished or not: they left the queue.
    launched: int = 0
    finish: float = 0.0
    started: bool = False
    timing: RunTiming | None = None


T = TypeVar("T")


@dataclass(slots=True)
class _RunControl:
    members: list[_Pending]
    nested: bool
    yielding: Callable[[Callable[[], Any]], Any] | None

    def wrap(self, work: Callable[[], T]) -> Callable[[], T]:
        watched = partial(_watched, work, self.members)
        if self.yielding is not None:
            return partial(self.yielding, watched)
        return watched


@dataclass
class _Paused:
    """A forward that may yield: its expected finish and the time spent on the work run inside it."""

    finish: float
    nested: float = 0.0
    # Set once a nested batch ran out of device memory: the forward then runs to its end.
    closed: bool = False


@dataclass(order=True)
class _Planned:
    """One batch waiting to run, ordered by its earliest owner's expected finish."""

    finish: float
    sequence: int
    batch: Batch = field(compare=False)
    owners: list[_Pending] = field(compare=False)


class Scheduler:
    def __init__(
        self,
        model: BatchPolicy[Any],
        batcher: Batcher,
        limits: SchedulerLimits | None = None,
        observe: Callable[[str, dict[str, Any]], None] | None = None,
        execute: Callable[[Callable[[], Any]], Any] | None = None,
        device_fault: Callable[[BaseException], bool] | None = None,
        planning: Callable[[float], bool] | None = None,
        on_failure: Callable[[BaseException], None] | None = None,
        *,
        executor: BatchExecutor[Any, Any] | None = None,
    ):
        """``execute`` runs each batch where the device wants its work (the CPU's one thread).
        With an explicit ``executor``, ``model`` need only supply the batch policy.
        Direct callers omitting it still supply a loaded model.

        ``device_fault`` tells an error that left the device unusable, which is
        recorded as the scheduler's ``failure``, from any other error in a
        forward, which fails only the jobs of that batch. ``planning(opened)``
        says whether a request received before ``opened`` is still being
        planned: a batching window then waits for it (``_take``).
        ``on_failure`` reports an unexpected worker exit before its outstanding
        jobs are failed. Ordinary forward errors retain their per-batch handling.
        """
        if executor is not None and execute is not None:
            raise ValueError("pass either execute or executor")
        if isinstance(executor, LocalExecutor) and executor.model is not model:
            raise ValueError(
                "Scheduler and LocalExecutor must use the same model instance"
            )
        self._model = model
        self.batcher = batcher
        self.limits = limits or SchedulerLimits()
        self.observe = observe or (lambda event, values: None)
        if executor is None:
            executor = LocalExecutor(
                cast(LoadedModel[Any, Any], model), execute or (lambda work: work())
            )
        self._executor = executor
        self.device_fault = device_fault or (lambda error: False)
        self.planning = planning or (lambda opened: False)
        self.on_failure = on_failure or (lambda error: None)
        self._queue: deque[_Pending] = deque()
        # Admitted jobs not yet answered, queued or planned, and their tokens.
        self._futures: dict[Future[Results[Any]], _Pending] = {}
        self._pending_jobs = 0
        self._pending_tokens = 0
        self._lock = threading.Condition()
        self._stopped = False
        self._groups = 0
        self._failure: BaseException | None = None
        self._fatal: Exception | None = None
        self._finished = False
        self._ready: list[_Planned] = []
        self._sequence = itertools.count()
        self._token_cost: dict[str, float] = {}
        self._owned = False
        self._forward: Forward | None = None
        self._paused: _Paused | None = None
        self._nested_ran = False
        self._replan = False
        self._nested_oom = False
        self._thread = threading.Thread(
            target=self._loop, name="vllm-srun-worker", daemon=True
        )
        if isinstance(executor, LocalExecutor):
            for layer in executor.stop_points():
                layer.register_forward_pre_hook(_stop_unwanted)

    @property
    def model(self) -> BatchPolicy[Any]:
        """The policy used for planning. For local models this is the model itself."""
        return self._model

    @property
    def _local_executor(self) -> LocalExecutor[Any, Any]:
        if not isinstance(self._executor, LocalExecutor):
            raise RuntimeError("direct device work requires a LocalExecutor")
        return self._executor

    @property
    def execute(self) -> Callable[[Callable[[], Any]], Any]:
        """Direct local work uses the same device callback as scheduled batches."""
        return self._local_executor.execute

    @execute.setter
    def execute(self, callback: Callable[[Callable[[], Any]], Any]) -> None:
        self._local_executor.execute = callback

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = STOP_SECONDS) -> bool:
        """Stop taking work and answer what is left; whether the worker exited within ``timeout`` seconds."""
        with self._lock:
            self._stopped = True
            self._lock.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def notify_fatal(self, error: Exception) -> None:
        """Close admission from an executor monitor, even when the worker is idle.

        The monitor also unblocks its executor. Only the scheduler worker reports
        the failure and settles jobs, including any it has taken out of the queue.
        """
        with self._lock:
            if self._finished or self._fatal is not None:
                return
            self._fatal = error
            self._stopped = True
            self._lock.notify_all()

    @property
    def failure(self) -> BaseException | None:
        return self._fatal if self._fatal is not None else self._failure

    @property
    def forward(self) -> Forward | None:
        """The forward running now, on the worker or on a ``run_now`` caller, if any."""
        return self._forward

    def depth(self) -> int:
        """Admitted jobs still waiting for their first forward."""
        with self._lock:
            # Planning can split one job or pack several into the same batch.
            return sum(
                not entry.started and not future.done()
                for future, entry in self._futures.items()
            )

    # -- submission ----------------------------------------------------------

    def submit(
        self, items: list[Any], *, deadline: float | None, reference: bool = False
    ) -> Future[Results[Any]]:
        return self.submit_group([items], deadlines=[deadline], reference=reference)[0]

    def submit_group(
        self,
        item_lists: list[list[Any]],
        *,
        deadlines: list[float | None],
        timing: RunTiming | None = None,
        reference: bool = False,
        alone: bool = False,
    ) -> list[Future[Results[Any]]]:
        """Queue one job per item list at once, as one group (a bundle's tasks for this model).

        ``deadlines`` holds each job's own deadline. Admission counts every
        job not yet answered, queued or planned, and refuses the whole group
        or none of it; with nothing pending it admits a group beyond either
        bound, which could never run otherwise. ``timing`` records the
        group's forwards. ``reference`` jobs (the golden check) run alone, in
        their released forwards. ``alone`` jobs (``Job.alone``) are planned
        without the batching window.
        """
        futures, pending = self._jobs(item_lists, deadlines, timing, reference, alone)
        if not pending:
            return futures
        tokens = sum(entry.tokens for entry in pending)
        with self._lock:
            if self._stopped:
                reason = (
                    "the model worker failed"
                    if self.failure is not None
                    else "the runtime is shutting down"
                )
                raise RuntimeServiceError("not_ready", reason)
            if self._pending_jobs and (
                self._pending_jobs + len(pending) > self.limits.max_queue
                or self._pending_tokens + tokens > self.limits.max_queued_tokens
            ):
                raise RuntimeServiceError(
                    "overloaded", "the request queue is full; retry later"
                )
            self._admit(pending)
            self._queue.extend(pending)
            self._lock.notify()
        return futures

    def run_now(
        self,
        item_lists: list[list[Any]],
        *,
        deadlines: list[float | None],
        timing: RunTiming | None = None,
        left: threading.Event | None = None,
    ) -> list[Future[Results[Any]]] | None:
        """Run a group on the calling thread if the scheduler is idle, else None.

        Never call it from the event loop: batches run before it returns. When
        other jobs arrive meanwhile, the worker runs the group's remaining
        batches in order with theirs and answers the futures. Models whose
        batches go to a device thread always answer None. Once ``left`` is set
        (the caller stopped waiting) the group's jobs are cancelled, so their
        remaining batches never run.
        """
        if self.model.device_thread:
            return None
        with self._lock:
            if self._stopped or self._owned or self._queue or self._ready:
                return None
            self._owned = True
        admitting = False
        try:
            futures, pending = self._jobs(item_lists, deadlines, timing)
            with self._lock:
                admitting = True
                self._admit(pending)
            self._plan(pending)
            while self._ready:
                if left is not None and left.is_set():
                    for future in futures:
                        future.cancel()
                self._run(heapq.heappop(self._ready))
                with self._lock:
                    if self._queue:
                        break
        except BaseException as exc:
            # Errors building jobs belong to the caller. Once admission starts,
            # this thread owns the same queues and futures as the worker loop.
            if admitting:
                self._fail_worker(exc)
            raise
        finally:
            self._release()
        return futures

    def _jobs(
        self,
        item_lists: list[list[Any]],
        deadlines: list[float | None],
        timing: RunTiming | None,
        reference: bool = False,
        alone: bool = False,
    ) -> tuple[list[Future[Results[Any]]], list[_Pending]]:
        futures: list[Future[Results[Any]]] = [Future() for _ in item_lists]
        pending = []
        enqueued = time.monotonic()
        strict = getattr(self.model, "strict_batches", None)
        with self._lock:
            self._groups += 1
            group = self._groups if len(item_lists) > 1 else None
        for future, items, deadline in zip(futures, item_lists, deadlines, strict=True):
            if not items:
                future.set_result([])
                continue
            job = Job(
                items=items,
                deadline=deadline,
                enqueued=enqueued,
                group=group,
                reference=reference,
                alone=alone,
                strict=not reference and callable(strict) and strict(items),
            )
            lanes: dict[str, int] = {}
            for item in items:
                lane = self._lane(item)
                lanes[lane] = lanes.get(lane, 0) + cost(item)
            pending.append(
                _Pending(job, future, sum(lanes.values()), lanes, timing=timing)
            )
        return futures, pending

    def _lane(self, item: Any) -> str:
        lane = getattr(self.model, "lane", None)
        return lane(item) if lane is not None else "text"

    def _admit(self, pending: list[_Pending]) -> None:
        """Count jobs as pending until they are answered (the caller holds the lock)."""
        for entry in pending:
            self._futures[entry.future] = entry
            self._pending_jobs += 1
            self._pending_tokens += entry.tokens
            entry.future.add_done_callback(partial(self._settle, entry))

    def _settle(self, entry: _Pending, future: Future[Results[Any]]) -> None:
        """Release an answered job's admission; a cancelled one also leaves the queue."""
        with self._lock:
            self._futures.pop(future, None)
            self._pending_jobs -= 1
            self._pending_tokens -= entry.tokens
            if future.cancelled():
                with contextlib.suppress(ValueError):
                    self._queue.remove(entry)

    def _release(self) -> None:
        with self._lock:
            self._owned = False
            self._lock.notify_all()

    # -- worker --------------------------------------------------------------

    def _loop(self) -> None:
        while True:
            try:
                taken = self._take(wait=not self._ready)
                if taken is None:
                    self._abandon()
                    return
                if self._fatal is not None:
                    raise self._fatal
                # Jobs a pause planned but did not run are planned again with new arrivals.
                replan, self._replan = self._replan, False
                self._plan(self._unstarted() + taken if taken or replan else taken)
                if self._ready:
                    self._run(heapq.heappop(self._ready))
            except BaseException as exc:
                self._fail_worker(exc)
                return
            finally:
                self._release()

    def _fail_worker(self, error: BaseException) -> None:
        """Close admission and settle all jobs, including work between queue and ready."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
            if self._fatal is not None:
                error = self._fatal
            self._failure = error
            self._stopped = True
            futures = tuple(self._futures)
            self._queue.clear()
            self._ready.clear()
            self._lock.notify_all()
        log.exception("Model scheduler worker failed")
        try:
            self.on_failure(error)
        except BaseException:
            log.exception("Reporting model scheduler failure failed")
        finally:
            for future in futures:
                _fail(future, error)

    def _unstarted(self) -> list[_Pending]:
        """Take back the planned batches whose jobs have not started, to plan them with new arrivals.

        A planning round sees only the jobs that arrived during the forward
        before it, so without this, concurrent requests would keep the small
        batches their arrival formed and never fill a forward's budget. Only
        whole jobs of no other batch come back; reference jobs keep their
        released forwards.
        """
        batches: dict[int, int] = {}
        for entry in self._ready:
            for pending in entry.owners:
                batches[id(pending)] = batches.get(id(pending), 0) + 1
        back: list[_Pending] = []
        kept: list[_Planned] = []
        for entry in self._ready:
            if all(
                not pending.started
                and not pending.job.reference
                and not pending.job.strict
                and batches[id(pending)] == 1
                for pending in entry.owners
            ):
                back.extend(entry.owners)
            else:
                kept.append(entry)
        if back:
            heapq.heapify(kept)
            self._ready = kept
        return sorted(back, key=lambda pending: pending.job.enqueued)

    def _take(self, *, wait: bool) -> list[_Pending] | None:
        """Own the model and take queued jobs to plan, or None once stopped.

        With ``wait`` (nothing planned) block until work arrives and, when the
        batcher coalesces and a queued job may merge, hold the batching window,
        then take everything. The window also waits, up to ``BURST_WINDOWS``
        windows, while requests received before it opened are still being
        planned, so a burst of concurrent requests forms one batch whatever
        their planning takes. Without it take at once the jobs that need not
        wait (all of them when the batcher does not coalesce, and references)
        and the others once they have waited a window. Either way wait while a
        ``run_now`` caller owns the model; batches a caller left planned count
        as planned work.
        """
        with self._lock:
            while (
                self._owned or (wait and not self._queue and not self._ready)
            ) and not self._stopped:
                self._lock.wait()
            if self._stopped:
                return None
            self._owned = True
            window = self.limits.batch_window_ms / 1000.0
            if not wait or self._ready:
                return self._ripe(time.monotonic())
            coalescing = any(self._waits(pending) for pending in self._queue)
            if window > 0 and coalescing:
                opened = time.monotonic()
                deadline, limit = opened + window, opened + BURST_WINDOWS * window
                while not self._stopped:
                    now = time.monotonic()
                    if now >= deadline and (now >= limit or not self.planning(opened)):
                        break
                    until = (
                        deadline if now < deadline else min(limit, now + BURST_POLL_S)
                    )
                    self._lock.wait(timeout=until - now)
            taken = list(self._queue)
            self._queue.clear()
            return taken

    def _ripe(self, now: float) -> list[_Pending]:
        """Take the queued jobs that need not wait for the batching window, or have waited it (lock held)."""
        window = self.limits.batch_window_ms / 1000.0
        taken: list[_Pending] = []
        kept: deque[_Pending] = deque()
        for pending in self._queue:
            if now - pending.job.enqueued >= window or not self._waits(pending):
                taken.append(pending)
            else:
                kept.append(pending)
        self._queue = kept
        return taken

    def _waits(self, pending: _Pending) -> bool:
        """Whether a queued job waits for the batching window before it is planned."""
        job = pending.job
        return self.batcher.coalesces and not (job.reference or job.strict or job.alone)

    def _plan(self, taken: list[_Pending]) -> None:
        now = time.monotonic()
        by_kind: dict[bool | Future[Results[Any]], list[_Pending]] = {}
        for pending in taken:
            if pending.future.done():
                continue
            if pending.job.deadline is not None and now > pending.job.deadline:
                self._expire(pending)
                continue
            pending.results = [None] * len(pending.job.items)
            pending.remaining = len(pending.job.items)
            pending.finish = pending.job.enqueued + sum(
                tokens * self._token_cost.get(lane, INITIAL_TOKEN_COST)
                for lane, tokens in pending.lanes.items()
            )
            # Rejecting one strict request must never fail its queued neighbours.
            job = pending.job
            kind = pending.future if job.strict else job.reference
            by_kind.setdefault(kind, []).append(pending)
        for group in by_kind.values():
            owners = {id(pending.job): pending for pending in group}
            jobs = [pending.job for pending in group]
            budget = self.model.forward_token_budget()
            try:
                batches = (
                    reference(self.model, jobs, budget)
                    if jobs[0].reference
                    else self.batcher.plan(jobs, budget)
                )
            except Exception as exc:
                if self._fatal is not None:
                    return
                for pending in group:
                    _fail(pending.future, exc)
                continue
            planned_rows = dict.fromkeys(owners, 0)
            for batch in batches:
                members = {id(job): owners[id(job)] for job, _ in batch.parts}
                for job, indices in batch.parts:
                    planned_rows[id(job)] += len(indices)
                heapq.heappush(
                    self._ready,
                    _Planned(
                        min(member.finish for member in members.values()),
                        next(self._sequence),
                        batch,
                        list(members.values()),
                    ),
                )
            for key, rows in planned_rows.items():
                if rows != owners[key].remaining:
                    _fail(
                        owners[key].future,
                        RuntimeError("the batcher did not plan every item once"),
                    )

    def _run(self, planned: _Planned, *, nested: bool = False) -> None:
        """Run a planned batch, or each batch of a turn that merges lanes, cheapest first.

        ``nested`` batches run inside a yielding forward (``_between``), on its thread.
        """
        owners = {id(pending.job): pending for pending in planned.owners}
        batches = sorted(planned.batch.sub or (planned.batch,), key=self._seconds)
        for batch in batches:
            members = [owners[id(job)] for job, _ in batch.parts]
            # Checked before each batch: an earlier one, and any work it paused for, took time.
            now = time.monotonic()
            for pending in members:
                if (
                    not pending.future.done()
                    and pending.job.deadline is not None
                    and now > pending.job.deadline
                ):
                    self._expire(pending)
            if self._failure is not None:
                for pending in members:
                    _fail(pending.future, self._failure)
            elif not all(pending.future.done() for pending in members):
                # A turn's cutoff is its earliest job's; this batch's is its own jobs'.
                finish = min(pending.finish for pending in members)
                self._run_batch(batch, members, next(self._sequence), finish, nested)

    def _seconds(self, batch: Batch) -> float:
        """A batch's expected forward time at its lane's measured cost per token."""
        tokens = sum(cost(item) for item in batch.items())
        return tokens * self._token_cost.get(batch.lane, INITIAL_TOKEN_COST)

    def _yields(self, batch: Batch) -> bool:
        """Whether a batch is large enough to yield between its layers."""
        limit = self.limits.layer_yield_tokens
        return limit > 0 and sum(cost(item) for item in batch.items()) > limit

    def _between(self, settle: Callable[[], None] | None = None) -> bool:
        """Between two layers of a yielding forward: run the work waiting to go before it.

        Only batches whose own jobs are expected to finish before the paused
        forward's, and which would not yield themselves, run here, so the
        forward resumes once the work queued before its expected finish is
        done, and nothing it runs pauses in turn: one level deep at most. Of a
        turn that merges lanes, the other batches stay queued. ``settle``
        finishes the forward's launched layers before the nested work's time
        starts, so each is charged its own. Answers whether any work ran.
        """
        paused = self._paused
        now = time.monotonic()
        if paused is None or paused.closed:
            return False
        with self._lock:
            taken = [] if self._stopped else self._ripe(now)
        if taken:
            try:
                self._plan(taken)
            except BaseException as exc:
                # As on the worker (``_loop``): admitted jobs are settled, then the forward ends.
                self._fail_worker(exc)
                raise
            self._replan = True
        runnable = []
        for entry in sorted(self._ready):
            if entry.finish >= paused.finish:
                continue
            # A strict entry has one owner and one released batch. Keep a
            # small tail behind earlier batches that cannot run in a pause.
            owner = entry.owners[0]
            if owner.job.strict and owner.remaining != len(entry.batch.parts[0][1]):
                continue
            owners = {id(pending.job): pending for pending in entry.owners}
            batches = entry.batch.sub or (entry.batch,)
            small = [
                batch
                for batch in batches
                if not self._yields(batch)
                and _earliest([batch], owners) < paused.finish
            ]
            if small:
                runnable.append((entry, owners, batches, small))
        if not runnable:
            return False
        if settle is not None:
            settle()
        started = time.monotonic()
        outer = self._forward
        self._paused = None
        self._nested_oom = False
        self._nested_ran = False
        try:
            with yielding.suspended():
                for entry, owners, batches, small in runnable:
                    if self._halted():
                        break
                    self._ready.remove(entry)
                    waiting = sorted(small, key=self._seconds)
                    while waiting and not self._halted():
                        self._run(self._entry([waiting.pop(0)], owners), nested=True)
                    # What did not run here keeps its place, at its own jobs' expected finish.
                    left = [b for b in batches if all(b is not s for s in small)]
                    left += waiting
                    if left:
                        self._ready.append(self._entry(left, owners))
                    heapq.heapify(self._ready)
        finally:
            # Memory the paused forward holds left too little for its waiting work.
            paused.closed = self._nested_oom
            self._paused = paused
            if self._nested_ran:
                ended = time.monotonic()
                paused.nested += ended - started
                # The forward resumes now, so the watchdog times it afresh.
                self._forward = replace(outer, started=ended) if outer else None
            else:
                self._forward = outer
        if self._failure is not None:
            # The device is lost: the paused forward must not launch another layer on it.
            raise self._failure
        if self._nested_ran:
            self.observe("yield", {"batches": len(runnable)})
        return self._nested_ran

    def _halted(self) -> bool:
        """Whether a pause stops running work: out of memory, a lost device or shutdown."""
        return self._nested_oom or self._failure is not None or self._stopped

    def _entry(self, batches: list[Batch], owners: dict[int, _Pending]) -> _Planned:
        """``batches`` planned as one entry (a turn when several), at their own jobs' earliest expected finish."""
        return _Planned(
            _earliest(batches, owners),
            next(self._sequence),
            batches[0] if len(batches) == 1 else _turn(tuple(batches)),
            _members(batches, owners),
        )

    def _yielding(self, work: Callable[[], Any]) -> Any:
        with yielding.yielding(self._between):
            return work()

    def _run_batch(
        self,
        batch: Batch,
        members: list[_Pending],
        sequence: int,
        finish: float = 0.0,
        nested: bool = False,
    ) -> None:
        items = batch.items()
        tokens = sum(cost(item) for item in items)
        started = time.monotonic()
        for pending, (_, indices) in zip(members, batch.parts, strict=True):
            pending.launched += len(indices)
            if not pending.started:
                pending.started = True
                self.observe("queue", {"seconds": started - pending.job.enqueued})
        if nested:
            self._nested_ran = True
        paused = _Paused(finish) if not nested and self._yields(batch) else None
        try:
            inputs = BatchInput(
                items.copy(),
                exact=batch.exact,
                shared_prefix=batch.shared_prefix,
                lane=batch.lane,
                reference=members[0].job.reference,
            )
            control = _RunControl(
                members, nested, self._yielding if paused is not None else None
            )
            expected_count = len(items)
            if self._fatal is not None:
                return
            self._forward = Forward(started, expected_count, tokens, len(members))
            if not nested:
                self._paused = paused
            try:
                values = self._executor.run(inputs, control)
            finally:
                # A nested batch leaves no forward behind: the paused one is timed afresh when it resumes.
                self._forward = None
                if not nested:
                    self._paused = None
            # Validate the whole forward before publishing any job's results.
            if not isinstance(values, list):
                raise RuntimeError("executor must return an ordered list of results")
            # A future's completion callbacks can run during scatter. Detach the
            # result list before the first callback can change subsequent rows.
            values = list.copy(values)
            if len(values) != expected_count:
                raise RuntimeError(
                    f"model result count mismatch: expected {expected_count}, got {len(values)}"
                )
            if len(inputs.items) != expected_count:
                raise RuntimeError("executor changed the input row count")
            if any(a is not b for a, b in zip(items, inputs.items, strict=True)):
                raise RuntimeError("executor replaced or reordered input rows")
        except _Stopped:
            # Every job was cancelled or is past its deadline: not a fault, and no forward to measure.
            ended = time.monotonic()
            _timed(members, sequence, _own(started, ended, paused), ended)
            for pending in members:
                if not pending.future.done():
                    self._expire(pending)
            return
        except Exception as exc:
            ended = time.monotonic()
            _timed(members, sequence, _own(started, ended, paused), ended)
            if self._fatal is not None:
                return
            if self.device_fault(exc):
                self._failure = exc
            if isinstance(exc, BatchRejectedError):
                alone = len(members) == 1 and not nested
                code = (
                    "request_too_large" if alone and exc.exceeds_limit else "overloaded"
                )
                error: Exception = RuntimeServiceError(code, str(exc))
            else:
                error = _out_of_memory(exc, len(members), nested) or exc
                if nested and error is not exc:
                    self._nested_oom = True
            for pending in members:
                _fail(pending.future, error)
            return
        ended = time.monotonic()
        seconds = _own(started, ended, paused)
        _timed(members, sequence, seconds, ended)
        self.observe(
            "forward", {"seconds": seconds, "rows": expected_count, "tokens": tokens}
        )
        lanes = (
            {batch.lane} if not batch.exact else {self._lane(item) for item in items}
        )
        if tokens and len(lanes) == 1:
            lane = lanes.pop()
            sample = seconds / tokens
            known = self._token_cost.get(lane)
            self._token_cost[lane] = (
                sample if known is None else known + COST_SMOOTHING * (sample - known)
            )
        # Decide once for the complete batch, before any completion callback runs.
        if self._fatal is not None:
            return
        owners = {id(pending.job): pending for pending in members}
        cursor = 0
        for job, indices in batch.parts:
            pending = owners[id(job)]
            for index in indices:
                pending.results[index] = values[cursor]
                cursor += 1
            pending.remaining -= len(indices)
            if pending.remaining == 0:
                if _wanted([pending], ended):
                    _resolve(pending.future, pending.results)
                elif not pending.future.done():
                    self._expire(pending)

    def _expire(self, pending: _Pending) -> None:
        _resolve(pending.future, DEADLINE)
        self.observe(
            "deadline", {"questions": len(pending.job.items) - pending.launched}
        )

    def _abandon(self) -> None:
        """Answer every queued or planned job once the scheduler stops."""
        with self._lock:
            while self._owned:
                self._lock.wait()
            if self._fatal is not None:
                raise self._fatal
            self._finished = True
            queued = list(self._queue)
            self._queue.clear()
        planned = [pending for entry in self._ready for pending in entry.owners]
        self._ready.clear()
        error = RuntimeServiceError("not_ready", "the runtime is shutting down")
        for pending in itertools.chain(queued, planned):
            _fail(pending.future, error)


def _wanted(members: list[_Pending], now: float) -> bool:
    """Whether a job of ``members`` is neither answered (a cancelled one too) nor past its deadline at ``now``."""
    return any(
        not pending.future.done()
        and (pending.job.deadline is None or now <= pending.job.deadline)
        for pending in members
    )


def _watched(work: Callable[[], Any], members: list[_Pending]) -> Any:
    """``work`` with its jobs known to the stop points on the thread it runs on."""
    outer = getattr(_running, "members", None)
    _running.members = members
    try:
        return work()
    finally:
        _running.members = outer


def _stop_unwanted(module: Any, args: Any) -> None:
    """Stop the thread's forward before this layer once none of its jobs wants it, unless capturing a device graph."""
    members = getattr(_running, "members", None)
    if (
        members is not None
        and not _wanted(members, time.monotonic())
        and not _capturing()
    ):
        raise _Stopped


def _capturing() -> bool:
    """Whether this thread is capturing a CUDA / NPU graph, which a stop would break."""
    import torch

    apis: tuple[Any, ...] = (torch.cuda, getattr(torch, "npu", None))
    return any(
        hasattr(api, "is_current_stream_capturing")
        and api.is_available()
        and api.is_current_stream_capturing()
        for api in apis
    )


def _members(batches: list[Batch], owners: dict[int, _Pending]) -> list[_Pending]:
    return list(
        {id(job): owners[id(job)] for b in batches for job, _ in b.parts}.values()
    )


def _earliest(batches: list[Batch], owners: dict[int, _Pending]) -> float:
    """The earliest expected finish of the jobs with rows in ``batches``."""
    return min(member.finish for member in _members(batches, owners))


def _own(started: float, ended: float, paused: _Paused | None) -> float:
    """A forward's own seconds: the work it ran between its layers is not its time."""
    return ended - started - (paused.nested if paused is not None else 0.0)


def _timed(
    members: list[_Pending], sequence: int, seconds: float, ended: float
) -> None:
    """Record a forward in the timing of every group it ran items for, before any is answered."""
    for pending in members:
        if pending.timing is not None and not pending.future.done():
            pending.timing.ran(sequence, seconds, ended)


def _resolve(future: Future[Results[Any]], result: Results[Any]) -> None:
    """Answer ``future`` unless it is answered or its caller cancelled it (the client left)."""
    with contextlib.suppress(InvalidStateError):
        future.set_result(result)


def _out_of_memory(
    error: BaseException, jobs: int, nested: bool = False
) -> RuntimeServiceError | None:
    """A forward out of device memory as the request's answer: too large alone, overloaded beside other requests.

    A batch run inside a paused forward (``nested``) shares the device with
    it, so it is overloaded however many jobs it holds.
    """
    if type(error).__name__ != "OutOfMemoryError":  # torch's, on any accelerator
        return None
    if nested:
        return RuntimeServiceError(
            "overloaded",
            "the batch holding this request ran out of device memory beside a paused forward",
        )
    if jobs == 1:
        return RuntimeServiceError(
            "request_too_large",
            "the request needs more device memory than the model has free",
        )
    return RuntimeServiceError(
        "overloaded", "the batch holding this request ran out of device memory"
    )


def _fail(future: Future[Results[Any]], error: BaseException) -> None:
    with contextlib.suppress(InvalidStateError):
        future.set_exception(error)
