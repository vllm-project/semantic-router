"""Serial control of one replica. Only pre-compute refusals can be retried."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from ..distributed.ownership import DeviceClaim
from ..distributed.topology import Replica
from ..errors import UnsupportedArgumentError, UnsupportedDeviceError
from ..plugins.execution import BatchRejectedError
from .bootstrap import RankMemory, StagedLoad
from .payload import Rows, RowValue, unpack_rows
from .protocol import (
    Access,
    DiscoveryFailure,
    Frame,
    Phase,
    ProtocolError,
    RankStep,
    Refusal,
    RunFailure,
    Words,
    stale,
)
from .steps import InvalidPlanError, Step, StepResult, execute_ordered

_PAIR = 2


@dataclass(frozen=True)
class Work:
    ranks: tuple[RankStep, ...]
    # Only the planner can supply a semantically equivalent full recomputation.
    recompute: tuple[RankStep, ...] | None = None
    # Host-only checks. No application objects cross the worker channel.
    validate: Callable[[Rows], None] | None = None
    validate_retry: Callable[[RankStep, RankStep], None] | None = None
    probe: Words = ()


class ReservationError(BatchRejectedError):
    """No worker was reserved, or all workers acknowledged the abort."""


class Channel(Protocol):
    def exchange(
        self,
        messages: list[bytes],
        deadline: float,
        *,
        discard: Callable[[int, bytes], bool] | None = None,
    ) -> list[bytes]: ...


class Coordinator:
    def __init__(self, replica: Replica, channel: Channel, step_timeout: float) -> None:
        self.replica = replica
        self.channel = channel
        self.timeout = step_timeout
        self.seq = 0
        self.deadline = 0.0
        self.capacity = 0
        self.claim = DeviceClaim()
        self.pending = False

    def _reply(self, phase: Phase, rank: int, raw: bytes) -> Frame:
        frame = Frame.decode(raw, self.replica, rank, reply=True)
        if (frame.seq, frame.phase) != (self.seq, phase):
            raise ProtocolError("out-of-order worker acknowledgement")
        if phase == Phase.DISCOVER:
            if frame.data == DiscoveryFailure.DEVICE.value:
                raise UnsupportedDeviceError(
                    f"unsupported device on rank {rank}: check the visible index and architecture"
                )
            if frame.data == DiscoveryFailure.CONFIG.value:
                raise UnsupportedArgumentError(
                    f"unsupported collective configuration on rank {rank}"
                )
        if phase == Phase.RUN and frame.data in (
            RunFailure.MEMORY.value,
            RunFailure.EXECUTION.value,
        ):
            reason = RunFailure(frame.data).name.lower()
            raise RuntimeError(f"worker failed during RUN on rank {rank} ({reason})")
        return frame

    def _discard(self, phase: Phase, rank: int, raw: bytes) -> bool:
        if stale(raw, self.replica):
            return True
        if phase in (Phase.DISCOVER, Phase.RUN):
            # A peer may already be waiting in a collective that the failed
            # rank never entered. Fence on arrival, before waiting for all.
            self._reply(phase, rank, raw)
        return False

    def _frames(
        self, phase: Phase, controls: list[Words] | None = None, payload: bytes = b""
    ) -> list[Frame]:
        if controls is None:
            controls = [()] * self.replica.size
        messages = [
            Frame(self.seq, phase, data, payload).encode(self.replica, rank)
            for rank, data in enumerate(controls)
        ]
        replies = self.channel.exchange(
            messages, self.deadline, discard=partial(self._discard, phase)
        )
        if len(replies) != self.replica.size:
            raise ProtocolError("missing worker acknowledgement")
        return [self._reply(phase, rank, raw) for rank, raw in enumerate(replies)]

    def _exchange(
        self, phase: Phase, controls: list[Words] | None = None, payload: bytes = b""
    ) -> list[Words]:
        return [f.data for f in self._frames(phase, controls, payload)]

    def _ack(self, phase: Phase) -> None:
        if any(self._exchange(phase)):
            raise ProtocolError("unexpected acknowledgement payload")

    def start(self, deadline: float, load: StagedLoad | None = None) -> None:
        self.deadline = deadline
        if load is not None:
            if load.backend is not None:
                self.claim.acquire(
                    load.backend.accelerator,
                    load.backend.devices,
                    self._exchange(Phase.DISCOVER),
                )
                self._ack(Phase.CONNECT)
            if tuple(self._exchange(Phase.INSPECT)) != load.identities:
                raise ProtocolError("inconsistent shard plans")
            if tuple(self._exchange(Phase.LOAD)) != load.receipts:
                raise ProtocolError("incomplete shard loading")
        reports = self._exchange(Phase.START)
        if any(len(r) != 1 or r[0] <= 0 for r in reports):
            raise ProtocolError("invalid worker capacity")
        self.capacity = min(r[0] for r in reports)

    def _barrier(self, phase: Phase) -> None:
        self.seq += 1
        self.deadline = time.monotonic() + self.timeout
        self._ack(phase)

    def memory_stats(self, devices: tuple[int, ...]) -> tuple[RankMemory, ...]:
        self.seq += 1
        self.deadline = time.monotonic() + self.timeout
        reports = self._exchange(Phase.MEMORY)
        return tuple(
            RankMemory.parse(data, rank, devices[rank])
            for rank, data in enumerate(reports)
        )

    def begin_traffic(self) -> None:
        self._barrier(Phase.TRAFFIC)

    def _validate(
        self, ranks: tuple[RankStep, ...], slots: Words, *, recompute: bool = False
    ) -> RankStep:
        if len(ranks) != self.replica.size:
            raise ProtocolError("expected one input per rank")
        for rank in ranks:
            rank.validate(slots)
        first = ranks[0]
        if recompute and first.access not in (Access.NONE, Access.SAVE):
            raise ProtocolError("recomputation must be self-contained")
        for rank in ranks[1:]:
            if (
                rank.operation != first.operation
                or rank.rows != first.rows
                or rank.payload != first.payload
                or rank.width != first.width
                or rank.access != first.access
                or (rank.key, rank.version) != (first.key, first.version)
            ):
                raise ProtocolError("incompatible worker plans")
        # A plan can expand one scheduler item into many rows. Decline before
        # consuming a sequence number or pinning state, including on a retry.
        if not first.fits_frame(slots):
            raise ReservationError(
                "worker step exceeds frame row limit or payload budget",
                exceeds_limit=True,
            )
        return first

    def _reserve(self, step: Step[Work]) -> None:
        ranks = step.payload.ranks
        first = self._validate(ranks, step.slots)
        self.seq += 1
        self.deadline = time.monotonic() + self.timeout
        if first.access in (Access.READ, Access.RELEASE):
            probes = self._exchange(
                Phase.PROBE,
                [(first.key, first.version, *step.payload.probe)] * len(ranks),
            )
            if any(p not in ((0,), (1,)) for p in probes):
                raise ProtocolError("invalid state probe")
            if (0,) in probes:
                self._ack(Phase.ABORT)
                fallback = step.payload.recompute
                if fallback is None:
                    raise ReservationError(
                        "missing worker state and no recomputation plan"
                    )
                # The old read must not be consumed by a self-contained retry.
                # A replacement can be staged for subsequent steps.
                if (
                    fallback
                    and fallback[0].access == Access.SAVE
                    and (
                        first.access != Access.READ
                        or fallback[0].key != first.key
                        or fallback[0].version <= first.version
                    )
                ):
                    raise ProtocolError("invalid replacement state")
                # Discard a partial hit on *all* members before re-budgeting.
                self.seq += 1
                if any(
                    self._exchange(
                        Phase.DROP, [(first.key, first.version)] * len(ranks)
                    )
                ):
                    raise ProtocolError("unexpected eviction acknowledgement")
                retry = self._validate(fallback, step.slots, recompute=True)
                if retry.width != first.width:
                    raise ProtocolError("recomputation changed result shape")
                # Rebuilding a prefix may change the payload and cost, but
                # each logical row must still feed the same output slot.
                if retry.rows != first.rows:
                    raise ProtocolError("recomputation changed logical rows")
                if step.payload.validate_retry is not None:
                    # Shared payloads can still have different rank-local words,
                    # such as block lengths. Validate each distinct pair.
                    step.payload.validate_retry(first, retry)
                    for old, new in zip(ranks[1:], fallback[1:], strict=True):
                        if old is not first or new is not retry:
                            step.payload.validate_retry(old, new)
                ranks = fallback
                self.seq += 1

        # The declared peak includes live state, inputs and temporary space.
        # Members may still decline based on their live resource availability.
        controls = [r.pack(step.slots) for r in ranks]
        ready = self._exchange(Phase.PREPARE, controls, ranks[0].payload)
        self._check_prepared(ranks, ready)

    def _check_prepared(self, ranks: tuple[RankStep, ...], ready: list[Words]) -> None:
        # Check every reply even when another rank declined. A malformed
        # acknowledgement fences the group and a hard limit outranks pressure.
        limit: int | None = None
        busy: int | None = None
        for rank, (spec, reply) in enumerate(zip(ranks, ready, strict=True)):
            if reply not in ((0,), Refusal.LIMIT.value, (1, spec.units, *spec.rows)):
                raise ProtocolError(f"incompatible prepared layout on rank {rank}")
            if reply == Refusal.LIMIT.value:
                limit = rank
            elif reply == (0,):
                busy = rank
        exceeds = limit is not None or any(r.units > self.capacity for r in ranks)
        if exceeds or busy is not None:
            self._ack(Phase.ABORT)
            refused = limit if limit is not None else busy
            source = f"rank {refused}" if refused is not None else "the replica"
            raise ReservationError(
                f"insufficient worker capacity during PREPARE on {source}",
                exceeds_limit=exceeds,
            )

    def _dispatch(self, step: Step[Work]) -> StepResult[RowValue, int | None]:
        self._reserve(step)
        # From the first send onward even a partial failure fences the replica.
        self.pending = True
        replies = self._frames(Phase.RUN)
        frame = replies.pop(self.replica.output_rank)
        output = frame.data
        if (
            any(r.data or r.payload for r in replies)
            or len(output) < _PAIR
            or output[0] not in (0, 1)
            or (not output[0] and output[1] != 0)
        ):
            raise ProtocolError("invalid worker output")
        rows = unpack_rows(
            output[_PAIR:], frame.payload, step.slots, step.payload.ranks[0].width
        )
        if step.payload.validate is not None:
            step.payload.validate(rows)
        return StepResult(rows, output[1] if output[0] else None)

    def _commit(self) -> None:
        self._ack(Phase.COMMIT)
        self.pending = False

    def execute(
        self, count: int, plan: Generator[Step[Work], int | None, None]
    ) -> list[RowValue]:
        try:
            results = execute_ordered(count, plan, self._dispatch, self._commit)
        except (InvalidPlanError, ReservationError) as exc:
            if self.pending:
                raise ProtocolError("unsafe rejection after dispatch") from None
            self._barrier(Phase.CLEAR)
            # Only validation between steps is safe. A bad worker reply or
            # failed CLEAR must still retire the replica.
            if isinstance(exc, InvalidPlanError):
                raise ReservationError(str(exc)) from exc
            raise
        self._barrier(Phase.CLEAR)
        return results
