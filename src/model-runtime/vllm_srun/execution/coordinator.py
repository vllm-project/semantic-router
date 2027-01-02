"""Serial control of one replica. Only pre-compute refusals can be retried."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from ..distributed.topology import Replica
from ..plugins.execution import BatchRejectedError
from .protocol import Access, Frame, Phase, ProtocolError, RankStep, Words, stale
from .steps import Step, StepResult, execute_ordered

_PAIR = 2


@dataclass(frozen=True)
class Work:
    ranks: tuple[RankStep, ...]
    # Only the planner can supply a semantically equivalent full recomputation.
    recompute: tuple[RankStep, ...] | None = None


class ReservationError(BatchRejectedError):
    """No worker was reserved, or all workers acknowledged the abort."""


class Channel(Protocol):
    def exchange(
        self,
        messages: list[bytes],
        deadline: float,
        *,
        discard: Callable[[bytes], bool] | None = None,
    ) -> list[bytes]: ...


class Coordinator:
    def __init__(self, replica: Replica, channel: Channel, step_timeout: float) -> None:
        self.replica = replica
        self.channel = channel
        self.timeout = step_timeout
        self.seq = 0
        self.deadline = 0.0
        self.capacity = 0
        self.pending = False

    def _exchange(
        self, phase: Phase, payloads: list[Words] | None = None
    ) -> list[Words]:
        if payloads is None:
            payloads = [()] * self.replica.size
        messages = [
            Frame(self.seq, phase, data).encode(self.replica, rank)
            for rank, data in enumerate(payloads)
        ]
        replies = self.channel.exchange(
            messages, self.deadline, discard=partial(stale, replica=self.replica)
        )
        if len(replies) != self.replica.size:
            raise ProtocolError("missing worker acknowledgement")
        result = []
        for rank, raw in enumerate(replies):
            frame = Frame.decode(raw, self.replica, rank, reply=True)
            if (frame.seq, frame.phase) != (self.seq, phase):
                raise ProtocolError("out-of-order worker acknowledgement")
            result.append(frame.data)
        return result

    def _ack(self, phase: Phase) -> None:
        if any(self._exchange(phase)):
            raise ProtocolError("unexpected acknowledgement payload")

    def start(self, deadline: float) -> None:
        self.deadline = deadline
        reports = self._exchange(Phase.START)
        if any(len(r) != 1 or r[0] <= 0 for r in reports):
            raise ProtocolError("invalid worker capacity")
        self.capacity = min(r[0] for r in reports)

    def _barrier(self, phase: Phase) -> None:
        self.seq += 1
        self.deadline = time.monotonic() + self.timeout
        self._ack(phase)

    def begin_traffic(self) -> None:
        self._barrier(Phase.TRAFFIC)

    def _validate(
        self, ranks: tuple[RankStep, ...], slots: Words, *, recompute: bool = False
    ) -> RankStep:
        if len(ranks) != self.replica.size:
            raise ProtocolError("expected one input per rank")
        first = ranks[0]
        if recompute and first.access != Access.NONE:
            raise ProtocolError("recomputation must be self-contained")
        for rank in ranks[1:]:
            if (
                rank.operation != first.operation
                or rank.rows != first.rows
                or rank.access != first.access
                or (rank.key, rank.version) != (first.key, first.version)
            ):
                raise ProtocolError("incompatible worker plans")
        # A plan can expand one scheduler item into many rows. Decline before
        # consuming a sequence number or pinning state, including on a retry.
        if not first.fits_frame(slots):
            for rank in ranks:
                rank.validate(slots)
            raise ReservationError(
                "worker step exceeds frame row limit", exceeds_limit=True
            )
        return first

    def _reserve(self, step: Step[Work]) -> None:
        ranks = step.payload.ranks
        first = self._validate(ranks, step.slots)
        self.seq += 1
        self.deadline = time.monotonic() + self.timeout
        if first.access in (Access.READ, Access.RELEASE):
            probes = self._exchange(
                Phase.PROBE, [(first.key, first.version)] * len(ranks)
            )
            if any(p not in ((0,), (1,)) for p in probes):
                raise ProtocolError("invalid state probe")
            if (0,) in probes:
                self._ack(Phase.ABORT)
                # Discard a partial hit on *all* members before re-budgeting.
                self.seq += 1
                if any(
                    self._exchange(
                        Phase.DROP, [(first.key, first.version)] * len(ranks)
                    )
                ):
                    raise ProtocolError("unexpected eviction acknowledgement")
                fallback = step.payload.recompute
                if fallback is None:
                    raise ReservationError(
                        "missing worker state and no recomputation plan"
                    )
                self._validate(fallback, step.slots, recompute=True)
                ranks = fallback
                self.seq += 1

        # The declared peak includes live state, inputs and temporary space.
        # Members may still decline based on their live resource availability.
        payloads = [r.pack(step.slots) for r in ranks]
        ready = self._exchange(Phase.PREPARE, payloads)
        for rank, reply in zip(ranks, ready, strict=True):
            if reply not in ((0,), (1, rank.units, *rank.rows)):
                raise ProtocolError("incompatible prepared layout")
        exceeds = any(r.units > self.capacity for r in ranks)
        if (0,) in ready or exceeds:
            self._ack(Phase.ABORT)
            raise ReservationError(
                "insufficient worker capacity", exceeds_limit=exceeds
            )

    def _dispatch(self, step: Step[Work]) -> StepResult[int, int | None]:
        self._reserve(step)
        # From the first send onward even a partial failure fences the replica.
        self.pending = True
        replies = self._exchange(Phase.RUN)
        output = replies.pop(self.replica.output_rank)
        if (
            any(replies)
            or len(output) != _PAIR + _PAIR * len(step.slots)
            or output[0] not in (0, 1)
            or (not output[0] and output[1] != 0)
        ):
            raise ProtocolError("invalid worker output")
        rows = tuple(zip(output[2::2], output[3::2], strict=True))
        return StepResult(rows, output[1] if output[0] else None)

    def _commit(self) -> None:
        self._ack(Phase.COMMIT)
        self.pending = False

    def execute(
        self, count: int, plan: Generator[Step[Work], int | None, None]
    ) -> list[int]:
        try:
            results = execute_ordered(count, plan, self._dispatch, self._commit)
        except ReservationError:
            if self.pending:
                raise ProtocolError("unsafe rejection after dispatch") from None
            self._barrier(Phase.CLEAR)
            raise
        self._barrier(Phase.CLEAR)
        return results
