"""One replica member. No request parsing, scheduling or collective decisions here."""

from __future__ import annotations

import socket
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol

from ..distributed.groups import cpu_group
from ..distributed.topology import Replica
from ..errors import UnsupportedArgumentError, UnsupportedDeviceError
from ..supervision.group import recv_frame, send_frame
from .bootstrap import Admission, DeviceBudgetError, Loaded, StagedLoad
from .payload import Rows, pack_rows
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
)

_PAIR = 2


@dataclass(frozen=True)
class Completion:
    rows: Rows = ()
    feedback: int | None = None
    state: object | None = None


class RankRunner(Protocol):
    @property
    def capacity(self) -> int: ...

    def prepare(self, step: RankStep) -> RankStep | None:
        """Return actual inputs or decline. Do not retain external reservations.

        The worker owns the temporary RankStep until abort or commit. Only
        Completion.state can outlive that step, and never the current batch.
        """
        ...

    def run(self, step: RankStep, slots: Words, state: object | None) -> Completion: ...


RunnerFactory = Callable[[Replica, int, Any], RankRunner]


class Worker:
    """One batch owns the state table. Only COMMIT makes staged values visible."""

    def __init__(
        self,
        runner: RankRunner,
        *,
        output: bool,
        admits: Admission | None = None,
        complete: Callable[[object, Words], bool] | None = None,
    ) -> None:
        self.admits = admits
        self.complete = complete
        self.runner = runner
        self.output = output
        self.states: dict[tuple[int, int], object] = {}
        self.seq = 0
        self.phase: Phase | None = None
        self.pinned: tuple[int, int] | None = None
        self.prepared: RankStep | None = None
        self.slots: Words = ()
        self.pending: object | None = None

    def accept(self, frame: Frame) -> Frame:
        seq, phase, data = frame.seq, frame.phase, frame.data
        if frame.payload and phase != Phase.PREPARE:
            raise ProtocolError("unexpected worker payload")
        if self.phase is None:
            if seq != 0 or phase != Phase.START or data:
                raise ProtocolError("missing worker handshake")
            self.phase = phase
            return Frame(seq, phase, (self.runner.capacity,))

        if phase not in (Phase.PREPARE, Phase.PROBE, Phase.DROP) and data:
            raise ProtocolError("unexpected command data")
        active = self.phase in (Phase.PROBE, Phase.PREPARE, Phase.RUN)
        if seq != self.seq + int(not active):
            raise ProtocolError("unexpected worker sequence")
        self.seq = seq
        reply: Words = ()
        payload = b""
        if not active and phase == Phase.CLEAR:
            self.states.clear()
        elif not active and phase in (Phase.TRAFFIC, Phase.MEMORY):
            if self.states:
                raise ProtocolError("unreleased worker state")
        elif not active and phase in (Phase.PROBE, Phase.DROP):
            if len(data) < _PAIR or min(data[:_PAIR]) <= 0:
                raise ProtocolError("invalid probe")
            if len(data) != _PAIR and (phase == Phase.DROP or self.complete is None):
                raise ProtocolError("unexpected state metadata")
            ref = (data[0], data[1])
            if phase == Phase.DROP:
                self.states.pop(ref, None)
            else:
                hit = ref in self.states
                if hit and self.complete is not None:
                    hit = self.complete(self.states[ref], data[_PAIR:])
                    if type(hit) is not bool:
                        raise ProtocolError("invalid state completeness result")
                self.pinned = ref if hit else None
                reply = (int(hit),)
        elif phase == Phase.PREPARE and (not active or self.phase == Phase.PROBE):
            # An incomplete entry still exists in the table until DROP. A
            # negative probe must be aborted before preparing any other work.
            if self.phase == Phase.PROBE and self.pinned is None:
                raise ProtocolError("state miss requires abort")
            reply = self._prepare(data, frame.payload)
        elif phase == Phase.ABORT and self.phase in (Phase.PREPARE, Phase.PROBE):
            self._reset()
        elif phase == Phase.RUN and self.phase == Phase.PREPARE and self.prepared:
            reply, payload = self._run(self.prepared)
        elif phase == Phase.COMMIT and self.phase == Phase.RUN and self.prepared:
            step = self.prepared
            key = (step.key, step.version)
            if step.access == Access.RELEASE:
                del self.states[key]
            elif step.access == Access.SAVE:
                if self.pending is None:
                    raise ProtocolError("missing state at commit")
                self.states[key] = self.pending
            self._reset()
        else:
            raise ProtocolError("invalid worker transition")
        self.phase = phase
        return Frame(seq, phase, reply, payload)

    def _reset(self) -> None:
        self.prepared = None
        self.pending = None
        self.slots = ()
        self.pinned = None

    def _prepare(self, data: Words, payload: bytes) -> Words:
        step, self.slots = RankStep.unpack(data, payload)
        key = (step.key, step.version)
        if step.access in (Access.READ, Access.RELEASE):
            if self.pinned != key or key not in self.states:
                raise ProtocolError("state was not pinned")
        elif self.pinned is not None or (
            step.access == Access.SAVE and key in self.states
        ):
            raise ProtocolError("invalid state reservation")
        if step.units > self.runner.capacity:
            return (0,)
        if self.admits is not None:
            decision = self.admits(step, self.states)
            if decision is Refusal.LIMIT:
                return Refusal.LIMIT.value
            if decision is False:
                return (0,)
            if decision is not True:
                raise ProtocolError("invalid PREPARE admission decision")
        actual = self.runner.prepare(step)
        if actual is None:
            return (0,)
        # Report the rows actually prepared. A reply echoing the command would
        # silently accept equally shaped, differently ordered collective inputs.
        if actual != step:
            raise ProtocolError("prepared inputs do not match rank plan")
        self.prepared = actual
        return (1, actual.units, *actual.rows)

    def _run(self, step: RankStep) -> tuple[Words, bytes]:
        value = self.states[self.pinned] if self.pinned is not None else None
        result = self.runner.run(step, self.slots, value)
        if (result.state is not None) != (step.access == Access.SAVE):
            raise ProtocolError("unexpected state change")
        self.pending = result.state
        if any(len(pair) != _PAIR for pair in result.rows):
            raise ProtocolError("malformed output row")
        if not self.output:
            if result.rows or result.feedback is not None:
                raise ProtocolError("only the output rank may return rows or feedback")
            return (), b""
        words, payload = pack_rows(result.rows, self.slots, step.width)
        feedback = result.feedback
        value_word = 0 if feedback is None else feedback
        return (int(feedback is not None), value_word, *words), payload


def worker_main(
    sock: socket.socket,
    replica: Replica,
    rank: int,
    rendezvous: str,
    timeout: float,
    factory: RunnerFactory | StagedLoad,
) -> None:
    backend = factory.backend if isinstance(factory, StagedLoad) else None
    if backend is not None:
        for phase in (Phase.DISCOVER, Phase.CONNECT):
            if Frame.decode(recv_frame(sock), replica, rank) != Frame(0, phase):
                raise ProtocolError("invalid placement handshake")
            if phase == Phase.DISCOVER:
                try:
                    words = backend.discover(replica, rank)
                except UnsupportedDeviceError:
                    words = DiscoveryFailure.DEVICE.value
                except UnsupportedArgumentError:
                    words = DiscoveryFailure.CONFIG.value
                reply = Frame(0, phase, words)
                send_frame(sock, reply.encode(replica, rank, reply=True))
                if words in (
                    DiscoveryFailure.DEVICE.value,
                    DiscoveryFailure.CONFIG.value,
                ):
                    # Keep the channel alive until the parent reads the reason.
                    # A rejected rank must never enter the communicator.
                    with suppress(EOFError, OSError):
                        recv_frame(sock)
                    return
    open_group = cpu_group if backend is None else backend.open
    loaded: Loaded | None = None
    with open_group(replica, rank, rendezvous, timeout) as group:
        if backend is not None:
            # CONNECT acknowledges a usable communicator, including its probe.
            send_frame(sock, Frame(0, Phase.CONNECT).encode(replica, rank, reply=True))
        output = rank == replica.output_rank
        if isinstance(factory, StagedLoad):
            loaded = factory.activate(sock, replica, rank, group)
            worker = Worker(
                loaded.runner,
                output=output,
                admits=loaded.admits,
                complete=loaded.complete,
            )
        else:
            worker = Worker(factory(replica, rank, group), output=output)
        while True:
            try:
                raw = recv_frame(sock)
            except EOFError:
                return
            command = Frame.decode(raw, replica, rank)
            try:
                reply = worker.accept(command)
            except Exception as exc:
                # Destroying the communicator can block while peers are still
                # alive. Report failure first, never sending exception text.
                if command.phase == Phase.RUN:
                    failure = (
                        RunFailure.MEMORY
                        if isinstance(exc, (DeviceBudgetError, MemoryError))
                        else RunFailure.EXECUTION
                    )
                    failed = Frame(command.seq, Phase.RUN, failure.value)
                    with suppress(OSError):
                        send_frame(sock, failed.encode(replica, rank, reply=True))
                # The parent may only see EOF. Leave the failing rank and phase
                # in the child traceback without printing model inputs.
                raise RuntimeError(
                    f"worker failed during {command.phase.name} on rank {rank} "
                    f"({type(exc).__name__})"
                ) from None
            if command.phase == Phase.MEMORY:
                if loaded is None or loaded.memory is None:
                    raise ProtocolError("worker has no memory reporter")
                stats = loaded.memory(worker.states)
                reply = Frame(reply.seq, reply.phase, stats.words())
            send_frame(sock, reply.encode(replica, rank, reply=True))
