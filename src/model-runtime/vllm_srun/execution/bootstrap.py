"""Two-phase loading for an opt-in group. No model imports on the host path."""

from __future__ import annotations

import socket
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import astuple, dataclass
from typing import TYPE_CHECKING, Any, Protocol

from ..distributed.topology import Replica
from ..supervision.group import recv_frame, send_frame
from .protocol import Frame, Phase, ProtocolError, RankStep, Refusal, Words

if TYPE_CHECKING:
    from .worker import RankRunner

# False means temporary pressure. Only a fixed limit may rule out a step
# even if the replica is otherwise idle.
Admission = Callable[[RankStep, Mapping[tuple[int, int], object]], bool | Refusal]


class DeviceBudgetError(RuntimeError):
    """An allocation failure or a peak-limit breach must fence the replica."""


class DeviceGroup(Protocol):
    @property
    def accelerator(self) -> str: ...

    @property
    def devices(self) -> tuple[int, ...]: ...

    def discover(self, replica: Replica, rank: int) -> Words: ...

    def open(
        self, replica: Replica, rank: int, rendezvous: str, timeout: float
    ) -> AbstractContextManager[Any]: ...


@dataclass(frozen=True)
class RankMemory:
    """Worker-side allocator peaks and the most recent live state, in bytes."""

    rank: int
    device: int
    weight_bytes: int
    initialized_bytes: int
    loaded_bytes: int
    peak_allocated: int
    peak_reserved: int
    peak_kv_bytes: int
    live_kv_bytes: int

    def words(self) -> Words:
        return astuple(self)

    @classmethod
    def parse(cls, data: Words, rank: int, device: int) -> RankMemory:
        if (
            len(data) != len(cls.__annotations__)
            or min(data) < 0
            or data[:2] != (rank, device)
        ):
            raise ProtocolError("invalid worker memory report")
        report = cls(*data)
        if not (
            report.weight_bytes
            <= report.loaded_bytes
            <= report.peak_allocated
            <= report.peak_reserved
            and report.live_kv_bytes <= report.peak_kv_bytes
        ):
            raise ProtocolError("inconsistent worker memory peaks")
        return report


@dataclass(frozen=True)
class Loaded:
    runner: RankRunner
    receipt: Words
    admits: Admission
    memory: Callable[[Mapping[tuple[int, int], object]], RankMemory] | None = None
    complete: Callable[[object, Words], bool] | None = None


@dataclass(frozen=True)
class Candidate:
    identity: Words
    load: Callable[[], Loaded]


@dataclass(frozen=True)
class StagedLoad:
    """Trusted bootstrap metadata only. The loader runs inside each worker."""

    inspect_rank: Callable[[Replica, int, Any], Candidate]
    identities: tuple[Words, ...]
    receipts: tuple[Words, ...]
    precision: str
    max_batch_rows: int
    backend: DeviceGroup | None = None

    def activate(
        self, sock: socket.socket, replica: Replica, rank: int, group: Any
    ) -> Loaded:
        def expect(phase: Phase) -> None:
            command = Frame.decode(recv_frame(sock), replica, rank)
            if command != Frame(0, phase):
                raise ProtocolError("invalid model loading sequence")

        def reply(phase: Phase, report: Words) -> None:
            frame = Frame(0, phase, report)
            send_frame(sock, frame.encode(replica, rank, reply=True))

        expect(Phase.INSPECT)
        local = self.inspect_rank(replica, rank, group)
        reply(Phase.INSPECT, local.identity)
        # The parent sends LOAD only after every rank's preflight agrees.
        expect(Phase.LOAD)
        loaded = local.load()
        reply(Phase.LOAD, loaded.receipt)
        return loaded
