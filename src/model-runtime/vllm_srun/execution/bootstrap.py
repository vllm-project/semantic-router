"""Two-phase loading for an opt-in group. No model imports on the host path."""

from __future__ import annotations

import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..distributed.topology import Replica
from ..supervision.group import recv_frame, send_frame
from .protocol import Frame, Phase, ProtocolError, RankStep, Words

if TYPE_CHECKING:
    from .worker import RankRunner

Admission = Callable[[RankStep, Mapping[tuple[int, int], object]], bool]


@dataclass(frozen=True)
class Loaded:
    runner: RankRunner
    receipt: Words
    admits: Admission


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
