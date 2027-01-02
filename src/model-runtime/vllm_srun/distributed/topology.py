"""An incarnation of a replica, independent of devices or tensor layout."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field

MAX_WORKERS = 64


@dataclass(frozen=True, slots=True)
class Replica:
    replica_id: int
    size: int
    output_rank: int
    epoch: int = field(default_factory=lambda: secrets.randbits(63), init=False)

    def __post_init__(self) -> None:
        if (
            type(self.replica_id) is not int
            or not 0 <= self.replica_id < 1 << 63
            or type(self.size) is not int
            or not 0 < self.size <= MAX_WORKERS
            or type(self.output_rank) is not int
            or not 0 <= self.output_rank < self.size
        ):
            raise ValueError("invalid replica membership")
