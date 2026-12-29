"""Two-phase admission and local binding for a complete Muse checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from ....distributed.topology import Replica
from ....execution.bootstrap import Candidate, DeviceBudgetError, Loaded, StagedLoad
from ....execution.protocol import Words
from ....registry.artifacts import sha256_json
from ..models.branch_lora import Route
from ..models.muse_glimmer import MuseGlimmerBackbone
from .devices import NativeBackend, RankDevice
from .layout import RankPlan
from .muse import load_muse
from .muse_checkpoint import MuseCheckpoint, load_budget
from .weights import expected_receipt, receipt_digest


@dataclass(frozen=True)
class MuseShard:
    """A worker's bound parameters. No device tensors cross the control channel."""

    plan: RankPlan
    device: RankDevice
    model: MuseGlimmerBackbone
    route: Route
    readouts: object | None


BindRunner = Callable[[MuseShard, Words], Loaded]


@dataclass(frozen=True)
class _Inspect:
    checkpoint: MuseCheckpoint
    backend: NativeBackend
    limits: tuple[int, ...]
    reserve_bytes: int
    bind_runner: BindRunner

    def identity(self, rank: RankPlan) -> Words:
        digest = sha256_json(
            {
                "package": self.checkpoint.source.digest,
                "plan": rank.digest,
                "limit": self.limits[rank.rank],
                "reserve": self.reserve_bytes,
            }
        )
        return tuple(bytes.fromhex(digest))

    def __call__(self, replica: Replica, rank: int, group: Any) -> Candidate:
        checkpoint = self.checkpoint
        plan = checkpoint.plan.for_rank(rank)
        if (plan.rank, plan.size, plan.output_rank, plan.snapshot) != (
            rank,
            replica.size,
            replica.output_rank,
            checkpoint.index.digest,
        ):
            raise ValueError("wrong Muse replica or snapshot")
        checkpoint.validate()
        checkpoint.index.revalidate()
        limit = self.limits[rank]
        budget = load_budget(plan, self.reserve_bytes)
        device = self.backend.bind(
            replica, rank, group, plan.budget().resident_bytes, limit
        )
        if not budget.fits(
            free_bytes=device.free(),
            limit_bytes=min(limit, device.total_bytes or limit),
            initialized_bytes=device.initialized,
        ):
            raise DeviceBudgetError(f"insufficient loading budget on rank {rank}")
        return Candidate(self.identity(plan), partial(self.load, plan, device))

    def load(self, plan: RankPlan, device: RankDevice) -> Loaded:
        source = self.checkpoint.source
        bound = load_muse(
            source.config, self.checkpoint.index, plan, device.device, device.tp
        )
        readouts = None
        if plan.rank == plan.output_rank:
            readouts = source.bind_heads(bound.outputs, device.device)
        elif bound.outputs:
            raise ValueError("unexpected readout storage on a non-output rank")
        if device.monitor is not None:
            device.monitor.loaded()
        if self.reserve_bytes:
            # Rounding and fragmentation can consume the margin approved by
            # INSPECT. Remeasure after all members' local targets are bound.
            room = (
                device.monitor.available(self.reserve_bytes)
                if device.monitor is not None
                else device.free()
            )
            if room < self.reserve_bytes:
                raise DeviceBudgetError("insufficient headroom after Muse loading")
        shard = MuseShard(plan, device, bound.model, bound.route, readouts)
        return self.bind_runner(shard, receipt_digest(bound.receipt))


def stage_muse(
    checkpoint: MuseCheckpoint,
    backend: NativeBackend,
    *,
    limits: tuple[int, ...],
    reserve_bytes: int,
    bind_runner: BindRunner,
    max_batch_rows: int,
) -> StagedLoad:
    """No worker may start LOAD until the entire replica passes INSPECT."""
    checkpoint.validate()
    checkpoint.plan.validate()
    ranks = checkpoint.plan.ranks
    if len(limits) != len(ranks) or any(type(n) is not int or n <= 0 for n in limits):
        raise ValueError("expected one positive byte limit per rank")
    if type(max_batch_rows) is not int or max_batch_rows <= 0:
        raise ValueError("invalid batch row limit")
    inspect = _Inspect(checkpoint, backend, limits, reserve_bytes, bind_runner)
    for rank, limit in zip(ranks, limits, strict=True):
        # Fail impossible placements before starting any workers. Group overhead
        # and current driver pressure are checked again on the actual device.
        if load_budget(rank, reserve_bytes).peak_bytes() > limit:
            raise DeviceBudgetError(f"insufficient loading budget on rank {rank.rank}")
    return StagedLoad(
        inspect,
        tuple(inspect.identity(r) for r in ranks),
        tuple(receipt_digest(expected_receipt(r)) for r in ranks),
        "bfloat16",
        max_batch_rows,
        backend.placement,
    )
