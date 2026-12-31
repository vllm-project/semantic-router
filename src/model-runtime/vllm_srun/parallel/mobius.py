"""Internal binding for one complete, unquantized Muse text replica.

Only the host owns the tokenizer and answer planner. Each spawned worker
receives a frozen checkpoint description and builds its own native shard.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial

import torch

from ..engines.native.parallel.devices import NativeBackend
from ..engines.native.parallel.muse_checkpoint import plan_muse
from ..engines.native.parallel.muse_forward import MuseForward, MuseState
from ..engines.native.parallel.muse_staging import MuseShard, stage_muse
from ..engines.native.parallel.npu import NPUBackend
from ..execution.bootstrap import DeviceBudgetError, Loaded
from ..execution.multiproc import WorkerGroup
from ..execution.payload import Rows, RowValue
from ..execution.protocol import (
    MAX_ROWS,
    Access,
    ProtocolError,
    RankStep,
    Refusal,
    Words,
)
from ..execution.worker import Completion
from ..families.mobius import tp_codec, tp_readout, tp_steps, tp_weights
from ..families.mobius.family import MAX_POSITIONS, MobiusItem
from ..families.mobius.runner import Read
from ..plugins.base import VerifiedPackage
from ..plugins.binding import ExecutionReport, GroupBinding, GroupVerifier


@dataclass(frozen=True)
class _Runner:
    package: tp_weights.TextPackage
    engine: MuseForward
    heads: tp_weights.Readouts | None
    capacity: int

    def complete(self, value: object, probe: Words) -> bool:
        return (
            isinstance(value, MuseState)
            and bool(probe)
            and tuple(value.digest) == probe
            and self.engine.complete(value)
        )

    def admits(
        self, step: RankStep, states: Mapping[tuple[int, int], object]
    ) -> bool | Refusal:
        if tp_codec.is_fresh_group(step):
            parts = tp_codec.unpack_group(step, self.package)
            if step.units > self.capacity:
                return Refusal.LIMIT
            return self.engine.admits_fresh(
                tuple(part.batch() for part in parts),
                states,
                sum(part.readout_bytes for part in parts),
            )
        data = tp_codec.unpack(step, self.package)
        if data.context_length + step.units > self.capacity:
            return Refusal.LIMIT
        return self.engine.admits(
            data.batch(),
            data.context_length,
            step.access == Access.SAVE,
            states,
            readout_bytes=data.readout_bytes if self.heads is not None else 0,
        )

    def prepare(self, step: RankStep) -> RankStep:
        # Admission already decoded and checked the complete bounded payload.
        return step

    @torch.inference_mode()
    def run(self, step: RankStep, slots: Words, state: object | None) -> Completion:
        try:
            return self._execute(step, slots, state)
        except torch.OutOfMemoryError as exc:
            raise DeviceBudgetError("Muse worker exhausted device memory") from exc

    def _execute(
        self, step: RankStep, slots: Words, state: object | None
    ) -> Completion:
        if step.rows != slots:
            raise ProtocolError("unexpected text readout slots")
        if tp_codec.is_fresh_group(step):
            if state is not None:
                raise ProtocolError("unexpected cached state for fresh MOBIUS group")
            return self._fresh(step)
        data = tp_codec.unpack(step, self.package)
        if state is not None and (
            not isinstance(state, MuseState) or state.digest != data.state_digest
        ):
            raise ProtocolError("incompatible text state")
        reads, pending = self.engine.forward(
            data.batch(), data.context_length, state, step.access == Access.SAVE
        )
        if pending is not None:
            pending = replace(pending, digest=data.state_digest)
        rows: Rows = ()
        feedback = None
        if self.heads is not None:
            rows = tp_readout.read_rows(
                data, self.package, self.heads, reads.blocks, reads.states[0]
            )
            if pending is not None:
                feedback = step.version
        # Synchronize every device, including the output member's FP32 heads,
        # before any worker may acknowledge RUN.
        self.engine.completed(pending)
        return Completion(rows, feedback=feedback, state=pending)

    def _fresh(self, step: RankStep) -> Completion:
        parts = tp_codec.unpack_group(step, self.package)
        reads = self.engine.forward_fresh(tuple(part.batch() for part in parts))
        rows: list[tuple[int, RowValue]] = []
        if self.heads is not None:
            at = 0
            for part, hidden in zip(parts, reads.states, strict=True):
                end = at + len(part.blocks)
                rows.extend(
                    tp_readout.read_rows(
                        replace(part, width=step.width),
                        self.package,
                        self.heads,
                        reads.blocks[at:end],
                        hidden,
                    )
                )
                at = end
        self.engine.completed(None)
        return Completion(tuple(rows))


@dataclass(frozen=True)
class _Bind:
    package: tp_weights.TextPackage
    limits: tuple[int, ...]
    reserve: int
    tokens: int

    def __call__(self, shard: MuseShard, receipt: Words) -> Loaded:
        heads = shard.readouts
        if heads is not None and not isinstance(heads, tp_weights.Readouts):
            raise TypeError("unexpected text heads")
        if (shard.plan.rank == shard.plan.output_rank) != (heads is not None):
            raise ValueError("text head ownership mismatch")
        engine = MuseForward(shard, self.limits[shard.plan.rank], self.reserve)
        runner = _Runner(self.package, engine, heads, self.tokens)
        return Loaded(runner, receipt, runner.admits, engine.memory, runner.complete)


class TextExecutor(WorkerGroup[MobiusItem, Read]):
    """Keep lifecycle and dispatch in the common owner, decode only on the host."""

    def __init__(
        self,
        frontend: tp_steps.TextFrontend,
        package: tp_weights.TextPackage,
        backend: NativeBackend,
        *,
        limits: tuple[int, ...],
        output_rank: int,
        reserve_bytes: int,
        max_forward_tokens: int,
        replica_id: int,
        startup_timeout: float,
        step_timeout: float,
    ) -> None:
        self.frontend = frontend
        size = len(limits)
        # Preserve native BF16 projection width before selecting local KV heads.
        # Even FP32 partials can round differently from one full dot. Keep
        # the inner dimension intact on CPU and two-device Ascend replicas.
        channels = isinstance(backend, NPUBackend) and backend.preserve_inner_product(
            size
        )
        checkpoint = plan_muse(
            package,
            size,
            output_rank,
            full_kv=True,
            gather_rows=backend.placement is None or channels,
        )
        load = stage_muse(
            checkpoint,
            backend,
            limits=limits,
            reserve_bytes=reserve_bytes,
            bind_runner=_Bind(package, limits, reserve_bytes, max_forward_tokens),
            max_batch_rows=MAX_ROWS,
        )
        super().__init__(
            partial(tp_steps.plan, frontend, size, pack_fresh=channels),
            load,
            replica_id=replica_id,
            size=size,
            output_rank=output_rank,
            startup_timeout=startup_timeout,
            step_timeout=step_timeout,
        )

    def decode(self, items: list[MobiusItem], rows: list[RowValue]) -> list[Read]:
        return tp_steps.decode(self.frontend, items, rows)


def text_binding(
    verified: VerifiedPackage,
    backend: NativeBackend,
    *,
    limits: tuple[int, ...],
    output_rank: int,
    verify: GroupVerifier,
    max_forward_tokens: int = 32768,
    reserve_bytes: int = 1 << 30,
    replica_id: int = 0,
    startup_timeout: float = 480,
    step_timeout: float = 90,
) -> GroupBinding[MobiusItem, Read]:
    """Build an unstarted binding for the runtime's existing group entry point."""
    if (
        type(max_forward_tokens) is not int
        or not 0 < max_forward_tokens <= MAX_POSITIONS
    ):
        raise ValueError("invalid text forward capacity")
    package = tp_weights.describe(verified)
    frontend = tp_steps.frontend(verified, package, max_forward_tokens)
    executor = TextExecutor(
        frontend,
        package,
        backend,
        limits=limits,
        output_rank=output_rank,
        reserve_bytes=reserve_bytes,
        max_forward_tokens=max_forward_tokens,
        replica_id=replica_id,
        startup_timeout=startup_timeout,
        step_timeout=step_timeout,
    )
    group = backend.placement
    name = group.accelerator if group else "cpu"
    label = name if group is None else name + ":" + ",".join(map(str, group.devices))
    report = ExecutionReport("native", name, label, False, "bfloat16", False)
    return GroupBinding(frontend, frontend, executor, report, verify)
