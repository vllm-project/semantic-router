"""Internal tensor-parallel verification binding for the dense Muse text backbone.

The host owns only a checkpoint index, a frozen layout and CPU token IDs.
This does not implement the package's decision heads or public serving API.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any

import torch

from ....distributed.collectives import MAX_TAG
from ....distributed.topology import Replica
from ....execution.bootstrap import (
    Candidate,
    DeviceBudgetError,
    Loaded,
    RankMemory,
    StagedLoad,
)
from ....execution.coordinator import ReservationError, Work
from ....execution.multiproc import WorkerGroupExecutor
from ....execution.protocol import (
    FP32_BYTES,
    MAX_PAYLOAD,
    Access,
    RankStep,
    Refusal,
    Words,
)
from ....execution.steps import Step
from ....execution.worker import Completion
from ....plugins.execution import BatchInput
from ....registry.artifacts import sha256_json
from ..models.branch import Context
from ..models.branch_lora import Route
from ..models.muse_glimmer import MuseGlimmerBackbone
from .adapters import BranchAdapter
from .budget import StepMemory
from .devices import MemoryMonitor, NativeBackend, RankDevice
from .index import TensorIndex
from .layout import RankPlan, compile_layout
from .muse import build_muse, muse_layout
from .muse_memory import MuseWorkspace
from .muse_steps import MuseInput
from .weights import Receipt, allocate, expected_receipt, load_into


@dataclass(frozen=True)
class MuseQuestion:
    """Already tokenized by the caller. Equal prefixes may share this batch's KV."""

    prefix: tuple[int, ...]
    block: tuple[int, ...]
    adapter: str | None = None
    lane = "text"

    @property
    def ids(self) -> tuple[int, ...]:
        return self.prefix + self.block


def _identity(config: Mapping[str, Any], plan: RankPlan) -> Words:
    return tuple(bytes.fromhex(sha256_json({"config": config, "rank": plan.digest})))


def _receipt(report: Receipt) -> Words:
    # The loader may visit files in a different order from the destination plan.
    ordered = sorted(report.writes, key=lambda w: (w.target, w.offset))
    return tuple(
        bytes.fromhex(
            sha256_json(
                {
                    "rank": report.rank,
                    "digest": report.digest,
                    "writes": [asdict(w) for w in ordered],
                }
            )
        )
    )


@dataclass(frozen=True)
class MuseLimits:
    """Per-process budget. The supplied workspace is a floor, never a cap."""

    max_forward_tokens: int
    limit_bytes: int
    workspace_bytes: int
    max_batch_tokens: int | None = None
    startup_timeout: float = 60
    # Covers the entire step, including PREPARE, compute and COMMIT.
    step_timeout: float = 15

    def __post_init__(self) -> None:
        for size in (self.max_forward_tokens, self.limit_bytes, self.workspace_bytes):
            if type(size) is not int or size <= 0:
                raise ValueError("invalid worker limits")
        if self.max_forward_tokens > MuseInput.max_tokens:
            raise ValueError("forward budget exceeds Muse payload limit")
        if self.max_batch_tokens is not None and (
            type(self.max_batch_tokens) is not int
            or not self.max_forward_tokens <= self.max_batch_tokens < 1 << 63
        ):
            raise ValueError("invalid scheduler token budget")


@dataclass(frozen=True)
class _Local:
    config: Mapping[str, Any]
    plan: RankPlan
    limits: MuseLimits
    device: RankDevice
    workspace: MuseWorkspace

    def admits(
        self, step: RankStep, states: Mapping[tuple[int, int], object]
    ) -> bool | Refusal:
        data = MuseInput.from_bytes(step.payload)
        live = 0
        for state in states.values():
            if not isinstance(state, Context):
                raise ValueError("unexpected saved state")
            live += state.nbytes
        new = len(data.prefix) if step.access == Access.SAVE else 0
        # The coordinator may have replaced a cache read with a full replay.
        # DROP already removed the missed version on all ranks. Other live
        # state still competes with the pending allocation until COMMIT.
        monitor = self.device.monitor
        estimate = self.workspace.bytes_for(data)
        if monitor is not None:
            estimate = monitor.workspace_bytes(estimate)
        memory = StepMemory(
            live_bytes=live,
            new_bytes=new * self.workspace.kv_per_token,
            workspace_bytes=max(self.limits.workspace_bytes, estimate),
        )
        budget = self.plan.budget()
        required = budget.growth_bytes(memory)
        # A shortage caused only by other live state or current device pressure
        # must not turn into a permanent single-request size error.
        pinned = data.context_length * self.workspace.kv_per_token
        fixed = self.device.initialized + budget.resident_bytes + pinned
        if fixed + required > self.limits.limit_bytes:
            return Refusal.LIMIT
        available = (
            monitor.available(required) if monitor is not None else self.device.free()
        )
        return budget.fits_step(
            memory,
            free_bytes=available,
            initialized_bytes=self.device.initialized,
            limit_bytes=self.limits.limit_bytes,
        )

    def report(self, states: Mapping[tuple[int, int], object]) -> RankMemory:
        monitor = self.device.monitor
        if monitor is None:
            raise RuntimeError("rank memory reporting unavailable")
        return monitor.report(
            sum(s.nbytes for s in states.values() if isinstance(s, Context))
        )

    def load(self, index: TensorIndex) -> Loaded:
        weights = allocate(self.plan, self.device.device)
        receipt = load_into(weights, index, self.plan)
        route = Route()
        model = build_muse(self.config, self.plan, weights, self.device.tp, route)
        monitor = self.device.monitor
        if monitor is not None:
            monitor.loaded()
        runner = _Runner(
            model,
            self.limits,
            self.plan.rank == self.plan.output_rank,
            route,
            tuple(sorted({b.adapter for b in self.plan.branches})),
            monitor,
        )
        return Loaded(
            runner,
            _receipt(receipt),
            self.admits,
            self.report if monitor is not None else None,
        )


@dataclass(frozen=True)
class _Runner:
    model: MuseGlimmerBackbone
    limits: MuseLimits
    output: bool
    route: Route
    adapters: tuple[str, ...]
    monitor: MemoryMonitor | None

    @property
    def capacity(self) -> int:
        # A scheduler batch can require several smaller physical forwards.
        return self.limits.max_batch_tokens or self.limits.max_forward_tokens

    def prepare(self, step: RankStep) -> RankStep:
        data = MuseInput.from_bytes(step.payload)
        data.validate(self.model.embed_tokens.num_embeddings)
        if (
            step.operation != 1
            or max(data.routes, default=0) > len(self.adapters)
            or step.width != self.model.embed_tokens.embedding_dim
            or step.units != data.token_count
            or step.units + data.context_length > self.limits.max_forward_tokens
            or len(step.inputs) != len(data.blocks)
            or tuple(n for _, n in step.inputs) != tuple(map(len, data.blocks))
            or bool(data.context_length)
            != (step.access in (Access.READ, Access.RELEASE))
        ):
            raise ValueError("inconsistent packed Muse step")
        return step

    def run(self, step: RankStep, slots: Words, state: object | None) -> Completion:
        try:
            return self._forward(step, slots, state)
        except torch.OutOfMemoryError as exc:
            # The worker protocol is framework independent. A real allocator
            # failure after dispatch must fence the group just like a peak breach.
            raise DeviceBudgetError("native worker exhausted device memory") from exc

    def _forward(
        self, step: RankStep, slots: Words, state: object | None
    ) -> Completion:
        data = MuseInput.from_bytes(step.payload)
        if step.rows != slots:
            raise ValueError("inconsistent Muse readout slots")
        hidden, pending = data.forward(
            self.model,
            context=state,
            save=step.access == Access.SAVE,
            route=self.route,
            names=self.adapters,
        )
        if self.monitor is not None:
            self.monitor.completed(pending.nbytes if pending is not None else 0)
        rows: tuple[tuple[int, tuple[float, ...]], ...] = ()
        if self.output:
            rows = tuple(
                (slot, tuple(vector))
                for slot, vector in zip(slots, hidden.tolist(), strict=True)
            )
        # The planner only sees feedback after all ranks commit their own KV.
        version = step.version if self.output and pending is not None else None
        return Completion(rows, feedback=version, state=pending)


@dataclass(frozen=True)
class _Loader:
    config: Mapping[str, Any]
    plans: tuple[RankPlan, ...]
    limits: MuseLimits
    index: TensorIndex
    backend: NativeBackend

    def __call__(self, replica: Replica, rank: int, group: Any) -> Candidate:
        plan = self.plans[rank]
        if (rank, replica.size, replica.output_rank, self.index.digest) != (
            plan.rank,
            plan.size,
            plan.output_rank,
            plan.snapshot,
        ):
            raise ValueError("wrong replica or checkpoint")
        device = self.backend.bind(
            replica, rank, group, plan.budget().resident_bytes, self.limits.limit_bytes
        )
        limits = self.limits
        if device.total_bytes is not None:
            limits = replace(
                limits, limit_bytes=min(limits.limit_bytes, device.total_bytes)
            )
        local = _Local(
            self.config,
            plan,
            limits,
            device,
            MuseWorkspace.from_plan(self.config, plan),
        )
        # No prefix is live at load time. max_forward_tokens is a packing
        # ceiling, not an allocation of that many KV rows for every request.
        if not plan.budget().fits(
            StepMemory(workspace_bytes=limits.workspace_bytes),
            free_bytes=device.free(),
            initialized_bytes=device.initialized,
            limit_bytes=limits.limit_bytes,
        ):
            raise ValueError("insufficient rank budget")
        return Candidate(_identity(local.config, plan), partial(local.load, self.index))


def _plan(
    batch: BatchInput[MuseQuestion],
    *,
    size: int,
    width: int,
    limit: int,
    vocab: int,
    adapters: tuple[str, ...],
) -> Generator[Step[Work], int | None, None]:
    # Group by the actual tokens within this batch, never by a request label.
    groups: dict[tuple[int, ...], list[list[int]]] = {}
    used: dict[tuple[int, ...], int] = {}
    route_ids = {name: i for i, name in enumerate(adapters, 1)}
    routes = []
    for slot, item in enumerate(batch.items):
        # Decline bad inputs before the first dispatch, keeping the group live.
        if item.adapter is not None and item.adapter not in route_ids:
            raise ReservationError("unknown question adapter")
        routes.append(0 if item.adapter is None else route_ids[item.adapter])
        question = MuseInput(item.prefix, (item.block,))
        try:
            question.validate(vocab)
        except ValueError as exc:
            raise ReservationError(str(exc), exceeds_limit=True) from exc
        count = question.token_count
        if count > limit:
            raise ReservationError(
                "a single Muse question exceeds the forward budget", exceeds_limit=True
            )
        chunks = groups.setdefault(item.prefix, [[]])
        if (
            count + used.get(item.prefix, 0) > limit
            or len(chunks[-1]) == MuseInput.max_blocks
        ):
            chunks.append([])
            used[item.prefix] = 0
        chunks[-1].append(slot)
        used[item.prefix] = used.get(item.prefix, 0) + len(item.block)

    for key, (prefix, chunks) in enumerate(groups.items(), 1):
        version = 1
        for i, chunk in enumerate(chunks):
            slots = tuple(chunk)
            blocks = tuple(batch.items[s].block for s in slots)
            inputs = tuple((s, len(batch.items[s].block)) for s in slots)
            selected = tuple(routes[s] for s in slots)
            full = MuseInput(prefix, blocks, routes=selected if any(selected) else ())
            fresh = RankStep(
                1, inputs, full.token_count, payload=full.to_bytes(), width=width
            )
            fallback = None
            if len(chunks) == 1:
                step = fresh
            elif i == 0:
                step = RankStep(
                    1,
                    inputs,
                    full.token_count,
                    Access.SAVE,
                    key,
                    1,
                    fresh.payload,
                    width,
                )
            else:
                cached = MuseInput((), blocks, len(prefix), full.routes)
                access = Access.RELEASE if i == len(chunks) - 1 else Access.READ
                step = RankStep(
                    1,
                    inputs,
                    cached.token_count,
                    access,
                    key,
                    version,
                    cached.to_bytes(),
                    width,
                )
                if access == Access.READ:
                    # A later chunk still needs the prefix. Rebuild it once.
                    fresh = replace(
                        fresh, access=Access.SAVE, key=key, version=version + 1
                    )
                fallback = (fresh,) * size
            saved = yield Step(Work((step,) * size, fallback), slots)
            if saved is not None:
                expected = 1 if step.access == Access.SAVE else version + 1
                if step.access not in (Access.SAVE, Access.READ) or saved != expected:
                    raise ValueError("unexpected committed prefix version")
                version = saved


def muse_executor(
    config: Mapping[str, Any],
    index: TensorIndex,
    *,
    replica_id: int,
    size: int,
    output_rank: int,
    limits: MuseLimits,
    adapters: tuple[BranchAdapter, ...],
    backend: NativeBackend,
) -> WorkerGroupExecutor[MuseQuestion]:
    """Build an unstarted group without loading a full backbone in the host."""
    factors = {t for a in adapters for pair in a.factors.values() for t in pair}
    base = [t for t in index.tensors if t not in factors]
    sources = {tensor.key: tensor for tensor in base}
    if len(base) != len(sources):
        raise ValueError("ambiguous Muse checkpoint keys")
    layout = muse_layout(config, sources, adapters)
    if any(len(f"{b.projection}.lora.{b.adapter}") > MAX_TAG for b in layout.branches):
        raise ValueError("adapter collective tag exceeds the transport limit")
    plan = compile_layout(layout, index, size, output_rank)
    if any(w.dtype != torch.float32 for p in plan.ranks for w in p.weights):
        raise ValueError("the Muse verifier requires FP32 weights")
    width = int(config["hidden_size"])
    rows = MAX_PAYLOAD // (width * FP32_BYTES)
    if not rows:
        raise ValueError("one readout exceeds the host payload budget")
    load = StagedLoad(
        _Loader(config, plan.ranks, limits, index, backend),
        tuple(_identity(config, rank) for rank in plan.ranks),
        tuple(_receipt(expected_receipt(rank)) for rank in plan.ranks),
        "float32",
        rows,
        backend.placement,
    )
    return WorkerGroupExecutor(
        partial(
            _plan,
            size=size,
            width=width,
            limit=limits.max_forward_tokens,
            vocab=int(config["vocab_size"]),
            adapters=tuple(sorted(a.name for a in adapters)),
        ),
        load,
        replica_id=replica_id,
        size=size,
        output_rank=output_rank,
        startup_timeout=limits.startup_timeout,
        step_timeout=limits.step_timeout,
    )
