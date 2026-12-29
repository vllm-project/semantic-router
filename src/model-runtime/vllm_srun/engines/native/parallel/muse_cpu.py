"""Internal CPU verification binding for the dense Muse text backbone.

The host owns only a checkpoint index, a frozen layout and CPU token IDs.
This does not implement the package's decision heads or public serving API.
"""

from __future__ import annotations

import os
from collections.abc import Generator, Mapping
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any

import torch

from ....distributed.gloo import GlooTPGroup
from ....distributed.topology import Replica
from ....execution.bootstrap import Candidate, Loaded, StagedLoad
from ....execution.coordinator import ReservationError, Work
from ....execution.multiproc import WorkerGroupExecutor
from ....execution.protocol import (
    FP32_BYTES,
    MAX_PAYLOAD,
    Access,
    RankStep,
    Words,
)
from ....execution.steps import Step
from ....execution.worker import Completion
from ....plugins.execution import BatchInput
from ....registry.artifacts import sha256_json
from ..models.branch import Context
from ..models.muse_glimmer import MuseGlimmerBackbone
from .budget import StepMemory, kv_bytes
from .index import TensorIndex
from .layout import RankPlan, compile_layout
from .muse import build_muse, muse_layout
from .muse_steps import MuseInput
from .weights import Receipt, allocate, expected_receipt, load_into


@dataclass(frozen=True)
class MuseQuestion:
    """Already tokenized by the caller. Equal prefixes may share this batch's KV."""

    prefix: tuple[int, ...]
    block: tuple[int, ...]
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
class CPULimits:
    """Explicit per-process test budget. Workspace is supplied by the caller."""

    max_forward_tokens: int
    limit_bytes: int
    workspace_bytes: int
    max_batch_tokens: int | None = None

    def __post_init__(self) -> None:
        for size in (self.max_forward_tokens, self.limit_bytes, self.workspace_bytes):
            if type(size) is not int or size <= 0:
                raise ValueError("invalid CPU worker limits")
        if self.max_forward_tokens > MuseInput.max_tokens:
            raise ValueError("forward budget exceeds Muse payload limit")
        if self.max_batch_tokens is not None and (
            type(self.max_batch_tokens) is not int
            or not self.max_forward_tokens <= self.max_batch_tokens < 1 << 63
        ):
            raise ValueError("invalid scheduler token budget")


def _free() -> int:
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


@dataclass(frozen=True)
class _Local:
    config: Mapping[str, Any]
    plan: RankPlan
    limits: CPULimits

    def memory(self, live: int, new: int) -> StepMemory:
        heads = self.plan.heads
        if heads is None:
            raise ValueError("missing local heads")
        per_token = kv_bytes(
            layers=self.config["num_hidden_layers"],
            tokens=1,
            kv_heads=heads.kv_count,
            head_dim=heads.head_dim,
            element_bytes=FP32_BYTES,
        )
        return StepMemory(
            live_bytes=live * per_token,
            new_bytes=new * per_token,
            workspace_bytes=self.limits.workspace_bytes,
        )

    def admits(self, step: RankStep, states: Mapping[tuple[int, int], object]) -> bool:
        data = MuseInput.from_bytes(step.payload)
        live = 0
        for state in states.values():
            if not isinstance(state, Context):
                raise ValueError("unexpected saved state")
            live += state.tokens
        new = len(data.prefix) if step.access == Access.SAVE else 0
        return self.plan.budget().fits_step(
            self.memory(live, new),
            free_bytes=_free(),
            limit_bytes=self.limits.limit_bytes,
        )

    def load(self, index: TensorIndex, group: GlooTPGroup) -> Loaded:
        weights = allocate(self.plan, torch.device("cpu"))
        receipt = load_into(weights, index, self.plan)
        model = build_muse(self.config, self.plan, weights, group)
        runner = _Runner(
            model,
            self.limits,
            self.plan.rank == self.plan.output_rank,
        )
        return Loaded(runner, _receipt(receipt), self.admits)


@dataclass(frozen=True)
class _Runner:
    model: MuseGlimmerBackbone
    limits: CPULimits
    output: bool

    @property
    def capacity(self) -> int:
        # A scheduler batch can require several smaller physical forwards.
        return self.limits.max_batch_tokens or self.limits.max_forward_tokens

    def prepare(self, step: RankStep) -> RankStep:
        data = MuseInput.from_bytes(step.payload)
        data.validate(self.model.embed_tokens.num_embeddings)
        if (
            step.operation != 1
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
        data = MuseInput.from_bytes(step.payload)
        if step.rows != slots:
            raise ValueError("inconsistent Muse readout slots")
        hidden, pending = data.forward(
            self.model, context=state, save=step.access == Access.SAVE
        )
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
    ranks: tuple[_Local, ...]
    index: TensorIndex

    def __call__(self, replica: Replica, rank: int, group: Any) -> Candidate:
        local = self.ranks[rank]
        plan = local.plan
        if (rank, replica.size, replica.output_rank, self.index.digest) != (
            plan.rank,
            plan.size,
            plan.output_rank,
            plan.snapshot,
        ):
            raise ValueError("wrong replica or checkpoint")
        tp = GlooTPGroup(replica, rank, group)
        limits = local.limits
        if not plan.budget().fits(
            local.memory(0, limits.max_forward_tokens),
            free_bytes=_free(),
            limit_bytes=limits.limit_bytes,
        ):
            raise ValueError("insufficient CPU rank budget")
        return Candidate(
            _identity(local.config, plan), partial(local.load, self.index, tp)
        )


def _plan(
    batch: BatchInput[MuseQuestion], *, size: int, width: int, limit: int, vocab: int
) -> Generator[Step[Work], int | None, None]:
    # Group by the actual tokens within this batch, never by a request label.
    groups: dict[tuple[int, ...], list[list[int]]] = {}
    used: dict[tuple[int, ...], int] = {}
    for slot, item in enumerate(batch.items):
        # Decline bad inputs before the first dispatch, keeping the group live.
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
            full = MuseInput(prefix, blocks)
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
                cached = MuseInput((), blocks, len(prefix))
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


def cpu_muse_executor(
    config: Mapping[str, Any],
    index: TensorIndex,
    *,
    replica_id: int,
    size: int,
    output_rank: int,
    limits: CPULimits,
) -> WorkerGroupExecutor[MuseQuestion]:
    """Build an unstarted CPU group without loading a full backbone in the host."""
    sources = {tensor.key: tensor for tensor in index.tensors}
    layout = muse_layout(config, sources)
    plan = compile_layout(layout, index, size, output_rank)
    if any(w.dtype != torch.float32 for p in plan.ranks for w in p.weights):
        raise ValueError("the CPU Muse verifier requires FP32 weights")
    width = int(config["hidden_size"])
    rows = MAX_PAYLOAD // (width * FP32_BYTES)
    if not rows:
        raise ValueError("one readout exceeds the CPU payload budget")
    ranks = tuple(_Local(config, rank, limits) for rank in plan.ranks)
    load = StagedLoad(
        _Loader(ranks, index),
        tuple(_identity(config, rank) for rank in plan.ranks),
        tuple(_receipt(expected_receipt(rank)) for rank in plan.ranks),
        "float32",
        rows,
    )
    return WorkerGroupExecutor(
        partial(
            _plan,
            size=size,
            width=width,
            limit=limits.max_forward_tokens,
            vocab=int(config["vocab_size"]),
        ),
        load,
        replica_id=replica_id,
        size=size,
        output_rank=output_rank,
    )
