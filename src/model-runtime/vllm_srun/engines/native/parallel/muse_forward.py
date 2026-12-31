"""One rank of a mixed-precision, Muse branch forward."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from itertools import chain

import torch

from ....distributed.channel_gather import ChannelProjection
from ....execution.bootstrap import RankMemory
from ....execution.protocol import FP32_BYTES, Refusal
from ....plugins.base import BranchBatch, BranchReads
from ..models.branch import Branches, Context
from ..models.muse_glimmer import Attention, Layer, SDPAHeadTiles
from .budget import StepMemory, kv_bytes
from .linear import (
    ChannelGroup,
    GatheredColumnLinear,
    RowParallelLinear,
    supports_wide_mm,
)
from .muse_checkpoint import load_budget
from .muse_memory import MuseWorkspace
from .muse_staging import MuseShard
from .muse_steps import MuseInput


@dataclass(frozen=True)
class MuseState:
    """The output rank's pointer rows are part of the same commit as its KV."""

    context: Context
    length: int
    positions: tuple[int, ...]
    fork: tuple[str, int] | None
    digest: bytes = b""


@dataclass(frozen=True)
class _Packed:
    data: MuseInput
    offsets: list[tuple[int, ...]]
    positions: tuple[int, ...]
    fork: tuple[str, int] | None


def _allow_packed(window: int | None, state: int, blocks: list[int]) -> bool:
    # Some CUDA flash versions align a rectangular local window to the
    # beginning of the keys, others to the end. Above the window use the
    # explicit segment masks already accounted for by MuseWorkspace.
    return window is None or state + max(blocks, default=0) <= window


class MuseForward:
    """Local branch execution. The coordinator owns versions and replay."""

    def __init__(
        self,
        shard: MuseShard,
        limit_bytes: int,
        reserve_bytes: int,
        workspace_bytes: int = 0,
    ) -> None:
        self.shard = shard
        self.output = shard.plan.rank == shard.plan.output_rank
        self.names = tuple(sorted({b.adapter for b in shard.plan.branches}))
        self.routes = {name: i for i, name in enumerate(self.names, 1)}
        self.budget = load_budget(shard.plan, reserve_bytes)
        self.limit = min(limit_bytes, shard.device.total_bytes or limit_bytes)
        self.floor = workspace_bytes
        self._admitted_live = 0
        model = shard.model
        self.workspace = MuseWorkspace.from_plan(model.config, shard.plan)
        if self.workspace.gather_width and shard.device.device.type == "npu":
            self.workspace = replace(self.workspace, channel_exchange=True)
        self.dtype = model.embed_tokens.weight.dtype
        if (
            shard.device.device.type == "npu"
            and self.workspace.kv_heads == 1
            and self.workspace.heads > 1
        ):
            # Keep a single score tensor within a signed 32-bit element
            # count where possible. Bind the same policy to PREPARE and RUN.
            tiles = SDPAHeadTiles(
                (1 << 31) - 1,
                block_copies=shard.plan.size if self.workspace.gather_width else 1,
            )
            for layer in model.layers:
                attn = layer.self_attn
                if (
                    not isinstance(attn, Attention)
                    or attn.kv_heads != 1
                    or attn.heads != self.workspace.heads
                ):
                    raise ValueError("attention heads disagree with the rank plan")
                attn.head_tiles = tiles
            self.workspace = replace(self.workspace, head_tiles=tiles)
        self.cast_rows = False
        if self.dtype == torch.bfloat16 and not self.workspace.gather_width:
            native = supports_wide_mm(shard.device.device)
            self.cast_rows = not native
            for layer in model.modules():
                if isinstance(layer, RowParallelLinear):
                    layer.fp32_sum = True
                    layer.wide_mm = native
        self.kv_bytes = kv_bytes(
            layers=len(model.layers),
            tokens=1,
            kv_heads=self.workspace.kv_heads,
            head_dim=model.head_dim,
            element_bytes=self.dtype.itemsize,
        )

    def _channels(self, tokens: int) -> Iterator[ChannelProjection]:
        for layer in self.shard.model.layers:
            if not isinstance(layer, Layer):
                raise RuntimeError("unexpected Muse layer")
            for projection in (layer.self_attn.o_proj, layer.mlp.down_proj):
                if not isinstance(projection, GatheredColumnLinear):
                    raise RuntimeError("unexpected Muse channel projection")
                yield projection.operation(tokens)

    def _exchange(self, tokens: int) -> AbstractContextManager[None]:
        if not self.workspace.channel_exchange:
            return nullcontext()
        group = self.shard.device.tp
        if not isinstance(group, ChannelGroup):
            raise RuntimeError("missing channel exchange backend")
        return group.planned_channels(self._channels(tokens))

    def _pack(self, batch: BranchBatch, kept: int, save: bool) -> _Packed:
        count = len(batch.blocks)
        if (
            len(batch.states) != 1
            or any(batch.media or ())
            or not 0 < count <= MuseInput.max_blocks
            or batch.owners != [0] * count
            or (batch.state_reads is not None and len(batch.state_reads) != 1)
            or (batch.forks is not None and len(batch.forks) != 1)
            or (batch.adapters is not None and len(batch.adapters) != count)
            or (batch.readouts is not None and len(batch.readouts) != count)
            or (kept and save)
        ):
            raise ValueError("invalid Muse branch batch")
        positions = (batch.state_reads[0] if batch.state_reads else None) or ()
        fork = batch.forks[0] if batch.forks else None
        adapters = batch.adapters or [None] * count
        if fork is not None and (
            fork[0] not in self.routes
            or not 0 <= fork[1] < len(self.shard.model.layers)
            or any(name != fork[0] for name in adapters)
        ):
            raise ValueError("invalid Muse state fork")
        if any(name is not None and name not in self.routes for name in adapters):
            raise ValueError("unknown Muse adapter")
        routes = tuple(
            self.routes[name] if name is not None else 0 for name in adapters
        )
        data = MuseInput(
            tuple(batch.states[0]),
            tuple(map(tuple, batch.blocks)),
            kept,
            routes if any(routes) else (),
        )
        # Sibling blocks all start at the same position. Limit each branch,
        # independently of the transport's bound on their aggregate size.
        length = len(data.prefix) + kept
        offsets = batch.readouts or [(0,)] * count
        vocab = self.shard.model.embed_tokens.num_embeddings
        if (
            kept < 0
            or bool(data.prefix) == bool(kept)
            or any(not 0 <= p < length for p in positions)
            or any(
                not block
                or length + len(block) > MuseInput.max_tokens
                or not read
                or any(not 0 <= offset < len(block) for offset in read)
                for block, read in zip(data.blocks, offsets, strict=True)
            )
            or any(not 0 <= token < vocab for token in chain(data.prefix, *data.blocks))
        ):
            raise ValueError("invalid Muse token or readout position")
        return _Packed(data, offsets, positions, fork)

    def complete(self, state: object) -> bool:
        """Probe before pinning. Missing readouts require replay on every rank."""
        if not isinstance(state, MuseState) or not isinstance(state.context, Context):
            return False
        context = state.context
        shape = (
            len(self.shard.model.layers),
            state.length,
            self.workspace.kv_heads,
            self.workspace.dim,
        )

        def matches(value: object, expected: tuple[int, ...]) -> bool:
            return (
                isinstance(value, torch.Tensor)
                and value.device == self.shard.device.device
                and value.shape == expected
                and value.dtype == self.dtype
            )

        if (
            context.start != state.length
            or not matches(context.keys, shape)
            or not matches(context.values, shape)
        ):
            return False
        if self.output and state.positions:
            return matches(context.reads, (len(state.positions), self.workspace.hidden))
        return context.reads is None

    def _retained(self, length: int, positions: int) -> int:
        reads = positions * self.workspace.hidden * self.dtype.itemsize
        return length * self.kv_bytes + (reads if self.output else 0)

    @staticmethod
    def _live(states: Mapping[tuple[int, int], object]) -> int:
        total = 0
        for state in states.values():
            if not isinstance(state, MuseState):
                raise ValueError("invalid Muse worker state")
            total += state.context.nbytes
        return total

    def admits(
        self,
        batch: BranchBatch,
        kept: int,
        save: bool,
        states: Mapping[tuple[int, int], object],
        readout_bytes: int = 0,
    ) -> bool | Refusal:
        packed = self._pack(batch, kept, save)
        data = packed.data
        needed = self._retained(len(data.prefix) + kept, len(packed.positions))
        # The eager attention and routed FP32 products use the same worst-case
        # workspace as the verifier. Only persistent state uses the actual dtype.
        estimate = self.workspace.bytes_for(data)
        if self.cast_rows:
            estimate += self.workspace.row_cast_bytes(data.token_count)
        rows = sum(map(len, packed.offsets))
        if self.output:
            if not kept:
                rows += len(packed.positions)
            estimate += readout_bytes
        # Final index_select, RMS norm, FP32 temporaries and compact readout
        # clone. A saved clone is also charged as persistent state below.
        estimate += rows * self.workspace.hidden * 4 * FP32_BYTES
        return self._fits(
            states, estimate, needed if save else 0, needed if kept else 0
        )

    def admits_fresh(
        self,
        batches: tuple[BranchBatch, ...],
        states: Mapping[tuple[int, int], object],
        readout_bytes: int,
    ) -> bool | Refusal:
        parts = [self._pack(batch, 0, False) for batch in batches]
        estimate = self.workspace.bytes_for(
            parts[0].data, *(part.data for part in parts[1:])
        )
        rows = sum(sum(map(len, part.offsets)) for part in parts)
        if self.output:
            rows += sum(len(part.positions) for part in parts)
            estimate += readout_bytes
        if self.cast_rows:
            estimate += self.workspace.row_cast_bytes(
                sum(part.data.token_count for part in parts)
            )
        return self._fits(
            states, estimate + rows * self.workspace.hidden * 4 * FP32_BYTES, 0, 0
        )

    def _fits(
        self,
        states: Mapping[tuple[int, int], object],
        estimate: int,
        new: int,
        kept_bytes: int,
    ) -> bool | Refusal:
        device = self.shard.device
        monitor = device.monitor
        if monitor is not None:
            estimate = monitor.workspace_bytes(estimate)
        memory = StepMemory(
            live_bytes=self._live(states),
            new_bytes=new,
            workspace_bytes=max(self.floor, estimate),
        )
        required = self.budget.growth_bytes(memory)
        fixed = device.initialized + self.budget.resident_bytes
        if fixed + kept_bytes + required > self.limit:
            return Refusal.LIMIT
        room = monitor.available(required) if monitor else device.free()
        fits = self.budget.fits_step(
            memory,
            free_bytes=room,
            limit_bytes=self.limit,
            initialized_bytes=device.initialized,
        )
        if fits:
            # PREPARE and RUN are serialized. The worker cannot release a
            # committed prefix until COMMIT. An abort has no RUN and the
            # next successful PREPARE takes a fresh snapshot after any DROP.
            self._admitted_live = memory.live_bytes
        return fits

    def completed(self, pending: MuseState | None) -> None:
        monitor = self.shard.device.monitor
        if monitor is not None:
            new = pending.context.nbytes if pending is not None else 0
            monitor.completed(self._admitted_live + new)

    def memory(self, states: Mapping[tuple[int, int], object]) -> RankMemory:
        monitor = self.shard.device.monitor
        if monitor is None:
            raise RuntimeError("no device memory monitor")
        return monitor.report(self._live(states))

    @torch.inference_mode()
    def forward(
        self, batch: BranchBatch, kept: int, state: object | None, save: bool
    ) -> tuple[BranchReads, MuseState | None]:
        packed = self._pack(batch, kept, save)
        data = packed.data
        contexts: list[Context] = []
        reads = None
        if kept:
            if (
                not isinstance(state, MuseState)
                or not self.complete(state)
                or state.length != kept
                or state.positions != packed.positions
                or state.fork != packed.fork
            ):
                raise ValueError("mismatched Muse state")
            contexts.append(state.context)
            reads = state.context.reads
        elif state is not None:
            raise ValueError("unexpected saved Muse state")

        model = self.shard.model
        device = self.shard.device.device
        n = len(data.prefix)
        lengths = list(map(len, data.blocks))
        layout = Branches(
            [n] if n else [],
            lengths,
            batch.owners,
            model.layout,
            device,
            contexts=[kept] if kept else [],
        )
        # As in _branch_kept, positions restart for each question. A material
        # fork extends its question route only when the state itself is fresh.
        start = contexts[0].start if contexts else n
        positions = list(range(n))
        for length in lengths:
            positions.extend(range(start, start + length))
        rows = data.adapter_rows(self.names, device)
        forks = {}
        if n and packed.fork is not None:
            name, first = packed.fork
            fork_rows = torch.cat((rows[name], torch.arange(n, device=device)))
            forks[name] = (fork_rows, first)
        indices = [
            n + end - 1 - offset
            for end, offsets in zip(
                layout.cu_blocks_host[1:], packed.offsets, strict=True
            )
            for offset in offsets
        ]
        block_reads = len(indices)
        if n and self.output:
            indices.extend(packed.positions)
        ids = list(chain(data.prefix, *data.blocks))
        embeds = model.embed(torch.tensor([ids], device=device))
        context = model.new_context(n, n, embeds.dtype) if save else None
        with (
            self.shard.route.on(rows, layout.total, forks),
            self._exchange(layout.total),
        ):
            hidden = model.forward_branches(
                embeds,
                torch.tensor([positions], device=device),
                layout,
                rows=torch.tensor(indices, dtype=torch.long, device="cpu"),
                contexts=contexts,
                keep=[context] if context is not None else [],
                allow_packed=_allow_packed(model.window, n + kept, lengths),
            )[0]
        if len(indices) > block_reads:
            reads = hidden[block_reads:]
        pending = None
        if context is not None:
            # A view would keep the entire block readout allocation alive.
            if reads is not None:
                context.reads = reads.clone()
            pending = MuseState(context, n, packed.positions, packed.fork)
        return BranchReads(hidden[:block_reads], [reads]), pending

    @torch.inference_mode()
    def forward_fresh(self, batches: tuple[BranchBatch, ...]) -> BranchReads:
        """Project independent states together, keeping each owner's attention private."""
        parts = [self._pack(batch, 0, False) for batch in batches]
        model = self.shard.model
        device = self.shard.device.device
        lengths = [len(part.data.prefix) for part in parts]
        blocks = tuple(block for part in parts for block in part.data.blocks)
        owners = [i for i, part in enumerate(parts) for _ in part.data.blocks]
        routes = tuple(
            route
            for part in parts
            for route in (part.data.routes or (0,) * len(part.data.blocks))
        )
        combined = MuseInput(
            tuple(chain.from_iterable(part.data.prefix for part in parts)),
            blocks,
            routes=routes,
        )
        layout = Branches(lengths, list(map(len, blocks)), owners, model.layout, device)
        positions = [j for length in lengths for j in range(length)]
        for owner, block in zip(owners, blocks, strict=True):
            positions.extend(range(lengths[owner], lengths[owner] + len(block)))
        rows = combined.adapter_rows(self.names, device)
        forks: dict[str, tuple[torch.Tensor, int]] = {}
        indices = [
            layout.state_tokens + end - 1 - offset
            for end, reads in zip(
                layout.cu_blocks_host[1:],
                chain.from_iterable(part.offsets for part in parts),
                strict=True,
            )
            for offset in reads
        ]
        at = len(indices)
        for i, part in enumerate(parts):
            start = layout.cu_states_host[i]
            if self.output:
                indices.extend(start + j for j in part.positions)
            if part.fork:
                name, first = part.fork
                old, layer = forks.get(name, (rows[name], first))
                if first != layer:
                    raise ValueError("inconsistent layer for Muse fork")
                forks[name] = (
                    torch.cat(
                        (old, torch.arange(start, start + lengths[i], device=device))
                    ),
                    first,
                )
        ids = list(chain(combined.prefix, *blocks))
        with (
            self.shard.route.on(rows, layout.total, forks),
            self._exchange(layout.total),
        ):
            hidden = model.forward_branches(
                model.embed(torch.tensor([ids], device=device)),
                torch.tensor([positions], device=device),
                layout,
                rows=torch.tensor(indices, dtype=torch.long, device="cpu"),
            )[0]
        result = BranchReads(hidden[:at], [])
        for part in parts:
            n = len(part.positions) if self.output else 0
            result.states.append(hidden[at : at + n] if n else None)
            at += n
        return result
