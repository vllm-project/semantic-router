"""Segments behind segments: rows that continue from what earlier forwards left in every layer.

``branch.py`` runs states and the question blocks branched from them in one
row. An extension's rows can stand deeper: a preamble behind a state and its
branches behind the preamble, all behind a state that another forward has read
already. Such a tree runs level by level. A root, a state of its own, starts
from nothing; every other segment continues from its parent. For each layer
and each pass of a looped block, a ``Store`` holds what the segments so far
left behind:

- full attention: their keys and values, rotary applied. A segment's rows
  attend to every ancestor's rows and to its own, both ways;
- gated delta: each segment's last convolution inputs and its final recurrent
  state, from which its children start.

No segment sees a sibling and no parent sees a child, so a segment's hidden
states depend on its ancestors and itself only. A level runs the layers'
question passes (``forward_questions``), whose rows are blocks behind what the
store holds, and adds to the stores what its own segments leave.

``Keeper`` takes the same out of a branched forward (``forward_branches``), so
a tree can start from the states of a forward that has answered other
questions, without changing one bit of those answers. The engine holds what
each of those states left under its key (``contexts.py``).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from .branch import PREFIX_BIDIR, Branches, chunk_index
from .recurrence import Memory, Record
from .tree import varlen

Rows = npt.NDArray[np.int64]
# A layer and the pass of its looped block (0 where nothing loops).
Pass = tuple[int, int]


@dataclass
class Store:
    """What the kept segments left in one layer's pass; immutable, a level's forward makes a longer one."""

    keys: torch.Tensor | None = None  # [rows, key heads, head dim]
    values: torch.Tensor | None = None
    leads: torch.Tensor | None = None  # [segments, window - 1, channels]
    finals: torch.Tensor | None = None  # [segments, heads, key dim, value dim]

    def extended(self, other: Store) -> Store:
        def joined(
            a: torch.Tensor | None, b: torch.Tensor | None
        ) -> torch.Tensor | None:
            if a is None or b is None:
                return b if a is None else a
            return torch.cat([a, b.to(a.dtype)])

        return Store(
            joined(self.keys, other.keys),
            joined(self.values, other.values),
            joined(self.leads, other.leads),
            joined(self.finals, other.finals),
        )

    def part(self, rows: slice, segment: int) -> Store:
        """A copy of what one root left: its rows' keys and values, its lead rows and its final state."""

        def copied(t: torch.Tensor | None, at: slice) -> torch.Tensor | None:
            return None if t is None else t[at].clone()

        own = slice(segment, segment + 1)
        return Store(
            copied(self.keys, rows),
            copied(self.values, rows),
            copied(self.leads, own),
            copied(self.finals, own),
        )

    @property
    def nbytes(self) -> int:
        held = (self.keys, self.values, self.leads, self.finals)
        return sum(t.numel() * t.element_size() for t in held if t is not None)


@dataclass
class Kept:
    """The states (then segments) later rows can continue from: every layer pass's ``Store``, and per segment the
    stores' rows its children attend to and the position they start at. ``reads``, of one state held between
    forwards: the final hidden states of the positions its batch read."""

    stores: dict[Pass, Store] = field(default_factory=dict)
    rows: list[Rows] = field(default_factory=list)
    after: list[int] = field(default_factory=list)
    total: int = 0
    reads: torch.Tensor | None = None

    @classmethod
    def joined(cls, parts: Sequence[Kept]) -> Kept:
        """The segments of ``parts``, numbered in their order."""
        if len(parts) == 1:
            return parts[0]
        out = cls()
        for part in parts:
            out.stores = {
                source: out.stores.get(source, Store()).extended(store)
                for source, store in part.stores.items()
            }
            out.rows += [rows + out.total for rows in part.rows]
            out.after += part.after
            out.total += part.total
        return out

    def root(self, index: int, reads: torch.Tensor) -> Kept:
        """The root ``index`` alone, a copy where this holds other segments, with its ``reads``."""
        if len(self.rows) == 1:
            return replace(self, reads=reads)
        first, last = int(self.rows[index][0]), int(self.rows[index][-1])
        rows = slice(first, last + 1)
        return Kept(
            {source: store.part(rows, index) for source, store in self.stores.items()},
            [self.rows[index] - first],
            [self.after[index]],
            last + 1 - first,
            reads,
        )

    @property
    def nbytes(self) -> int:
        reads = self.reads
        own = 0 if reads is None else reads.numel() * reads.element_size()
        return own + sum(store.nbytes for store in self.stores.values())


class Level(Branches):
    """One level's segments packed in a row, as the block side of a ``Branches`` layout: what a question pass reads.

    ``parents`` names each segment's parent among ``kept``'s segments, or is
    None for a level of roots. ``keep`` marks the segments that have children,
    ``after`` is the position each one's children start at.
    """

    # The base's constructor lays out states and blocks; this layout has no state rows.
    def __init__(
        self,
        kept: Kept,
        lengths: Sequence[int],
        parents: Sequence[int] | None,
        keep: Sequence[bool],
        after: Sequence[int],
        device: torch.device,
    ):
        if not lengths or min(lengths) < 1:
            raise ValueError("a level needs segments of at least one token")
        self.layout = PREFIX_BIDIR
        self.states, self.blocks = [], list(lengths)
        self.after = list(after)
        self.owners = list(range(len(lengths)))
        self.block_bidirectional = self.state_bidirectional = True
        self.state_tokens = self.attention_split = 0
        self.continues = parents is not None
        self.device = device
        self.cu_blocks_host = [0, *itertools.accumulate(lengths)]
        self.total = self.cu_blocks_host[-1]
        self.max_block = max(lengths)
        own = [
            np.arange(kept.total + a, kept.total + b)
            for a, b in itertools.pairwise(self.cu_blocks_host)
        ]
        self.chains: list[Rows] = (
            own
            if parents is None
            else [
                np.concatenate([kept.rows[p], rows])
                for p, rows in zip(parents, own, strict=True)
            ]
        )
        keys = [len(chain) for chain in self.chains]
        self.cu_keys_host = [0, *itertools.accumulate(keys)]
        self.max_keys = max(keys)
        self.cu_blocks = torch.tensor(self.cu_blocks_host, dtype=torch.int32).to(device)
        self.cu_keys = torch.tensor(self.cu_keys_host, dtype=torch.int32).to(device)
        self.block_keys = torch.from_numpy(np.concatenate(self.chains)).to(device)
        self.rule_blocks = (
            self.cu_blocks.long(),
            torch.tensor(self.cu_blocks_host, dtype=torch.long),
        )
        self.last = torch.tensor(
            [end - 1 for end in self.cu_blocks_host[1:]], dtype=torch.long
        ).to(device)
        self.parents = (
            None
            if parents is None
            else torch.tensor(list(parents), dtype=torch.long).to(device)
        )
        self.memory = None
        self.keeper = None
        self.record: Record | None = None
        self._question_index = {}
        # What the level adds to the stores: the segments with children, renumbered behind the stores' rows.
        self.continued = [i for i, needed in enumerate(keep) if needed]
        kept_rows = [
            np.arange(self.cu_blocks_host[i], self.cu_blocks_host[i + 1])
            for i in self.continued
        ]
        self.kept_rows = (
            torch.from_numpy(np.concatenate(kept_rows)).to(device)
            if kept_rows
            else None
        )
        self.kept_segments = torch.tensor(self.continued, dtype=torch.long).to(device)
        self.new_rows: list[Rows] = []
        at = kept.total
        for i, rows in zip(self.continued, kept_rows, strict=True):
            mine = np.arange(at, at + len(rows))
            before = (
                np.zeros(0, dtype=np.int64)
                if parents is None
                else kept.rows[parents[i]]
            )
            self.new_rows.append(np.concatenate([before, mine]))
            at += len(rows)
        self.new_total = at

    def _question_indices(self, window: int) -> tuple[torch.Tensor, ...]:
        cached = self._question_index.get(window)
        if cached is None:
            lead = window - 1
            base = lead * len(self.blocks)
            source: list[int] = []
            real: list[int] = []
            tails: list[int] = []
            for index, (start, end) in enumerate(
                itertools.pairwise(self.cu_blocks_host)
            ):
                source += range(lead * index, lead * (index + 1))
                real += range(len(source), len(source) + end - start)
                source += range(base + start, base + end)
                if index in self.continued:
                    tails += range(len(source) - lead, len(source))
            cached = tuple(
                torch.tensor(values, dtype=torch.long).to(self.device)
                for values in ([], source, real, tails)
            )
            self._question_index[window] = cached
        return cached

    def memory_of(self, store: Store) -> Memory:
        """What the level's segments continue from in one layer pass."""
        memory = Memory()
        memory.keys, memory.values = store.keys, store.values
        if self.parents is not None and store.finals is not None:
            assert store.leads is not None
            memory.leads = store.leads[self.parents].flatten(0, 1)[None]
            memory.initial = store.finals[self.parents].contiguous()
        return memory

    def recording(self, record: Record | None) -> Level:
        self.record = record
        return self

    def left(self, record: Record) -> Store:
        """What the segments with children left in the layer pass ``record`` saw."""
        assert self.kept_rows is not None
        if record.keys is not None and record.values is not None:
            return Store(
                keys=record.keys[self.kept_rows], values=record.values[self.kept_rows]
            )
        assert record.gapped is not None and record.finals is not None
        lead = record.window - 1
        tails = record.gapped[0, self._question_indices(record.window)[3]]
        return Store(
            leads=tails.view(len(self.continued), lead, -1),
            finals=record.finals[self.kept_segments],
        )


class Keeper:
    """Takes out of a branched forward what some of its states leave in every layer.

    ``spans`` holds those states' rows in the packed layout (first, end) and
    ``blocks`` one block of each, whose recurrence started from its state's
    final one; None where states and blocks run as one row (``joined``) and
    the recurrence passes the states' ends without stopping: their final
    states then take a run of the rule of their own.
    """

    def __init__(
        self,
        spans: Sequence[tuple[int, int]],
        blocks: Sequence[int] | None,
        after: Sequence[int],
        device: torch.device,
    ):
        self.spans = list(spans)
        self.device = device
        rows = [np.arange(a, b) for a, b in self.spans]
        self.rows = torch.from_numpy(np.concatenate(rows)).to(device)
        self.blocks = (
            None if blocks is None else torch.tensor(list(blocks), device=device)
        )
        self.kept = Kept(after=list(after))
        for a, b in self.spans:
            self.kept.rows.append(np.arange(self.kept.total, self.kept.total + b - a))
            self.kept.total += b - a
        lengths = [b - a for a, b in self.spans]
        cu = [0, *itertools.accumulate(lengths)]
        self.cu_host = cu
        self.cu = torch.tensor(cu, dtype=torch.long).to(device)
        chunks = chunk_index(lengths)
        self.chunks = torch.tensor(chunks, dtype=torch.long).view(-1, 2).to(device)
        self._tails: dict[int, torch.Tensor] = {}

    def at(self, index: int, number: int) -> LayerKeeper:
        store = self.kept.stores[(index, number)] = Store()
        return LayerKeeper(self, store)

    def tails(self, window: int) -> torch.Tensor:
        """Each state's last ``window - 1`` rows, as indices into [zero row, packed rows]."""
        cached = self._tails.get(window)
        if cached is None:
            index = [
                t + 1 if t >= a else 0
                for a, b in self.spans
                for t in range(b - window + 1, b)
            ]
            cached = torch.tensor(index, dtype=torch.long).to(self.device)
            self._tails[window] = cached
        return cached


class LayerKeeper:
    """``Keeper`` in one layer's pass."""

    def __init__(self, keeper: Keeper, store: Store):
        self.keeper = keeper
        self.store = store

    def attention(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """``k`` and ``v``: the packed row's keys and values ``[T, heads, dim]``."""
        self.store.keys = k[self.keeper.rows]
        self.store.values = v[self.keeper.rows]

    def inputs(self, mixed: torch.Tensor, window: int) -> None:
        """``mixed``: the convolution's inputs over the packed row, ``[1, T, channels]``."""
        zero = mixed.new_zeros((1, 1, mixed.shape[-1]))
        rows = torch.cat([zero, mixed], dim=1)[0, self.keeper.tails(window)]
        self.store.leads = rows.view(len(self.keeper.spans), window - 1, -1)

    def initial(self, started: torch.Tensor | Sequence[torch.Tensor | None]) -> None:
        """``started``: the recurrent state every block started from, its state's final one."""
        blocks = self.keeper.blocks
        if blocks is None:
            return
        if isinstance(started, torch.Tensor):
            self.store.finals = started[blocks]
            return
        found = [started[i] for i in blocks.tolist()]
        self.store.finals = torch.cat([f for f in found if f is not None])

    def joined(
        self,
        rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        """The states' final recurrent states where they share their rows with their blocks."""
        keeper = self.keeper
        if keeper.blocks is not None:
            return
        rows = [x[:, keeper.rows] for x in (q, k, v, g, beta)]
        self.store.finals = final_states(
            rule, rows, keeper.cu, keeper.cu_host, keeper.chunks
        )


def final_states(
    rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    rows: Sequence[torch.Tensor],
    cu: torch.Tensor,
    cu_host: Sequence[int],
    chunks: torch.Tensor,
) -> torch.Tensor:
    """The final recurrent state of every packed segment run from zeros (``rows``: q, k, v, g and beta)."""
    q, k, v, g, beta = rows
    if getattr(rule, "chunk_indexed", False):
        _, finals = rule(q, k, v, g, beta, None, True, cu, chunks)
        assert finals is not None
        return finals
    keywords: dict[str, Any] = {
        "initial_state": None,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    if varlen(rule):
        host = torch.tensor(list(cu_host), dtype=torch.long)
        _, finals = rule(
            q, k, v, g=g, beta=beta, cu_seqlens=cu, cu_seqlens_cpu=host, **keywords
        )
        assert finals is not None
        return finals
    each = []
    for a, b in itertools.pairwise(cu_host):
        _, final = rule(
            q[:, a:b], k[:, a:b], v[:, a:b], g=g[:, a:b], beta=beta[:, a:b], **keywords
        )
        assert final is not None
        each.append(final)
    return torch.cat(each)
