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

from .branch import (
    CHUNK,
    PREFIX_BIDIR,
    Branches,
    BranchShape,
    bucket_chunks,
    bucket_segments,
    chunk_index,
)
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

    def root(self, index: int, reads: torch.Tensor | None = None) -> Kept:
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
    final one.
    """

    def __init__(
        self,
        spans: Sequence[tuple[int, int]],
        blocks: Sequence[int],
        after: Sequence[int],
        device: torch.device,
    ):
        self.spans = list(spans)
        self.device = device
        rows = [np.arange(a, b) for a, b in self.spans]
        self.rows = torch.from_numpy(np.concatenate(rows)).to(device)
        self.blocks = torch.tensor(list(blocks), device=device)
        self.kept = Kept(after=list(after))
        for a, b in self.spans:
            self.kept.rows.append(np.arange(self.kept.total, self.kept.total + b - a))
            self.kept.total += b - a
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
        self.store.finals = _picked(started, self.keeper.blocks)


def _picked(
    started: torch.Tensor | Sequence[torch.Tensor | None], blocks: torch.Tensor
) -> torch.Tensor:
    if isinstance(started, torch.Tensor):
        return started[blocks]
    found = [started[i] for i in blocks.tolist()]
    return torch.cat([f for f in found if f is not None])


@dataclass(frozen=True)
class KeepShape:
    """What a ``StaticKeeper`` adds to a layout's shape: how many states it takes, whether one of them is shorter than
    the convolution's window; and where states share their rows with their blocks (``joined``), the segments and
    chunks of the rule's run that stops at the states' ends."""

    states: int
    short: bool = False
    segments: int = 0
    chunks: int = 0


def _taken(
    shape: BranchShape,
    starts: Sequence[int],
    lengths: Sequence[int],
    keep: Sequence[int],
) -> tuple[list[int], npt.NDArray[np.int64], bool]:
    """The states to take, padded to a power of two with the first one again; the rows of each one's last convolution
    inputs, -1 before its start; and whether there are any of those."""
    slots = [*keep, *[keep[0]] * ((1 << (len(keep) - 1).bit_length()) - len(keep))]
    firsts = np.asarray([starts[i] for i in slots], dtype=np.int64)[:, None]
    ends = firsts + np.asarray([lengths[i] for i in slots], dtype=np.int64)[:, None]
    tails = ends - np.arange(shape.window - 1, 0, -1)
    tails = np.where(tails >= firsts, tails, -1)
    return slots, tails, bool((tails < 0).any())


def keep_roots(
    shape: BranchShape,
    starts: Sequence[int],
    lengths: Sequence[int],
    keep: Sequence[int],
) -> tuple[KeepShape, npt.NDArray[np.int64]]:
    """``keep_layout`` of a layout whose rows are roots alone (``static_segments.py``): each one's final recurrent state
    is its own segment's."""
    slots, tails, short = _taken(shape, starts, lengths, keep)
    flat = np.concatenate([tails.reshape(-1), np.asarray(slots, dtype=np.int64)])
    return KeepShape(len(slots), short), flat


def keep_layout(
    shape: BranchShape,
    starts: Sequence[int],
    states: Sequence[int],
    blocks: Sequence[int],
    owners: Sequence[int],
    keep: Sequence[int],
) -> tuple[KeepShape, npt.NDArray[np.int64]]:
    """The indices a ``StaticKeeper`` reads, for the states ``keep`` of a static layout whose rows start at ``starts``,
    in one flat array whose size the shape fixes."""
    slots, tails, short = _taken(shape, starts, states, keep)
    count = len(slots)
    if not shape.joined:
        first_block = [owners.index(i) for i in slots]
        flat = np.concatenate([tails.reshape(-1), np.asarray(first_block)])
        return KeepShape(count, short), flat.astype(np.int64)
    lengths = [n for pair in zip(states, blocks, strict=True) for n in pair]
    lengths.append(shape.state_rows - sum(lengths))  # the trash segment
    chunks = bucket_chunks(sum(-(-n // CHUNK) for n in lengths))
    segments = bucket_segments(len(lengths))
    padded = [*lengths, *[0] * (segments - len(lengths))]
    index = chunk_index(padded, chunks, len(lengths))
    parts = [tails.reshape(-1), [2 * i for i in slots], [0, *np.cumsum(padded)], index]
    flat = np.concatenate([np.asarray(part, dtype=np.int64) for part in parts])
    return KeepShape(count, short, segments, chunks), flat


class StaticKeeper:
    """``Keeper`` of a static layout: it takes the states' region of every pass's keys and values as it stands, and
    picks the rest by indices of fixed sizes, so that a captured graph leaves it all in the same tensors each time
    it replays. ``copied`` takes each state out of them."""

    def __init__(self, shape: BranchShape, kept: KeepShape, flat: torch.Tensor):
        lead = shape.window - 1
        bounds = kept.segments + 1 if kept.segments else 0
        sizes = [kept.states * lead, kept.states, bounds, 2 * kept.chunks]
        self.tails, self.slots, self.cu, chunks = torch.split(flat, sizes)
        self.chunks = chunks.view(-1, 2)
        self.shape, self.kept = shape, kept
        self.stores: dict[Pass, Store] = {}

    def at(self, index: int, number: int) -> StaticLayerKeeper:
        store = self.stores[(index, number)] = Store()
        return StaticLayerKeeper(self, store)


class StaticLayerKeeper:
    """``StaticKeeper`` in one layer's pass."""

    def __init__(self, keeper: StaticKeeper, store: Store):
        self.keeper = keeper
        self.store = store

    def attention(self, k: torch.Tensor, v: torch.Tensor) -> None:
        rows = self.keeper.shape.state_rows
        self.store.keys, self.store.values = k[:rows], v[:rows]

    def inputs(self, mixed: torch.Tensor, window: int) -> None:
        keeper = self.keeper
        tails = keeper.tails
        if keeper.kept.short:
            zero = mixed.new_zeros((1, 1, mixed.shape[-1]))
            mixed, tails = torch.cat([zero, mixed], dim=1), tails + 1
        self.store.leads = mixed[0, tails].view(keeper.kept.states, window - 1, -1)

    def initial(self, started: torch.Tensor | Sequence[torch.Tensor | None]) -> None:
        self.store.finals = _picked(started, self.keeper.slots)

    def joined(
        self,
        rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        """The states' final recurrent states where the rule runs a state and its block as one row (``joined``) and
        passes the state's end without stopping: a run of the rule of their own."""
        keeper = self.keeper
        if not keeper.shape.joined:
            return
        alone = getattr(rule, "finals", None)
        if alone is not None:
            finals = alone(k, v, g, beta, keeper.cu, keeper.chunks)
        elif getattr(rule, "chunk_indexed", False):
            _, finals = rule(q, k, v, g, beta, None, True, keeper.cu, keeper.chunks)
        else:
            host = keeper.cu.tolist()
            real = [a for a, b in itertools.pairwise(host) if b > a] + [host[-1]]
            finals = final_states(
                rule, (q, k, v, g, beta), keeper.cu[: len(real)], real, keeper.chunks
            )
        assert finals is not None
        self.store.finals = finals[keeper.slots]


def copied(
    stores: dict[Pass, Store], spans: Sequence[tuple[int, int]], after: Sequence[int]
) -> list[Kept]:
    """Each state a ``StaticKeeper`` took (its rows, and where what continues from it starts), in memory of its own."""
    out, pairs = [], []
    for number, ((a, b), start) in enumerate(zip(spans, after, strict=True)):
        kept = Kept(rows=[np.arange(b - a)], after=[start], total=b - a)
        for source, store in stores.items():
            own: list[torch.Tensor | None] = []
            for value, at in (
                (store.keys, slice(a, b)),
                (store.values, slice(a, b)),
                (store.leads, slice(number, number + 1)),
                (store.finals, slice(number, number + 1)),
            ):
                if value is None:
                    own.append(None)
                    continue
                own.append(torch.empty_like(value[at]))
                pairs.append((own[-1], value[at]))
            kept.stores[source] = Store(*own)
        out.append(kept)
    by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for target, value in pairs:
        assert target is not None
        targets, values = by_dtype.setdefault(value.dtype, ([], []))
        targets.append(target)
        values.append(value)
    for targets, values in by_dtype.values():
        torch._foreach_copy_(targets, values)
    return out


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
