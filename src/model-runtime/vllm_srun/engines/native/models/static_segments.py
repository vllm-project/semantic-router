"""A tree of segments in one forward, whose layout a captured graph replays.

``segments.py`` runs a tree level by level. Where no segment stands more than
two deep behind what is kept already, one forward holds them all: a preamble
behind a kept state with the branches behind it, a state of its own with its
branches, a branch right behind a kept state. The front region holds the
segments that continue from a kept state or from nothing, the back region
those that continue from the front. That is the static layout of a branched
forward (``branch.py``: states, then the blocks that continue from them, a
trash segment and zero-length fillers in each region), with three additions:

- **Kept states.** ``Memories`` holds what they left in every layer pass, in
  tensors of the shape's sizes. A front segment's queries read its state's
  keys, its convolution starts on the state's last inputs and its recurrence
  from the state's final one. Kept states take no rows.
- **Adapters.** Each branch adapter's rows are listed (``StaticRoutes``), so
  one forward runs the segments of several adapters.
- **Reads.** Any row's final hidden state can be read, not only a block's last.

Every index has a size fixed by the ``SegmentShape``. Its buckets are coarser
than a branched forward's: these rows are few, so padding costs little, while
the shapes of a tree have more dimensions that must recur for a replay.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from .branch import (
    PREFIX_BIDIR,
    BranchShape,
    Region,
    StaticBranches,
    _cumulative,
    _padded,
    bucket_segments,
    bucket_span,
    chunk_index,
)
from .branch_lora import TILE, StaticRoutes
from .segments import Kept, Pass, Rows

CHUNK = 64
# Up to this many rows of an adapter are listed in runs of a power of two: more classes would only keep shapes apart.
FEW_ROWS = 1024
# And up to this many branch rows are padded to halves of a power of two; more of them would cost time.
FEW_BRANCHES = 256


def coarse(count: int, least: int = CHUNK, steps: int = 8) -> int:
    """``count`` rounded up to 1 / ``steps`` of its power of two, and to a multiple of ``least``."""
    step = max(least, (1 << max(0, (count - 1).bit_length())) // steps)
    return max(least, -(-count // step) * step)


@dataclass(frozen=True)
class Segment:
    """One segment of a static tree: its tokens, the kept state (front) or front segment (back) it continues from,
    or None, its positions ``[3, tokens]``, the positions in it that are read, and its adapter.
    """

    ids: Sequence[int]
    parent: int | None
    positions: npt.NDArray[np.int64]
    reads: Sequence[int] = ()
    adapter: str | None = None


@dataclass(frozen=True)
class SegmentShape(BranchShape):
    """``BranchShape`` of a tree: the front region stands where the states do, the back region where the blocks do."""

    # The rows of the kept states' keys and values, and how many states: tensors of these sizes hold them.
    kept_rows: int = 0
    kept_segments: int = 0
    reads: int = 0
    # The adapters that run, and the rows listed for each.
    adapters: tuple[str, ...] = ()
    routed: tuple[int, ...] = ()

    @property
    def readouts(self) -> int:
        return self.reads

    @property
    def kept_leads(self) -> int:
        return self.kept_segments * (self.window - 1)

    def int64_sizes(self) -> dict[str, int]:
        sizes = super().int64_sizes()
        segments = self.state_segments + self.block_segments
        sizes["positions"] = 3 * self.rows
        sizes["leads"] = segments * (self.window - 1)
        sizes["origin"] = self.state_segments if self.kept_segments else 0
        sizes["routed"] = sum(self.routed)
        sizes["slots"] = sum(self.routed) // TILE
        return sizes


def segment_layout(
    front: Sequence[Segment],
    back: Sequence[Segment],
    kept: Sequence[Kept],
    window: int,
    slots: dict[str, int],
    *,
    gaps: bool = False,
    exact: bool = False,
    embedded: bool = False,
) -> tuple[SegmentShape, dict[str, Any]]:
    """The layout of ``front`` and ``back`` behind the states ``kept`` (one state each): its shape and every index's
    values. ``slots`` numbers the adapters as their factors are stacked. ``gaps`` adds the gap layout for a
    convolution without segments; ``exact`` (an eager forward) pads nothing.
    """
    if not front:
        raise ValueError("a static tree starts from a segment behind what is kept")
    for segment in (*front, *back):
        if not len(segment.ids):
            raise ValueError("a segment needs at least one token")
    lead = window - 1
    n_front, n_back = len(front), len(back)
    rows_of = (lambda n: n) if exact else coarse
    segments_of = (lambda n: n + 2) if exact else bucket_segments
    span_of = (lambda n: max(1, n)) if exact else bucket_span
    chunks_of = (lambda n: n) if exact else partial(coarse, least=4)
    front_lengths = [len(s.ids) for s in front]
    back_lengths = [len(s.ids) for s in back]
    front_rows = rows_of(sum(front_lengths))
    # What costs little gets few classes, so that the shapes of requests of varying length come back soon.
    few = (lambda n, steps: n) if exact else (lambda n, steps: coarse(n, steps=steps))
    branches = sum(back_lengths)
    back_rows = few(branches, 2 if branches <= FEW_BRANCHES else 8) if back else 0
    segments = (segments_of(n_front), segments_of(n_back) if back else 0)
    first = _padded(front_lengths, front_rows, segments[0])
    second = _padded(back_lengths, back_rows, segments[1]) if back else []
    cu_first, cu_second = _cumulative(first), _cumulative(second)
    starts = [*cu_first[:-1], *(front_rows + start for start in cu_second[:-1])]
    rows = front_rows + back_rows

    # The kept states' rows lie one state after another, in front of the forward's own.
    totals = _cumulative([part.total for part in kept])
    kept_rows = (
        (rows_of(totals[-1]) if exact else coarse(totals[-1], steps=1)) if kept else 0
    )
    kept_segments = (
        len(kept) if exact or not kept else 1 << (len(kept) - 1).bit_length()
    )

    ids = np.zeros(rows, dtype=np.int64)
    positions = np.zeros((3, rows), dtype=np.int64)
    last: list[npt.NDArray[np.int64]] = []
    routes: dict[str, list[Rows]] = {}
    chains: list[list[Rows]] = []
    leads: list[list[int]] = []
    placed = [*starts[:n_front], *starts[len(first) : len(first) + n_back]]
    for index, (segment, start) in enumerate(zip((*front, *back), placed, strict=True)):
        own = np.arange(start, start + len(segment.ids))
        ids[own] = segment.ids
        positions[:, own] = segment.positions
        last.append(start + np.asarray(segment.reads, dtype=np.int64))
        if segment.adapter is not None:
            routes.setdefault(segment.adapter, []).append(own)
        parent = segment.parent
        if index >= n_front:
            assert parent is not None
            before = chains[parent]
            # A parent shorter than the window hands on what it started from.
            tail = [*leads[parent], *chains[parent][-1].tolist()]
            leads.append(tail[len(tail) - lead :])
        elif parent is None:
            before = []
            leads.append([-1] * lead)
        else:
            before = [kept[parent].rows[0] + totals[parent]]
            leads.append([-2 - (parent * lead + t) for t in range(lead)])
        chains.append([*before, own])

    def keys_of(chain: list[Rows], behind: bool) -> list[Rows]:
        # Own rows follow the kept ones in the keys a pass gathers from.
        held, own = (chain[:1], chain[1:]) if behind else ([], chain)
        return [*held, *(part + kept_rows for part in own)]

    keys: list[Rows] = []
    key_lengths: list[int] = []
    query_lengths = [*first, *second]
    regions = ((front, first, 0), (back, second, len(first)))
    for part, (members, padded, base) in enumerate(regions):
        if not padded:
            continue
        for k in range(len(members)):
            chain = chains[k if part == 0 else n_front + k]
            root = members[k] if part == 0 else front[members[k].parent or 0]
            found = keys_of(chain, root.parent is not None)
            keys += found
            key_lengths.append(sum(map(len, found)))
        trash = starts[base + len(members)]
        keys.append(np.arange(trash, trash + padded[len(members)]) + kept_rows)
        key_lengths.append(padded[len(members)])
        key_lengths += [0] * (len(padded) - len(members) - 1)
    key_rows = sum(map(len, keys))
    flat_last = np.concatenate(last)
    names = tuple(sorted(routes))
    runs = [np.concatenate(routes[name]) for name in names]
    sizes = tuple(
        coarse(len(run), TILE, 8 if exact or len(run) > FEW_ROWS else 1) for run in runs
    )
    chunk_counts = [sum(-(-n // CHUNK) for n in padded) for padded in (first, second)]
    shape = SegmentShape(
        state_rows=front_rows,
        block_rows=back_rows,
        state_segments=segments[0],
        block_segments=segments[1],
        queries=segments[0] + segments[1],
        keys=few(key_rows, 1),
        spans=(0, span_of(max(query_lengths)), span_of(max(key_lengths))),
        chunks=(
            chunks_of(chunk_counts[0]),
            chunks_of(chunk_counts[1]) if back else 0,
        ),
        window=window,
        gaps=gaps,
        merged=True,
        kept_rows=kept_rows,
        kept_segments=kept_segments,
        reads=few(len(flat_last), 1),
        adapters=names,
        routed=sizes,
        embedded=embedded,
    )

    blank = [-1] * lead
    front_leads = [*leads[:n_front], *[blank] * (len(first) - n_front)]
    back_leads = [*leads[n_front:], *[blank] * (len(second) - n_back)] if back else []
    every_lead = np.asarray([*front_leads, *back_leads], dtype=np.int64)
    source, real = _gaps(every_lead, starts, query_lengths, shape) if gaps else ([], [])
    chunks_first = chunk_index(first, shape.chunks[0], n_front + 1)
    chunks_second = chunk_index(second, shape.chunks[1], n_back + 1) if back else []
    origin = [0 if s.parent is None else s.parent + 1 for s in front]
    values: dict[str, Any] = {
        "cu_states": cu_first,
        "cu_blocks": _cumulative(query_lengths),
        "cu_keys": _cumulative(key_lengths),
        "ids": ids,
        "positions": positions.reshape(-1),
        "rule_states": cu_first,
        "rule_blocks": cu_second if back else [0],
        "chunks_states": chunks_first,
        "chunks_blocks": chunks_second,
        "rule_all": (
            [*cu_first, *(front_rows + end for end in cu_second[1:])] if back else []
        ),
        "chunks_all": (
            [
                *chunks_first,
                *(v if i % 2 else v + segments[0] for i, v in enumerate(chunks_second)),
            ]
            if back
            else []
        ),
        "block_keys": np.concatenate(
            [*keys, np.zeros(shape.keys - key_rows, dtype=np.int64)]
        ),
        # The trash segment's final state starts the back region's trash and fillers.
        "owner": (
            [*(s.parent for s in back), *[n_front] * (segments[1] - n_back)]
            if back
            else []
        ),
        "last": np.concatenate(
            [flat_last, np.zeros(shape.reads - len(flat_last), dtype=np.int64)]
        ),
        "leads": every_lead.reshape(-1),
        "gap_source": source,
        "gap_real": real,
        "question_source": [],
        "question_real": [],
        "origin": ([*origin, *[0] * (segments[0] - n_front)] if kept_segments else []),
        "routed": np.concatenate(
            [
                np.zeros(0, dtype=np.int64),
                *(
                    np.concatenate([run, np.full(size - len(run), -1, dtype=np.int64)])
                    for run, size in zip(runs, sizes, strict=True)
                ),
            ]
        ),
        "slots": [
            slots[name]
            for name, size in zip(names, sizes, strict=True)
            for _ in range(size // TILE)
        ],
    }
    return shape, values


def _gaps(
    leads: npt.NDArray[np.int64],
    starts: Sequence[int],
    lengths: Sequence[int],
    shape: SegmentShape,
) -> tuple[Rows, Rows]:
    """Every segment after its lead rows, as indices into ``[zero row, kept lead rows, packed rows]``, and where the
    packed rows sit in it."""
    front = 1 + shape.kept_leads
    ahead = np.where(leads >= 0, front + leads, np.where(leads == -1, 0, -1 - leads))
    source, real, at = [], [], 0
    for before, start, length in zip(ahead, starts, lengths, strict=True):
        source += [before, front + np.arange(start, start + length)]
        real.append(at + len(before) + np.arange(length))
        at += len(before) + length
    return np.concatenate(source), np.concatenate(real)


@dataclass(frozen=True)
class Copies:
    """A tensor of a shape's size filled from the kept states' own: what a graph's static input is rewritten with.
    ``roots``: its second axis starts with the zeros a segment behind nothing starts from. No row reads any other
    place that no part fills.
    """

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    parts: tuple[tuple[tuple[int, slice], torch.Tensor], ...]
    roots: bool = False

    def into(self, target: torch.Tensor) -> None:
        if self.roots:
            target[:, 0].zero_()
        if self.parts:
            torch._foreach_copy_(
                [target[at] for at, _ in self.parts], [part for _, part in self.parts]
            )

    def fresh(self) -> torch.Tensor:
        target = torch.zeros(self.shape, dtype=self.dtype, device=self.device)
        self.into(target)
        return target


@dataclass(frozen=True)
class Past:
    """What a forward's front segments continue from in one layer pass: the kept states' ``keys`` and ``values``, or
    the rows their convolutions start on (``leads``) and the recurrent state each front segment starts from.
    """

    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    leads: torch.Tensor | None = None
    initial: torch.Tensor | None = None


class Memories:
    """What the kept states left in every layer pass, in four tensors of a shape's sizes: ``keys`` and ``values``
    ``[full-attention passes, rows, heads, dim]``, ``leads`` ``[gated-delta passes, states x lead rows, channels]``
    and ``finals`` ``[gated-delta passes, 1 + states, heads, key dim, value dim]``, whose first state is zeros.
    """

    def __init__(
        self,
        passes: Sequence[Pass],
        full: Sequence[bool],
        tensors: Sequence[torch.Tensor],
    ):
        self.keys, self.values, self.leads, self.finals = tensors
        self.at: dict[Pass, tuple[bool, int]] = {}
        counts = [0, 0]
        for source, attends in zip(passes, full, strict=True):
            self.at[source] = (attends, counts[attends])
            counts[attends] += 1

    @staticmethod
    def copies(
        kept: Sequence[Kept], shape: SegmentShape
    ) -> tuple[list[Pass], list[bool], tuple[Copies, ...]]:
        """The passes the states hold, which of them attend, and what fills the four tensors."""
        stores = [part.stores for part in kept]
        passes = sorted(stores[0])
        full = [stores[0][source].keys is not None for source in passes]
        lead = shape.window - 1
        starts = _cumulative([part.total for part in kept])
        filled: dict[str, list[tuple[tuple[int, slice], torch.Tensor]]] = {
            name: [] for name in ("keys", "values", "leads", "finals")
        }
        counts = [0, 0]
        for source, attends in zip(passes, full, strict=True):
            at = counts[attends]
            counts[attends] += 1
            for number, held in enumerate(stores):
                store = held[source]
                if attends:
                    where = slice(starts[number], starts[number + 1])
                    for name, value in (("keys", store.keys), ("values", store.values)):
                        assert value is not None
                        filled[name].append(((at, where), value))
                    continue
                assert store.leads is not None and store.finals is not None
                own = slice(number * lead, (number + 1) * lead)
                filled["leads"].append(((at, own), store.leads.flatten(0, 1)))
                filled["finals"].append(
                    ((at, slice(number + 1, number + 2)), store.finals)
                )
        fronts = {
            "keys": (counts[1], shape.kept_rows),
            "values": (counts[1], shape.kept_rows),
            "leads": (counts[0], shape.kept_leads),
            "finals": (counts[0], 1 + shape.kept_segments),
        }
        out = []
        for name, parts in filled.items():
            if not parts:  # a backbone of one kind of layer
                out.append(Copies((0,), torch.float32, torch.device("cpu"), ()))
                continue
            like = parts[0][1]
            out.append(
                Copies(
                    (*fronts[name], *like.shape[1:]),
                    like.dtype,
                    like.device,
                    tuple(parts),
                    roots=name == "finals",
                )
            )
        return passes, full, tuple(out)


class StaticSegments(StaticBranches):
    """The layout of a ``SegmentShape`` over flat index tensors, with what the kept states left (``Memories``)."""

    # A last layer that computes only the rows read has no rows for the adapters' lists.
    trims_last = False

    def __init__(
        self,
        shape: SegmentShape,
        ints32: torch.Tensor,
        ints64: torch.Tensor,
        host: dict[str, list[int]] | None = None,
        memories: Memories | None = None,
    ):
        super().__init__(shape, PREFIX_BIDIR, ints32, ints64, host)
        self.tree = shape
        self.memories = memories
        self.positions = self.positions.view(3, -1)
        self.origin = self.views["origin"]
        self.past: Past | None = None
        self.routes = StaticRoutes(
            shape.adapters, shape.routed, self.views["routed"], self.views["slots"]
        )

    def behind(self, source: Pass) -> StaticSegments:
        """This layout for one layer pass: what its front segments continue from there."""
        memories = self.memories
        if memories is None:
            return self
        view = copy.copy(self)
        attends, at = memories.at[source]
        if attends:
            view.past = Past(keys=memories.keys[at], values=memories.values[at])
        else:
            view.past = Past(
                leads=memories.leads[at],
                initial=memories.finals[at].index_select(0, self.origin),
            )
        return view

    def gapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        if window != self.shape.window or not self.shape.gaps:
            raise ValueError("the layout has no gaps for this convolution window")
        leads = None if self.past is None else self.past.leads
        width = x.shape[2:]
        ahead = [x.new_zeros((1, 1, *width))]
        if leads is not None:
            # Only the convolution's inputs are kept; no gate of a lead row is read.
            same = leads.shape[1:] == width
            ahead.append(leads[None] if same else x.new_zeros((1, len(leads), *width)))
        elif self.tree.kept_leads:
            raise ValueError(
                "a layout behind kept states runs one layer pass at a time"
            )
        return torch.cat([*ahead, x], dim=1)[:, self.gap_source]

    def regions(self, window: int) -> tuple[Region, ...]:
        if window != self.shape.window:
            raise ValueError("the layout's leads serve another convolution window")
        rule = self.rule_all if self.continues else self.rule_states
        return ((0, *rule, self.leads),)
