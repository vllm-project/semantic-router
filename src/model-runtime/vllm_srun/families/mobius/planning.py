"""Prepare MOBIUS branches and segment trees without running the backbone."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from ...plugins.base import BranchBatch, ImageInputs, SegmentBatch

if TYPE_CHECKING:
    from .family import MobiusItem, MobiusState, Preamble


@dataclass
class Tree:
    """The segments of a forward as they are added (``SegmentBatch``)."""

    ids: list[list[int]] = field(default_factory=list)
    parents: list[int | None] = field(default_factory=list)
    reads: list[tuple[int, ...]] = field(default_factory=list)
    adapters: list[tuple[str, int] | None] = field(default_factory=list)
    media: list[ImageInputs | None] = field(default_factory=list)
    keys: list[Hashable | None] = field(default_factory=list)

    def add(
        self,
        ids: Sequence[int],
        reads: Sequence[int],
        adapter: tuple[str, int] | None,
        parent: int | None = None,
        media: ImageInputs | None = None,
        key: Hashable | None = None,
    ) -> int:
        """One more segment; its number, for the segments that continue from it."""
        self.ids.append(list(ids))
        self.parents.append(parent)
        self.reads.append(tuple(reads))
        self.adapters.append(adapter)
        self.media.append(media)
        self.keys.append(key)
        return len(self.ids) - 1

    def batch(self) -> SegmentBatch:
        shown = any(entry is not None for entry in self.media)
        return SegmentBatch(
            self.ids,
            self.parents,
            self.reads,
            self.adapters,
            self.media if shown else None,
            self.keys,
        )


def _tokens_by_state(items: Sequence[MobiusItem]) -> Counter[Hashable]:
    """The tokens each state takes in a forward that holds all its blocks."""
    tokens: Counter[Hashable] = Counter()
    seen: set[tuple[Hashable, Preamble | None]] = set()
    for item in items:
        key, front = item.state.key, item.preamble
        tokens[key] += len(item.block)
        if (key, None) not in seen:
            tokens[key] += len(item.state.ids)
        if front is not None and (key, front) not in seen:
            tokens[key] += len(front.ids)
        seen |= {(key, None), (key, front)}
    return tokens


def context_split(
    items: list[MobiusItem], token_budget: int, *, supports_segments: bool
) -> list[tuple[list[int], int]] | None:
    """The items and tokens of each forward when ``items`` take more than ``token_budget`` tokens: in order, each
    within the budget, a state counted in the forward that reads it first and kept for the others. A state
    larger than the budget goes with its first block.

    On a backbone with segments, whose first forward over a state is its
    fastest, a state that fits a forward with all its blocks gets one.
    """
    whole: Counter[Hashable] = Counter()
    if supports_segments:
        whole.update(_tokens_by_state(items))
    forwards: list[tuple[list[int], int]] = []
    members: list[int] = []
    seen: set[Hashable] = set()
    fronts: set[tuple[Hashable, Preamble]] = set()
    size = 0
    for index, item in enumerate(items):
        key, front = item.state.key, item.preamble
        own = len(item.block) + (0 if key in seen else len(item.state.ids))
        behind = 0 if front is None or (key, front) in fronts else len(front.ids)
        tokens = own + behind
        if key not in seen and whole[key] <= token_budget:
            tokens = max(tokens, whole[key])
        if members and size + tokens > token_budget:
            forwards.append((members, size))
            members, size = [], 0
            fronts.clear()
            behind = 0 if front is None else len(front.ids)
        members.append(index)
        seen.add(key)
        if front is not None:
            fronts.add((key, front))
        size += own + behind
    forwards.append((members, size))
    return forwards if len(forwards) > 1 else None


def _groups(
    items: Sequence[MobiusItem], indices: Sequence[int], supports_segments: bool
) -> dict[Hashable, list[int]]:
    """The items at ``indices`` by the encoding of a state they share. Use the engine's retention key
    for a partial state, and the original state key for a complete one.
    """
    here = Counter(items[index].state.serial for index in indices)
    groups: dict[Hashable, list[int]] = {}
    for index in indices:
        state = items[index].state
        whole = here[state.serial] >= state.blocks
        key = state.key if whole else _kept_key(state, supports_segments)
        groups.setdefault(key, []).append(index)
    return groups


def _kept_key(state: MobiusState, supports_segments: bool) -> Hashable:
    """What the engine keeps a state under between the forwards of a request. Rows behind a kept state run as
    segments on a backbone that has those, which rounds otherwise than the state's own forward: its key is the
    request's alone there, so that asking twice gives the same bits."""
    return state.serial if supports_segments else state.key


class Readout(NamedTuple):
    """Only the head selection and dimensions needed for one block."""

    slot: int
    task_type: str
    options: int
    extension: str | None
    pointer: bool
    codes: tuple[int, ...]


def readout(slot: int, item: MobiusItem) -> Readout:
    return Readout(
        slot, item.task_type, len(item.keys), item.extension, item.pointer, item.codes
    )


@dataclass(frozen=True, slots=True)
class Branches:
    """Block order and the original item for each block, independent of cache order."""

    batch: BranchBatch
    reads: tuple[Readout, ...]

    def slots(self) -> tuple[int, ...]:
        return tuple(read.slot for read in self.reads)


@dataclass(frozen=True, slots=True)
class Segments:
    """Each read names its item, its branch and optionally its pointer's text."""

    batch: SegmentBatch
    reads: list[tuple[Readout, int, int | None]]
    release: list[Hashable]

    def slots(self) -> tuple[int, ...]:
        return tuple(read.slot for read, _, _ in self.reads)


def _branches(
    items: Sequence[MobiusItem],
    groups: Mapping[Hashable, list[int]],
    supports_segments: bool,
) -> Branches:
    picked = [index for members in groups.values() for index in members]
    states = [items[members[0]].state for members in groups.values()]
    batch = BranchBatch(
        [list(state.ids) for state in states],
        [items[index].block for index in picked],
        [owner for owner, members in enumerate(groups.values()) for _ in members],
    )
    if any(state.media is not None for state in states):
        batch.media = [state.media for state in states]
    # A state whose blocks are not all here has others in another forward: the engine keeps it for them.
    batch.keys = [
        _kept_key(state, supports_segments) if len(members) < state.blocks else None
        for members, state in zip(groups.values(), states, strict=True)
    ]
    # Each block's readouts, its last token last: a box branch's four edges, any other block its last token.
    readouts = [(*items[i].readouts, 0) for i in picked]
    boxed = any(len(offsets) > 1 for offsets in readouts)
    if boxed:
        batch.readouts = readouts
    if any(items[i].adapter is not None for i in picked) or any(
        state.reads or state.fork for state in states
    ):
        batch.adapters = [items[i].adapter for i in picked]
        batch.forks = [state.fork for state in states]
        batch.state_reads = [state.reads or None for state in states]
    return Branches(batch, tuple(readout(i, items[i]) for i in picked))


def _segments(
    items: Sequence[MobiusItem],
    groups: Mapping[Hashable, list[int]],
    supports_segments: bool,
) -> Segments:
    tree = Tree()
    reads: list[tuple[Readout, int, int | None]] = []
    for members in groups.values():
        mine = [i for i in members if items[i].extension]
        if not mine:
            continue
        state = items[mine[0]].state
        root = tree.add(
            state.ids,
            state.reads,
            state.fork,
            media=state.media,
            key=(
                _kept_key(state, supports_segments)
                if len(mine) < state.blocks
                else None
            ),
        )
        fronts: dict[Preamble, int] = {}
        for i in mine:
            item = items[i]
            parent, text = root, root if state.reads else None
            front = item.preamble
            if front is not None:
                if front not in fronts:
                    fronts[front] = tree.add(
                        front.ids,
                        front.reads,
                        None if front.adapter is None else (front.adapter, 0),
                        root,
                    )
                parent = fronts[front]
                text = parent if front.reads else text
            last = len(item.block) - 1
            own = tree.add(
                item.block,
                [last - offset for offset in (*item.readouts, 0)],
                None if item.adapter is None else (item.adapter, 0),
                parent,
            )
            reads.append((readout(i, item), own, text))
    # A state whose blocks all ran here has none left to wait for.
    release = [
        _kept_key(items[members[0]].state, supports_segments)
        for members in groups.values()
        if len(members) >= items[members[0]].state.blocks
    ]
    return Segments(tree.batch(), reads, release)


def forwards(
    items: list[MobiusItem],
    portions: Sequence[tuple[list[int], int]],
    *,
    segmented: bool,
    supports_segments: bool,
) -> Iterator[Branches | Segments]:
    """Keep the original split and only build the next call as it is needed."""
    for indices, _ in portions:
        groups = _groups(items, indices, supports_segments)
        if segmented and any(items[i].extension is not None for i in indices):
            # Regrouping the core subset changes whether a state is complete.
            core = [
                i
                for members in groups.values()
                for i in members
                if not items[i].extension
            ]
            if core:
                yield _branches(
                    items, _groups(items, core, supports_segments), supports_segments
                )
            yield _segments(items, groups, supports_segments)
        else:
            yield _branches(items, groups, supports_segments)
