"""The work list of a state-once layer's attention: which keys each tile of queries reads.

A branched row (``branch.Branches``) holds the states a forward encodes, then
the question blocks. Its keys are the rows' own, after those of the states an
earlier forward encoded and kept (``Branches.contexts``). A tile is a run of at
most ``QUERIES`` consecutive queries of one state, or of blocks of one state,
as six integers: its first query and how many it holds, the run of state keys
all of them read, and the run of keys that holds their own segments. ``rows``
gives each query its own key and its segment's bounds, by which the kernel
(``accel/triton_branch_attention.py``) masks the second run and a sliding
layer's window.

Built once per forward with NumPy: 1,024 questions take well under a
millisecond, and no layer reads the device back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from .branch import CAUSAL, PREFIX_BIDIR, Branches

Ints = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Tiles:
    """One launch's work list on the device: ``tiles`` ``[count, 6]`` and ``rows`` ``[queries, 3]``, int32.

    ``causal``: a query sees its own segment only up to itself.
    """

    tiles: torch.Tensor
    rows: torch.Tensor
    causal: bool

    @property
    def count(self) -> int:
        return int(self.tiles.shape[0])


class BranchTiles:
    """The tiles of a branched row's full-attention layers (``full``) and sliding ones (``sliding``).

    ``read`` are the rows a last layer computes (``Branches`` rows, in order):
    ``last_full`` / ``last_sliding`` then hold the tiles of those queries only,
    numbered from 0.
    """

    def __init__(
        self,
        branches: Branches,
        window: int | None,
        queries: int,
        read: Sequence[int] | None = None,
    ) -> None:
        if branches.layout not in (CAUSAL, PREFIX_BIDIR):
            raise ValueError(f"no tiles for the layout {branches.layout!r}")
        self.queries = queries
        self.window = window
        self.device = branches.device
        self.causal = branches.layout == CAUSAL
        kept = np.cumsum([0, *branches.contexts], dtype=np.int64)
        base = int(kept[-1])
        encoded = base + np.asarray(branches.cu_states_host, dtype=np.int64)
        # Every state's keys: the kept ones, then the row's.
        first = np.concatenate([kept[:-1], encoded[:-1]])
        last = np.concatenate([kept[1:], encoded[1:]])
        sizes = np.asarray([*branches.states, *branches.blocks], dtype=np.int64)
        ends = base + np.cumsum(sizes)
        place = np.arange(base, base + int(sizes.sum()), dtype=np.int64)
        segments = np.repeat(np.arange(len(sizes)), sizes)
        self._place = place
        self._begin = (ends - sizes)[segments]
        self._end = ends[segments]
        states = len(branches.states)
        # The state each query reads in place: a block's; none for a state's own rows (-1).
        owner = np.concatenate(
            [np.full(states, -1), np.asarray(branches.owners, dtype=np.int64)]
        )
        self._owner = owner[segments]
        # Queries that may share a tile: one state's rows, or the rows of one state's blocks.
        self._group = np.concatenate(
            [np.arange(states), states + np.asarray(branches.owners, dtype=np.int64)]
        )[segments]
        self._first, self._last = first, last
        everything = np.arange(len(place))
        self.full = self._tiles(everything, sliding=False)
        self.sliding = (
            self._tiles(everything, sliding=True) if window is not None else None
        )
        self.last_full = self.last_sliding = None
        if read is not None:
            rows = np.asarray(read, dtype=np.int64)
            self.last_full = self._tiles(rows, sliding=False)
            if window is not None:
                self.last_sliding = self._tiles(rows, sliding=True)

    def _tiles(self, rows: Ints, sliding: bool) -> Tiles:
        place, begin, end = self._place[rows], self._begin[rows], self._end[rows]
        owner, group = self._owner[rows], self._group[rows]
        # A tile starts at each new group and every ``queries`` rows of one.
        fresh = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
        within = np.arange(len(rows)) - np.repeat(
            fresh, np.diff(np.r_[fresh, len(rows)])
        )
        start = np.flatnonzero(within % self.queries == 0)
        stop = np.r_[start[1:], len(rows)]
        causal = sliding or self.causal
        whose = owner[start]
        blocks = whose >= 0
        state = np.where(blocks, self._first[whose], 0)
        state_end = np.where(blocks, self._last[whose], 0)
        own = np.minimum.reduceat(begin, start)
        own_end = (
            np.maximum.reduceat(place, start) + 1
            if causal
            else np.maximum.reduceat(end, start)
        )
        if sliding:
            assert self.window is not None
            offset = np.minimum.reduceat(place - begin, start)
            state = np.maximum(state, state_end + offset - self.window + 1)
            state = np.minimum(state, state_end)
            own = np.maximum(own, np.minimum.reduceat(place, start) - self.window + 1)
        elif not causal:
            # A state within itself, both ways: every query reads all of it, so it is the unmasked run.
            whole = ~blocks
            state = np.where(whole, begin[start], state)
            state_end = np.where(whole, end[start], state_end)
            own, own_end = np.where(whole, 0, own), np.where(whole, 0, own_end)
        table = np.stack([start, stop - start, state, state_end, own, own_end], axis=1)
        return Tiles(
            self._device(table), self._device(np.stack([place, begin, end], 1)), causal
        )

    def _device(self, values: Ints) -> torch.Tensor:
        return torch.from_numpy(values.astype(np.int32)).to(self.device)
