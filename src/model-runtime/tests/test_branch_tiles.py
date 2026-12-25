"""The attention work list: every query of a branched row reads exactly the keys its layer's mask allows."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from vllm_srun.engines.native.models.branch import CAUSAL, PREFIX_BIDIR, Branches
from vllm_srun.engines.native.models.branch_tiles import BranchTiles, Tiles

CPU = torch.device("cpu")


def layout_of(rng: random.Random, layout: str, window: int) -> Branches:
    def sizes(count: int) -> list[int]:
        return [rng.randint(1, 2 * window) for _ in range(count)]

    contexts, states = sizes(rng.randint(0, 2)), sizes(rng.randint(0, 3))
    if not contexts and not states:
        states = sizes(1)
    blocks, owners = [], []
    for owner in range(len(contexts) + len(states)):
        for _ in range(rng.randint(1, 6)):
            blocks.append(rng.randint(1, window + 4))
            owners.append(owner)
    return Branches(states, blocks, owners, layout, CPU, contexts)


def expected(branches: Branches, window: int | None) -> np.ndarray:
    """Per row, the keys it may read, from the layouts' definitions: positions follow the state's in every block."""
    base = branches.kept
    allowed = np.zeros((branches.total, base + branches.total), dtype=bool)
    causal = window is not None or branches.layout == CAUSAL

    def segment(
        rows: range, state: range | None, own_first: int, both_ways: bool
    ) -> None:
        for offset, row in enumerate(rows):
            position = (len(state) if state is not None else 0) + offset
            if state is not None:
                for at, key in enumerate(state):
                    allowed[row, key] = window is None or at > position - window
            for at in range(len(rows)):
                own = (len(state) if state is not None else 0) + at
                near = window is None or own > position - window
                allowed[row, own_first + at] = near and (both_ways or at <= offset)

    for start, size in zip(branches.cu_states_host, branches.states, strict=False):
        segment(range(start, start + size), None, base + start, not causal)
    for owner, start, size in zip(
        branches.owners, branches.cu_blocks_host, branches.blocks, strict=False
    ):
        first = branches.state_tokens + start
        segment(
            range(first, first + size),
            branches.state_keys(owner),
            base + first,
            not causal,
        )
    return allowed


def read_by(tiles: Tiles, queries: int, keys: int, window: int | None) -> np.ndarray:
    """What the kernel reads of a work list (``accel/triton_branch_attention.py``), and that no key is read twice."""
    count = np.zeros((len(tiles.rows), keys), dtype=int)
    covered = []
    for first, size, state, state_end, own, own_end in tiles.tiles.tolist():
        assert 0 < size <= queries and state <= state_end and own <= own_end
        for query in range(first, first + size):
            covered.append(query)
            place, begin, end = tiles.rows[query].tolist()
            for key in range(state, state_end):
                count[query, key] += (
                    window is None or key > state_end + place - begin - window
                )
            for key in range(own, own_end):
                seen = begin <= key < end and (not tiles.causal or key <= place)
                count[query, key] += seen and (window is None or key > place - window)
    assert covered == list(range(len(tiles.rows)))
    assert count.max() <= 1
    return count.astype(bool)


@pytest.mark.parametrize("layout", [PREFIX_BIDIR, CAUSAL])
@pytest.mark.parametrize("seed", range(12))
def test_tiles_read_what_the_masks_allow(layout: str, seed: int) -> None:
    rng = random.Random(seed)
    window, queries = rng.choice([4, 8, 13]), rng.choice([1, 3, 8, 64])
    branches = layout_of(rng, layout, window)
    read = rng.sample(range(branches.total), rng.randint(1, branches.total))
    tiles = BranchTiles(branches, window, queries, read)
    keys = branches.kept + branches.total
    for full, last, reach in (
        (tiles.full, tiles.last_full, None),
        (tiles.sliding, tiles.last_sliding, window),
    ):
        assert full is not None and last is not None
        allowed = expected(branches, reach)
        assert (read_by(full, queries, keys, reach) == allowed).all()
        # A last layer's queries are the rows read, over the keys of every row.
        assert (read_by(last, queries, keys, reach) == allowed[read]).all()


def test_a_long_state_is_read_in_place() -> None:
    """A thousand blocks add no key: every block tile names its state's keys, none of them copied."""
    branches = Branches([5000], [51] * 1000, [0] * 1000, PREFIX_BIDIR, CPU)
    tiles = BranchTiles(branches, 2048, 128).full
    blocks = tiles.tiles[tiles.tiles[:, 0] >= 5000]
    assert (blocks[:, 2:4] == torch.tensor([0, 5000])).all()
    # Its own keys: at most the blocks its 128 queries belong to.
    assert int((blocks[:, 5] - blocks[:, 4]).max()) <= 128 + 2 * 51
    assert tiles.count == -(-5000 // 128) + -(-51_000 // 128)


def test_branches_number_kept_states_first() -> None:
    branches = Branches([3], [2, 1, 4], [0, 1, 1], PREFIX_BIDIR, CPU, contexts=[5])
    assert branches.kept == 5 and branches.total == 3 + 7
    assert branches.state_keys(0) == range(5) and branches.state_keys(1) == range(5, 8)
    assert branches.block_keys.tolist() == [
        *range(5), 8, 9,
        *range(5, 8), 10,
        *range(5, 8), 11, 12, 13, 14,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="at least one block"):
        Branches([3], [2], [0], PREFIX_BIDIR, CPU, contexts=[5])
