"""Continue text question blocks from a model's cached attention and delta states."""

from __future__ import annotations

import torch

from ....cache import LRUCache
from ....plugins.base import BranchBatch
from .branch import Branches
from .qwen3_5 import Qwen3_5Backbone
from .qwen3_5_decode import LayerState

EncodedState = tuple[LayerState, ...]


class PackedAttention:
    """Reuse the output of native full attention while keeping packed projections."""

    def __init__(
        self, rows: int, saved: tuple[torch.Tensor, ...] | None, cu_q: torch.Tensor
    ) -> None:
        self.rows = rows
        self.cu_q = None if saved is None else (cu_q - rows).clamp_min_(0)
        self.saved = iter(saved) if saved is not None else None
        self.recorded: list[torch.Tensor] = []

    def combine(self, result: torch.Tensor) -> torch.Tensor:
        """On a miss keep the native prefix output. On a hit restore the packed row."""
        if self.saved is None:
            self.recorded.append(result[: self.rows].clone())
            return result
        return torch.cat((next(self.saved), result), dim=0)


def state_bytes(state: EncodedState) -> int:
    """Count the storage retained by the snapshot, including backing storage of views."""
    return sum(tensor.untyped_storage().nbytes() for layer in state for tensor in layer)


def _branched(
    model: Qwen3_5Backbone,
    batch: BranchBatch,
    states: list[tuple[int, ...]],
    indices: list[list[int]],
    device: torch.device,
    out: dict[int, torch.Tensor],
    cached: list[EncodedState] | None,
) -> list[EncodedState] | None:
    """One branched forward over ``states`` and their blocks; with ``cached``, the blocks alone.

    Without ``cached`` it returns each state's entry, captured from the forward.
    """
    owners = [n for n, rows in enumerate(indices) for _ in rows]
    order = [index for rows in indices for index in rows]
    blocks = [batch.blocks[index] for index in order]
    layout = Branches(
        [len(tokens) for tokens in states],
        [len(block) for block in blocks],
        owners,
        model.layout,
        device,
    )
    positions = [
        torch.arange(len(states[owner]), len(states[owner]) + len(block))
        for owner, block in zip(owners, blocks, strict=True)
    ]
    if cached is None:
        ids = [token for sequence in (*states, *blocks) for token in sequence]
        positions = [torch.arange(len(tokens)) for tokens in states] + positions
        layout.capture = []
        base = layout.state_tokens
    else:
        ids = [token for block in blocks for token in block]
        layout.past = iter(
            [[entry[layer] for entry in cached] for layer in range(len(model.layers))]
        )
        base = 0
    hidden = model.forward_branches(
        model.embed_tokens(torch.tensor([ids], device=device)),
        torch.cat(positions).expand(3, -1).to(device),
        layout,
    )
    for slot, index in enumerate(order):
        end = base + layout.cu_blocks_host[slot + 1] - 1
        if batch.readouts is None:
            out[index] = hidden[0, end : end + 1]
        else:
            out[index] = hidden[0, [end - offset for offset in batch.readouts[index]]]
    if layout.capture is None:
        return None
    if len(layout.capture) != len(model.layers):
        raise RuntimeError(
            f"captured {len(layout.capture)} of {len(model.layers)} layers' states"
        )
    return [tuple(layer[n] for layer in layout.capture) for n in range(len(states))]


def branch_cached(
    model: Qwen3_5Backbone,
    batch: BranchBatch,
    device: torch.device,
    cache: LRUCache[EncodedState],
) -> torch.Tensor:
    """Missed states run the packed branched forward and keep what it computed for them; hit
    states run all their blocks in one blocks-only forward over the cached entries."""
    by_state: dict[tuple[int, ...], list[int]] = {}
    for index, owner in enumerate(batch.owners):
        by_state.setdefault(tuple(batch.states[owner]), []).append(index)
    hits: dict[tuple[int, ...], EncodedState] = {}
    misses: list[tuple[int, ...]] = []
    for tokens in by_state:
        entry = cache.get(tokens)
        if entry is None:
            misses.append(tokens)
        else:
            hits[tokens] = entry
    out: dict[int, torch.Tensor] = {}
    if misses:
        captured = _branched(
            model, batch, misses, [by_state[t] for t in misses], device, out, None
        )
        assert captured is not None
        for tokens, entry in zip(misses, captured, strict=True):
            cache.put(tokens, entry, state_bytes(entry))
    if hits:
        states = list(hits)
        _branched(
            model,
            batch,
            states,
            [by_state[t] for t in states],
            device,
            out,
            [hits[t] for t in states],
        )
    return torch.cat([out[i] for i in range(len(batch.blocks))])
