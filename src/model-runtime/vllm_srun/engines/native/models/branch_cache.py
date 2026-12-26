"""Continue text question blocks from a model's cached attention and delta states."""

from __future__ import annotations

from typing import cast

import torch

from ....cache import LRUCache
from ....plugins.base import BranchBatch
from .branch import Branches
from .qwen3_5 import Qwen3_5Backbone, Qwen3_5Layer
from .qwen3_5_decode import LayerState

EncodedState = tuple[LayerState, ...]


class StateCache(LRUCache[EncodedState]):
    """Check the per-state budget before any layer copies a snapshot."""

    def __init__(self, model: Qwen3_5Backbone, max_bytes: int) -> None:
        super().__init__(max_bytes)
        width = model.embed_tokens.weight.element_size()
        self.fixed_bytes = self.bytes_per_token = 0
        for item in model.layers:
            layer = cast(Qwen3_5Layer, item)
            if layer.kind == "full_attention":
                self.bytes_per_token += 2 * layer.self_attn.k_proj.out_features * width
            else:
                delta = layer.linear_attn
                # The convolution tail uses activation precision, the delta state FP32.
                self.fixed_bytes += delta.conv_dim * delta.conv_kernel_size * width
                self.fixed_bytes += (
                    delta.num_v_heads * delta.head_k_dim * delta.head_v_dim * 4
                )

    def fits(self, tokens: int) -> bool:
        return self.fixed_bytes + tokens * self.bytes_per_token <= self.max_bytes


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
    capture: list[int] | None = None,
) -> list[EncodedState] | None:
    """One branched forward over ``states`` and their blocks; with ``cached``, the blocks alone.

    On a miss, only the selected states are captured, in index order.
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
        if capture:
            layout.capture_indices = capture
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
    return [
        tuple(layer[n] for layer in layout.capture)
        for n in range(len(layout.capture_indices))
    ]


def branch_cached(
    model: Qwen3_5Backbone,
    batch: BranchBatch,
    device: torch.device,
    cache: StateCache,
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
        keep = [i for i, tokens in enumerate(misses) if cache.fits(len(tokens))]
        captured = _branched(
            model, batch, misses, [by_state[t] for t in misses], device, out, None, keep
        )
        if captured is not None:
            for index, entry in zip(keep, captured, strict=True):
                cache.put(misses[index], entry, state_bytes(entry))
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
