"""Continue text question blocks from a model's cached attention and delta states."""

from __future__ import annotations

from typing import cast

import torch

from ....cache import LRUCache
from ....plugins.base import BranchBatch
from .branch import CAUSAL, PREFIX_BIDIR
from .common import ALL_KEYS, AllKeys
from .qwen3_5 import Qwen3_5Backbone, Qwen3_5Layer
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


def encode_state(
    model: Qwen3_5Backbone, tokens: tuple[int, ...], device: torch.device
) -> EncodedState:
    """Read just the state, saving each layer's rotary K/V or convolution and delta state."""
    assert model.kernels is not None
    ids = torch.tensor([tokens], device=device, dtype=torch.long)
    hidden = model.embed_tokens(ids)
    positions = torch.arange(len(tokens), device=device)[None, None].expand(3, 1, -1)
    rotary = model.rotary_emb(hidden, positions)
    mask = ALL_KEYS if model.layout == PREFIX_BIDIR else None
    layers = []
    for layer in model.layers:
        hidden, state = cast(Qwen3_5Layer, layer).forward_cached(
            hidden, rotary, mask, None, model.kernels, None
        )
        layers.append(state)
    return tuple(layers)


def answer_blocks(
    model: Qwen3_5Backbone,
    blocks: list[list[int]],
    prefix_length: int,
    state: EncodedState,
    device: torch.device,
) -> torch.Tensor:
    """Run equal-length question blocks, each independently from the same prefix."""
    assert model.kernels is not None
    ids = torch.tensor(blocks, device=device, dtype=torch.long)
    rows, length = ids.shape
    hidden = model.embed_tokens(ids)
    positions = torch.arange(prefix_length, prefix_length + length, device=device)
    rotary = model.rotary_emb(hidden, positions[None, None].expand(3, rows, -1))
    mask: torch.Tensor | AllKeys = ALL_KEYS
    if model.layout == CAUSAL and length > 1:
        keys = torch.arange(prefix_length + length, device=device)
        mask = keys[None] <= positions[:, None]
    for layer, (first, second) in zip(model.layers, state, strict=True):
        # Expand is read-only. KV concatenation and the delta rule's output own their storage.
        past = (
            first.expand(rows, *first.shape[1:]),
            second.expand(rows, *second.shape[1:]),
        )
        hidden, _ = cast(Qwen3_5Layer, layer).forward_cached(
            hidden, rotary, mask, None, model.kernels, past, question_block=True
        )
    normed: torch.Tensor = model.norm(hidden)
    return normed


def branch_cached(
    model: Qwen3_5Backbone,
    batch: BranchBatch,
    device: torch.device,
    cache: LRUCache[EncodedState],
) -> torch.Tensor:
    """Read each distinct text state once, and return question readouts in caller order."""
    groups: dict[tuple[int, ...], dict[int, list[int]]] = {}
    for index, (owner, block) in enumerate(
        zip(batch.owners, batch.blocks, strict=True)
    ):
        tokens = tuple(batch.states[owner])
        groups.setdefault(tokens, {}).setdefault(len(block), []).append(index)
    out: dict[int, torch.Tensor] = {}
    for tokens, widths in groups.items():
        encoded = cache.get(tokens)
        if encoded is None:
            encoded = encode_state(model, tokens, device)
            cache.put(tokens, encoded, state_bytes(encoded))
        for indices in widths.values():
            hidden = answer_blocks(
                model, [batch.blocks[i] for i in indices], len(tokens), encoded, device
            )
            for row, index in enumerate(indices):
                if batch.readouts is None:
                    out[index] = hidden[row, -1:]
                else:
                    out[index] = hidden[
                        row, [-1 - offset for offset in batch.readouts[index]]
                    ]
    return torch.cat([out[i] for i in range(len(batch.blocks))])
