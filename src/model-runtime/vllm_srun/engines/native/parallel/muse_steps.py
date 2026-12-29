"""One packed Muse text forward. Only token IDs travel, never a rank's KV."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from itertools import chain

import torch

from ..models.branch import Branches, Context
from ..models.muse_glimmer import MuseGlimmerBackbone

_HEADER = struct.Struct("!4sIII")
_MAGIC = b"MUS1"
# Bounds for this CPU codec, independent of scheduler and per-rank memory limits.
_MAX_TOKENS = 65_536
_MAX_BLOCKS = 4_096
_MAX_BYTES = _HEADER.size + 4 * (_MAX_TOKENS + _MAX_BLOCKS)
_ID_LIMIT = 1 << 32


@dataclass(frozen=True, slots=True)
class MuseInput:
    """Question blocks over one new prefix or one committed text context."""

    prefix: tuple[int, ...]
    blocks: tuple[tuple[int, ...], ...]
    context_length: int = 0

    max_tokens = _MAX_TOKENS
    max_blocks = _MAX_BLOCKS

    @property
    def token_count(self) -> int:
        """New rows only. Kept keys participate in attention, not projection."""
        return len(self.prefix) + sum(map(len, self.blocks))

    def validate(self, vocab_size: int) -> None:
        if (
            not isinstance(self.prefix, tuple)
            or not isinstance(self.blocks, tuple)
            or not 0 < len(self.blocks) <= _MAX_BLOCKS
            or any(not isinstance(b, tuple) or not b for b in self.blocks)
            or type(self.context_length) is not int
            or self.context_length < 0
            or bool(self.prefix) == bool(self.context_length)
            or self.token_count + self.context_length > _MAX_TOKENS
        ):
            raise ValueError("invalid Muse prefix, blocks or context length")
        limit = min(vocab_size, _ID_LIMIT)
        ids = chain(self.prefix, *self.blocks)
        if any(type(token) is not int or not 0 <= token < limit for token in ids):
            raise ValueError("invalid Muse token ID")

    def to_bytes(self) -> bytes:
        self.validate(_ID_LIMIT)
        header = _HEADER.pack(
            _MAGIC, self.context_length, len(self.prefix), len(self.blocks)
        )
        words = chain(map(len, self.blocks), self.prefix, *self.blocks)
        return header + struct.pack(f"!{len(self.blocks) + self.token_count}I", *words)

    @classmethod
    def from_bytes(cls, data: bytes) -> MuseInput:
        if not _HEADER.size <= len(data) <= _MAX_BYTES:
            raise ValueError("invalid Muse payload length")
        magic, kept, prefix, count = _HEADER.unpack_from(data)
        offset = _HEADER.size + 4 * count
        if magic != _MAGIC or not 0 < count <= _MAX_BLOCKS or offset > len(data):
            raise ValueError("invalid Muse payload header")
        lengths = struct.unpack_from(f"!{count}I", data, _HEADER.size)
        total = prefix + sum(lengths)
        if (
            min(lengths) == 0
            or kept + total > _MAX_TOKENS
            or offset + 4 * total != len(data)
        ):
            raise ValueError("invalid Muse payload dimensions")
        ids = struct.unpack_from(f"!{total}I", data, offset)
        blocks = []
        start = prefix
        for length in lengths:
            blocks.append(ids[start : start + length])
            start += length
        result = cls(ids[:prefix], tuple(blocks), kept)
        result.validate(_ID_LIMIT)
        return result

    @torch.no_grad()
    def forward(
        self, model: MuseGlimmerBackbone, *, context: object | None, save: bool
    ) -> tuple[torch.Tensor, Context | None]:
        """Return the last hidden row of each block and any *new* prefix KV."""
        self.validate(model.embed_tokens.num_embeddings)
        contexts: list[Context] = []
        if self.context_length:
            if (
                save
                or not isinstance(context, Context)
                or context.tokens != self.context_length
                or context.start != self.context_length
            ):
                raise ValueError("incompatible Muse context")
            contexts.append(context)
        elif context is not None:
            raise ValueError("unexpected Muse context")

        device = model.embed_tokens.weight.device
        prefix = len(self.prefix)
        lengths = list(map(len, self.blocks))
        branches = Branches(
            [prefix] if prefix else [],
            lengths,
            [0] * len(lengths),
            model.layout,
            device,
            contexts=[c.tokens for c in contexts],
        )
        # Each block starts immediately after its own prefix, not after its
        # preceding sibling. Kept prefixes occupy positions but no input rows.
        start = prefix + self.context_length
        positions = list(range(prefix))
        for length in lengths:
            positions.extend(range(start, start + length))
        ids = list(chain(self.prefix, *self.blocks))
        embeds = model.embed(torch.tensor([ids], device=device))
        pending = model.new_context(prefix, prefix, embeds.dtype) if save else None
        hidden = model.forward_branches(
            embeds,
            torch.tensor([positions], device=device),
            branches,
            rows=branches.last,
            contexts=contexts,
            keep=[pending] if pending is not None else [],
        )
        return hidden[0].float(), pending
