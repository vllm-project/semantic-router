"""One packed Muse text forward. Only token IDs travel, never a rank's KV."""

from __future__ import annotations

import struct
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain

import torch

from ..models.branch import Branches, Context
from ..models.branch_lora import Route
from ..models.muse_glimmer import MuseGlimmerBackbone

_HEADER = struct.Struct("!4sIII")
_MAGIC = b"MUS1"
_ROUTED = b"MUS2"
# Bounds for this host codec, independent of scheduler and per-rank memory limits.
_MAX_TOKENS = 65_536
_MAX_BLOCKS = 4_096
_MAX_BYTES = _HEADER.size + 4 * (_MAX_TOKENS + 2 * _MAX_BLOCKS)
_ID_LIMIT = 1 << 32


@dataclass(frozen=True, slots=True)
class MuseInput:
    """Question blocks over one new prefix or one committed text context."""

    prefix: tuple[int, ...]
    blocks: tuple[tuple[int, ...], ...]
    context_length: int = 0
    # One-based adapter indices in the agreed plan. Zero leaves a block plain.
    routes: tuple[int, ...] = ()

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
            or not isinstance(self.routes, tuple)
            or (self.routes and len(self.routes) != len(self.blocks))
            or any(type(r) is not int or not 0 <= r < _ID_LIMIT for r in self.routes)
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
            _ROUTED if self.routes else _MAGIC,
            self.context_length,
            len(self.prefix),
            len(self.blocks),
        )
        words = chain(map(len, self.blocks), self.routes, self.prefix, *self.blocks)
        n = len(self.blocks) + len(self.routes) + self.token_count
        return header + struct.pack(f"!{n}I", *words)

    @classmethod
    def from_bytes(cls, data: bytes) -> MuseInput:
        if not _HEADER.size <= len(data) <= _MAX_BYTES:
            raise ValueError("invalid Muse payload length")
        magic, kept, prefix, count = _HEADER.unpack_from(data)
        end = _HEADER.size + 4 * count
        offset = end + (4 * count if magic == _ROUTED else 0)
        if (
            magic not in (_MAGIC, _ROUTED)
            or not 0 < count <= _MAX_BLOCKS
            or offset > len(data)
        ):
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
        routes = struct.unpack_from(f"!{count}I", data, end) if end != offset else ()
        result = cls(ids[:prefix], tuple(blocks), kept, routes)
        result.validate(_ID_LIMIT)
        return result

    def adapter_rows(
        self, names: tuple[str, ...], device: torch.device
    ) -> dict[str, torch.Tensor]:
        # A resumed prefix contributes no physical rows to this forward.
        if not self.routes:
            return {}
        rows: dict[str, list[int]] = {}
        start = len(self.prefix)
        for route, block in zip(self.routes, self.blocks, strict=True):
            end = start + len(block)
            if route:
                rows.setdefault(names[route - 1], []).extend(range(start, end))
            start = end
        return {
            name: torch.tensor(indices, device=device) for name, indices in rows.items()
        }

    @torch.no_grad()
    def forward(
        self,
        model: MuseGlimmerBackbone,
        *,
        context: object | None,
        save: bool,
        route: Route | None = None,
        names: tuple[str, ...] = (),
    ) -> tuple[torch.Tensor, Context | None]:
        """Return the last hidden row of each block and any *new* prefix KV."""
        self.validate(model.embed_tokens.num_embeddings)
        if self.routes and (route is None or max(self.routes) > len(names)):
            raise ValueError("unbound Muse adapter route")
        contexts: list[Context] = []
        if self.context_length:
            weight = model.embed_tokens.weight
            expected = (
                len(model.layers),
                self.context_length,
                model.config["num_key_value_heads"],
                model.head_dim,
            )
            if (
                save
                or not isinstance(context, Context)
                or any(
                    t.shape != expected
                    or t.dtype != weight.dtype
                    or t.device != weight.device
                    for t in (context.keys, context.values)
                )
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
        routing = (
            route.on(self.adapter_rows(names, device), self.token_count)
            if route is not None
            else nullcontext()
        )
        with routing:
            hidden = model.forward_branches(
                embeds,
                torch.tensor([positions], device=device),
                branches,
                rows=branches.last,
                contexts=contexts,
                keep=[pending] if pending is not None else [],
            )
        return hidden[0].float(), pending
