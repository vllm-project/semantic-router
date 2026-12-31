"""Per-rank workspace for the eager FP32 Muse verifier, before any device work."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ....execution.protocol import FP32_BYTES
from ..models.muse_glimmer import SDPAHeadTiles
from .budget import kv_bytes
from .layout import RankPlan
from .muse_steps import MuseInput


@dataclass(frozen=True)
class MuseWorkspace:
    """Bounds for SegmentAttention, not a model context length or a KV budget."""

    hidden: int
    inner: int
    heads: int
    kv_heads: int
    dim: int
    full: bool
    window: int
    adapter_rank: int
    kv_per_token: int
    kv_projection_width: int = 0
    gather_width: int = 0
    head_tiles: SDPAHeadTiles | None = None
    channel_exchange: bool = False

    @classmethod
    def from_plan(cls, config: Mapping[str, Any], plan: RankPlan) -> MuseWorkspace:
        heads = plan.heads
        if heads is None:
            raise ValueError("missing local heads")
        layers = config["layer_types"]
        sliding = "sliding_attention" in layers
        window = int(config["sliding_window"]) if sliding else 0
        if sliding and window <= 0:
            raise ValueError("invalid sliding window")
        shapes = {w.name: w.shape for w in plan.weights}
        gather = any(
            w.axis == 0 and w.name == "layers.0.mlp.down_proj.weight"
            for w in plan.weights
        )
        return cls(
            int(config["hidden_size"]),
            shapes["layers.0.mlp.gate_proj.weight"][0],
            heads.query_count,
            heads.kv_count,
            heads.head_dim,
            any(kind != "sliding_attention" for kind in layers),
            window,
            max((shapes[b.a][0] for b in plan.branches), default=0),
            kv_bytes(
                layers=config["num_hidden_layers"],
                tokens=1,
                kv_heads=heads.kv_count,
                head_dim=heads.head_dim,
                element_bytes=FP32_BYTES,
            ),
            shapes["layers.0.self_attn.k_proj.weight"][0],
            (
                max(
                    int(config["hidden_size"]),
                    shapes["layers.0.self_attn.o_proj.weight"][1],
                    shapes["layers.0.mlp.down_proj.weight"][1],
                )
                if gather
                else 0
            ),
        )

    def score_area(self, data: MuseInput) -> int:
        """Largest single Q x K call per head. States and blocks run in sequence."""
        fresh = len(data.prefix)
        state = fresh + data.context_length
        longest = max(map(len, data.blocks))
        area = 0
        if self.full:
            area = max(fresh * fresh, longest * (state + longest))
        if self.window:
            # Only the state is tiled. A sliding block still builds a dense mask
            # over its own rows and the tail of its state.
            w = self.window
            area = max(
                area,
                min(fresh, w) * min(fresh, 2 * w - 1),
                longest * (min(state, w - 1) + longest),
            )
        return area

    def row_cast_bytes(self, tokens: int) -> int:
        """One FP32 weight and input cast when wide output is unavailable."""
        width = max(self.inner, self.heads * self.dim)
        return (self.hidden + tokens) * width * FP32_BYTES

    def bytes_for(self, data: MuseInput, *others: MuseInput) -> int:
        """Conservative simultaneous storage, independent of kernel fast paths."""
        parts = (data, *others)
        n = sum(part.token_count for part in parts)
        keys = n + sum(part.context_length for part in parts)
        q, kv = self.heads * self.dim, self.kv_heads * self.dim
        # Layer.forward retains inputs, residuals, norms, projections and gated
        # attention while forming the MLP. Include RoPE, copies and reduction
        # outputs. Kept KV is charged separately, concatenated keys here.
        common = n * (8 * self.hidden + 2 * self.dim + 6 * q) + 4 * keys * kv
        if self.kv_projection_width > kv:
            # K and V are projected consecutively. Each temporary survives
            # only until its local heads have been copied into compact storage.
            common += n * self.kv_projection_width
        # Retain the full bound for gathered inputs, outputs and staging.
        # HCCL projection transfers start after SDPA has returned and wait
        # for their last output before the next layer. The score tensors
        # and these buffers are never live together. Keep the CPU verifier's
        # checked SUM copy in its original common allocation.
        exchange = 3 * n * self.gather_width
        if self.channel_exchange:
            exchange += self.hidden * (self.gather_width + 1)
        else:
            common += exchange
            exchange = 0
        # SDPA math can keep scores, probabilities and an isneginf bitmap
        # together. Also allow for mask conversion and GQA expansion of K/V.
        # Branches share projections but never attend to other states.
        cells = max(map(self.score_area, parts))
        copies = self.head_tiles.block_copies if self.head_tiles else 1
        if copies > 1 and self.full:
            # State attention stays local. Each independent rectangular
            # block may use the original head count, bounded by max_scores.
            block_area = max(
                len(b) * (len(part.prefix) + part.context_length + len(b))
                for part in parts
                for b in part.blocks
            )
            cells = max(cells, copies * block_area)
            common += copies * (2 * n * q + 2 * keys * kv)
        scores = cells * self.heads
        if self.head_tiles is not None and scores > self.head_tiles.max_scores:
            scores = self.head_tiles.peak_scores(self.heads, cells)
            # Charge full-width staging for contiguous queries and the
            # assembled output. Mask and GQA bounds below stay full size.
            common += 2 * n * q
        attention = scores * (2 * FP32_BYTES + 1) + cells * 2 * FP32_BYTES
        attention += copies * FP32_BYTES * (2 * keys * q + 2 * n * q)
        # Gate, up projection, activation and product. The row-parallel output
        # and its reduction are included in the common hidden-width buffers.
        mlp = 4 * n * self.inner * FP32_BYTES
        if self.adapter_rank and any(part.routes for part in parts):
            # Routed projections can retain selected rows, partial and reduced
            # low-rank rows, deltas and an out-of-place index_add result.
            width = max(
                self.hidden, self.inner, q, self.kv_projection_width, self.gather_width
            )
            common += n * (4 * width + 2 * self.adapter_rank)
        return common * FP32_BYTES + max(attention, mlp + exchange * FP32_BYTES)
