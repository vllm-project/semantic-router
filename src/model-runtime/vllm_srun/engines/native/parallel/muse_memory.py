"""Per-rank workspace for the eager FP32 Muse verifier, before any device work."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ....execution.protocol import FP32_BYTES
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

    def row_cast_bytes(self, tokens: int, element_bytes: int) -> int:
        """Temporary casts for a row product without native wide output."""
        width = max(self.inner, self.heads * self.dim)
        weight = self.hidden * width
        per_token = width
        if element_bytes > FP32_BYTES:
            # The CPU verifier also casts A or B and holds both the local
            # and reduced rows. Only one weight is widened at a time.
            weight = max(weight, self.adapter_rank * max(width, self.hidden))
            per_token += 2 * max(self.hidden, self.adapter_rank)
        return (weight + tokens * per_token) * element_bytes

    def bytes_for(self, data: MuseInput) -> int:
        """Conservative simultaneous storage, independent of kernel fast paths."""
        n = data.token_count
        keys = n + data.context_length
        q, kv = self.heads * self.dim, self.kv_heads * self.dim
        # Layer.forward retains inputs, residuals, norms, projections and gated
        # attention while forming the MLP. Include RoPE, copies and reduction
        # outputs. Kept KV is charged separately, concatenated keys here.
        common = n * (8 * self.hidden + 2 * self.dim + 6 * q) + 4 * keys * kv
        # SDPA math can keep scores, probabilities and an isneginf bitmap
        # together. Also allow for mask conversion and GQA expansion of K/V.
        cells = self.score_area(data)
        attention = cells * ((2 * FP32_BYTES + 1) * self.heads + 2 * FP32_BYTES)
        attention += FP32_BYTES * (2 * keys * q + 2 * n * q)
        # Gate, up projection, activation and product. The row-parallel output
        # and its reduction are included in the common hidden-width buffers.
        mlp = 4 * n * self.inner * FP32_BYTES
        if data.routes and self.adapter_rank:
            # Routed projections can retain selected rows, partial and reduced
            # low-rank rows, deltas and an out-of-place index_add result.
            width = max(self.hidden, self.inner, q)
            common += n * (4 * width + 2 * self.adapter_rank)
        return common * FP32_BYTES + max(attention, mlp)
