"""Tensor-parallel construction for Qwen3.5 gated full attention only."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from ..models.qwen3_5 import GatedAttention
from .binding import attention_heads, bind, describe, local_config
from .index import TensorInfo
from .layout import ModelLayout, RankPlan, Split
from .linear import TPGroup

# Each Q head is immediately followed by its own gate. Only the attended
# channels, half the width of q_proj, feed the row-parallel output projection.
_PROJECTIONS = {
    "q_proj": (Split.QUERY_GATE, 0),
    "k_proj": (Split.KV, 0),
    "v_proj": (Split.KV, 0),
    "o_proj": (Split.QUERY, 1),
}


def attention_layout(
    config: Mapping[str, Any], sources: Mapping[str, TensorInfo]
) -> ModelLayout:
    heads = attention_heads(config)
    with torch.device("meta"):
        module = GatedAttention(dict(config))
    return describe(module, _PROJECTIONS, sources, heads)


def build_attention(
    config: Mapping[str, Any],
    plan: RankPlan,
    targets: Mapping[str, torch.Tensor],
    group: TPGroup,
) -> GatedAttention:
    """Keep the native mask, RoPE and cache paths with rank-local head geometry."""
    with torch.device("meta"):
        module = GatedAttention(local_config(config, plan))
    bind(module, _PROJECTIONS, plan, targets, group)
    return module.eval()
