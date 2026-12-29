"""Rank-local Muse text backbone for dynamic packed branches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from ..models.branch_lora import Route
from ..models.muse_glimmer import MuseGlimmerBackbone
from .adapters import BranchAdapter, with_adapters
from .binding import attention_heads, bind, describe, local_config
from .index import TensorIndex, TensorInfo
from .layout import ModelLayout, RankPlan, Split
from .linear import TPGroup
from .weights import Receipt, allocate, load_into

_PROJECTIONS = {
    "self_attn.q_proj": (Split.QUERY, 0),
    "self_attn.gate_proj": (Split.QUERY, 0),
    "self_attn.k_proj": (Split.KV, 0),
    "self_attn.v_proj": (Split.KV, 0),
    "self_attn.o_proj": (Split.QUERY, 1),
    "mlp.gate_proj": (Split.CHANNEL, 0),
    "mlp.up_proj": (Split.CHANNEL, 0),
    "mlp.down_proj": (Split.CHANNEL, 1),
}


def _projections(config: Mapping[str, Any]) -> dict[str, tuple[Split, int]]:
    return {
        f"layers.{i}.{name}": spec
        for i in range(config["num_hidden_layers"])
        for name, spec in _PROJECTIONS.items()
    }


def muse_layout(
    config: Mapping[str, Any],
    sources: Mapping[str, TensorInfo],
    adapters: Sequence[BranchAdapter] = (),
) -> ModelLayout:
    """Describe a full backbone without materializing global weights."""
    heads = attention_heads(config)
    with torch.device("meta"):
        module = MuseGlimmerBackbone(dict(config))
    layout = describe(module, _projections(config), sources, heads)
    return with_adapters(layout, adapters)


def build_muse(
    config: Mapping[str, Any],
    plan: RankPlan,
    targets: Mapping[str, torch.Tensor],
    group: TPGroup,
    route: Route | None = None,
) -> MuseGlimmerBackbone:
    """Keep native norms, residuals, branch masks and local KV cache ownership."""
    local = local_config(config, plan)
    inner = next(
        (w.shape[0] for w in plan.weights if w.name == "layers.0.mlp.gate_proj.weight"),
        None,
    )
    if inner is None or inner * plan.size != config["intermediate_size"]:
        raise ValueError("intermediate width disagrees with the rank plan")
    local["intermediate_size"] = inner
    with torch.device("meta"):
        module = MuseGlimmerBackbone(local)
    projections = _projections(config)
    layers = {path: int(path.split(".")[1]) for path in projections}
    bind(module, projections, plan, targets, group, route=route, layers=layers)
    # Nonpersistent RoPE tables are computed once, outside the meta context.
    module.computed_buffers()
    module.inv_freq = module.inv_freq.to(module.embed_tokens.weight.device)
    return module.eval()


@dataclass(frozen=True)
class LoadedMuse:
    model: MuseGlimmerBackbone
    route: Route
    outputs: Mapping[str, torch.Tensor]
    receipt: Receipt


def load_muse(
    config: Mapping[str, Any],
    index: TensorIndex,
    plan: RankPlan,
    device: torch.device,
    group: TPGroup,
) -> LoadedMuse:
    """Write once, then give each binder only the targets it owns."""
    targets = allocate(plan, device)
    receipt = load_into(targets, index, plan)
    # OWNER tensors are readouts. Keep them in the full receipt and budget,
    # but never relax the exact parameter check in the backbone binder.
    shared = tuple(w for w in plan.weights if w.copies[0].split != Split.OWNER)
    tensors = {name: targets.pop(name) for w in shared for name in (w.name, *w.aliases)}
    route = Route()
    model = build_muse(config, replace(plan, weights=shared), tensors, group, route)
    return LoadedMuse(model, route, targets, receipt)
