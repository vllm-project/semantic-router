"""Rank-local Muse text backbone for dynamic packed branches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn

from ..models.branch_lora import Route
from ..models.muse_glimmer import MuseGlimmerBackbone
from .adapters import BranchAdapter, with_adapters
from .binding import attention_heads, bind, describe, local_config
from .index import TensorIndex, TensorInfo
from .layout import LocalHeads, ModelLayout, RankPlan, Split
from .linear import GatheredColumnLinear, TPGroup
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


def _projections(
    config: Mapping[str, Any], full_kv: bool, gather_rows: bool
) -> dict[str, tuple[Split, int]]:
    projections = {}
    for i in range(config["num_hidden_layers"]):
        for name, (split, axis) in _PROJECTIONS.items():
            path = f"layers.{i}.{name}"
            if full_kv and split is Split.KV:
                projections[path] = (Split.REPLICATE, axis)
            elif gather_rows and axis == 1:
                projections[path] = (Split.CHANNEL, 0)
            else:
                projections[path] = (split, axis)
    return projections


def muse_layout(
    config: Mapping[str, Any],
    sources: Mapping[str, TensorInfo],
    adapters: Sequence[BranchAdapter] = (),
    *,
    full_kv: bool = False,
    gather_rows: bool = False,
) -> ModelLayout:
    """Describe a full backbone without materializing global weights."""
    heads = attention_heads(config)
    with torch.device("meta"):
        module = MuseGlimmerBackbone(dict(config))
    # Replicate before describing the adapters so B, bias, the load budget and
    # the worker receipts all follow the same full-width projection.
    projections = _projections(config, full_kv, gather_rows)
    layout = describe(module, projections, sources, heads)
    return with_adapters(layout, adapters)


class _LocalKV(nn.Module):
    """Preserve the full dot-product geometry, then keep only the owned heads."""

    def __init__(self, projection: nn.Module, heads: LocalHeads) -> None:
        super().__init__()
        self.projection = projection
        self.start = heads.kv_start * heads.head_dim
        self.width = heads.kv_count * heads.head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Route LoRA at full width too. Copy even a single row, where a
        # contiguous narrow could otherwise retain the entire projection.
        output: torch.Tensor = self.projection(x)
        return output.narrow(-1, self.start, self.width).clone(
            memory_format=torch.contiguous_format
        )


def build_muse(
    config: Mapping[str, Any],
    plan: RankPlan,
    targets: Mapping[str, torch.Tensor],
    group: TPGroup,
    route: Route | None = None,
) -> MuseGlimmerBackbone:
    """Keep native norms, residuals, branch masks and local KV cache ownership."""
    local = local_config(config, plan)
    specs = {w.name: w for w in plan.weights}
    gate = specs.get("layers.0.mlp.gate_proj.weight")
    if gate is None or gate.shape[0] * plan.size != config["intermediate_size"]:
        raise ValueError("intermediate width disagrees with the rank plan")
    local["intermediate_size"] = gate.shape[0]
    key_spec = specs.get("layers.0.self_attn.k_proj.weight")
    down = specs.get("layers.0.mlp.down_proj.weight")
    if key_spec is None or not key_spec.copies or down is None:
        raise ValueError("missing Muse projection in rank plan")
    full_kv = key_spec.copies[0].split is Split.REPLICATE
    gather_rows = down.axis == 0
    projections = _projections(config, full_kv, gather_rows)
    reshaped = {
        path: split
        for path, (split, _) in projections.items()
        if split is Split.REPLICATE
        or (gather_rows and path.endswith((".o_proj", ".down_proj")))
    }
    with torch.device("meta"):
        module = MuseGlimmerBackbone(local)
        # Keep the attention geometry local. Derive shapes independently of
        # the checkpoint so bind() still checks each weight and bias.
        for path, split in reshaped.items():
            parent, _, key = path.rpartition(".")
            base = module.get_submodule(path)
            assert isinstance(base, nn.Linear)
            if split is Split.REPLICATE:
                columns = base.in_features
                rows = config["num_key_value_heads"] * local["head_dim"]
            else:
                columns = base.in_features * plan.size
                rows = base.out_features // plan.size
            projection = nn.Linear(columns, rows, bias=base.bias is not None)
            setattr(module.get_submodule(parent), key, projection)
    layers = {path: int(path.split(".")[1]) for path in projections}
    bind(module, projections, plan, targets, group, route=route, layers=layers)
    for path, split in reshaped.items():
        parent, _, key = path.rpartition(".")
        bound = module.get_submodule(path)
        assert plan.heads is not None  # Checked by local_config.
        wrapped = (
            _LocalKV(bound, plan.heads)
            if split is Split.REPLICATE
            else GatheredColumnLinear(bound, group, path)
        )
        setattr(module.get_submodule(parent), key, wrapped)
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
