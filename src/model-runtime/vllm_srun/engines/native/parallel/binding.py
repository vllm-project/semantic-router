"""Map native model parameters to the same plan at declaration and binding time."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from ..models.branch_lora import BranchLinear, Route
from .index import TensorInfo
from .layout import MATRIX_NDIM, Heads, ModelLayout, RankPlan, Segment, Split, Weight
from .linear import (
    ColumnParallelLinear,
    RoutedColumnLinear,
    RoutedRowLinear,
    RowParallelLinear,
    TPGroup,
)
from .weights import validate_targets

Projections = Mapping[str, tuple[Split, int]]


def attention_heads(config: Mapping[str, Any]) -> Heads:
    return Heads.resolve(
        hidden=config["hidden_size"],
        query=config["num_attention_heads"],
        kv=config["num_key_value_heads"],
        head_dim=config.get("head_dim"),
    )


def local_config(config: Mapping[str, Any], plan: RankPlan) -> dict[str, Any]:
    """Resolve d globally. The native module derives its GQA ratio locally."""
    heads = plan.heads
    if heads is None or heads != attention_heads(config).local(plan.rank, plan.size):
        raise ValueError("attention geometry disagrees with the rank plan")
    return {
        **config,
        "head_dim": heads.head_dim,
        "num_attention_heads": heads.query_count,
        "num_key_value_heads": heads.kv_count,
    }


def _partition(name: str, projections: Projections) -> tuple[Split, int]:
    path, _, field = name.rpartition(".")
    if path not in projections:
        return Split.REPLICATE, 0
    split, axis = projections[path]
    if split is Split.OWNER:
        raise ValueError("a shared projection cannot run only on the output rank")
    if field == "weight":
        return split, axis
    if field == "bias":
        # A row projection adds the whole bias after summing its partials.
        return (Split.REPLICATE if axis else split), 0
    raise ValueError(f"unknown projection parameter: {name}")


def describe(
    module: nn.Module,
    projections: Projections,
    sources: Mapping[str, TensorInfo],
    heads: Heads | None = None,
) -> ModelLayout:
    """The caller resolves checkpoint names. The global meta model defines shapes."""
    linears = {n for n, m in module.named_modules() if isinstance(m, nn.Linear)}
    if linears != projections.keys():
        raise ValueError("projection map does not cover the model")
    parameters = dict(module.named_parameters())
    if parameters.keys() != sources.keys():
        raise ValueError("checkpoint parameter names do not match the model")
    weights = []
    for name, param in parameters.items():
        source = sources[name]
        if param.shape != source.shape:
            raise ValueError(f"wrong global shape for {name}")
        split, axis = _partition(name, projections)
        weights.append(Weight(name, (Segment(source, split),), axis))
    return ModelLayout(tuple(weights), heads)


def bind(
    module: nn.Module,
    projections: Projections,
    plan: RankPlan,
    targets: Mapping[str, torch.Tensor],
    group: TPGroup,
    *,
    route: Route | None = None,
    layers: Mapping[str, int] | None = None,
) -> None:
    """Install local parameters and optional branch factors by reference."""
    if (group.rank, group.size) != (plan.rank, plan.size):
        raise ValueError("wrong TP group for local plan")
    specs = {w.name: w for w in plan.weights}
    factors = {key for b in plan.branches for key in (b.a, b.b)}
    if specs.keys() != dict(module.named_parameters()).keys() | factors:
        raise ValueError("local parameter set disagrees with the plan")
    if plan.branches and (route is None or layers is None):
        raise ValueError("planned adapters require a route and layer indices")
    if any(b.projection not in projections for b in plan.branches):
        raise ValueError("adapter requires a declared projection")
    if not factors.issubset(targets):
        raise ValueError("missing local branch factors")
    # Builders may provide storage directly. Check the plan before mutating the model.
    validate_targets(targets, plan)
    state = {}
    for name, param in module.named_parameters():
        spec = specs[name]
        split, axis = _partition(name, projections)
        if (
            spec.shape != param.shape
            or axis != spec.axis
            or len(spec.copies) != 1
            or spec.copies[0].split is not split
        ):
            raise ValueError(f"incompatible local parameter: {name}")
        # Replicated KV outputs are valid for local attention. Summing the
        # same input shard on several ranks would also multiply its LoRA delta.
        if (
            axis == 1
            and split is Split.KV
            and (plan.heads is None or plan.heads.kv_replicas != 1)
        ):
            raise ValueError(f"row reduction requires distinct KV shards: {name}")
        state[name] = targets[name]
    module.requires_grad_(False)
    module.load_state_dict(state, assign=True)
    for name, (split, axis) in projections.items():
        base = module.get_submodule(name)
        if not isinstance(base, nn.Linear):
            raise ValueError(f"expected dense projection: {name}")
        if split is Split.REPLICATE:
            # Each rank has the full projection, even when stored along axis 1.
            continue
        parent, _, key = name.rpartition(".")
        layer = (
            RowParallelLinear(base, group, name) if axis else ColumnParallelLinear(base)
        )
        setattr(module.get_submodule(parent), key, layer)
    if route is not None and layers is not None:
        _bind_branches(module, plan, targets, route, layers)


def _bind_branches(
    module: nn.Module,
    plan: RankPlan,
    targets: Mapping[str, torch.Tensor],
    route: Route,
    layers: Mapping[str, int],
) -> None:
    wrapped: dict[str, BranchLinear] = {}
    for binding in plan.branches:
        name = binding.projection
        if name not in layers:
            raise ValueError(f"unknown adapter projection: {name}")
        if name not in wrapped:
            base = module.get_submodule(name)
            if isinstance(base, RowParallelLinear):
                wrapper: BranchLinear = RoutedRowLinear(base, route, layers[name])
            elif isinstance(base, ColumnParallelLinear):
                wrapper = RoutedColumnLinear(base, route, layers[name])
            elif isinstance(base, nn.Linear):
                # A replicated output owns every column. Keep the same FP32
                # adapter math under autocast without reducing duplicate work.
                wrapper = RoutedColumnLinear(
                    ColumnParallelLinear(base), route, layers[name]
                )
            else:
                raise ValueError(f"unsupported adapter projection: {name}")
            parent, _, key = name.rpartition(".")
            setattr(module.get_submodule(parent), key, wrapper)
            wrapped[name] = wrapper
        layer = wrapped[name]
        a, b = targets.get(binding.a), targets.get(binding.b)
        if (
            a is None
            or b is None
            or a.dtype != torch.float32
            or b.dtype != torch.float32
            or not a.device == b.device == next(layer.parameters()).device
            or a.ndim != MATRIX_NDIM
            or a.shape[1] != layer.in_features
            or b.shape != (layer.out_features, a.shape[0])
            or binding.adapter in layer.factors
        ):
            raise ValueError(f"incompatible local branch factors: {name}")
        layer.add(binding.adapter, a, b, binding.scale)
