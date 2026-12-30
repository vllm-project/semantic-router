"""Mixed-precision Muse checkpoint planning from resolved family metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import torch

from ....distributed.collectives import MAX_TAG
from .adapters import BranchAdapter
from .budget import RankBudget
from .index import TensorIndex, TensorInfo, inspect_headers
from .layout import RankPlan, Segment, ShardPlan, Split, Weight, compile_layout
from .muse import muse_layout


class AdapterSource(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def file(self) -> str: ...

    @property
    def rank(self) -> int: ...

    @property
    def alpha(self) -> float: ...

    @property
    def targets(self) -> tuple[str, ...]: ...

    def keys(self, projection: str) -> tuple[str, str]: ...


class OutputSource(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def file(self) -> str: ...

    @property
    def key(self) -> str: ...

    @property
    def shape(self) -> tuple[int, ...]: ...


class MuseSource(Protocol):
    """The family owns file names, the release identity and readout semantics."""

    @property
    def config(self) -> Mapping[str, Any]: ...

    @property
    def digest(self) -> str: ...

    @property
    def files(self) -> Mapping[str, tuple[Path, str]]: ...

    @property
    def backbone(self) -> Mapping[str, str]: ...

    @property
    def prefix(self) -> str: ...

    @property
    def adapters(self) -> tuple[AdapterSource, ...]: ...

    @property
    def heads(self) -> tuple[OutputSource, ...]: ...

    def validate(self) -> None: ...

    def bind_heads(
        self, targets: Mapping[str, torch.Tensor], device: torch.device
    ) -> object: ...


@dataclass(frozen=True)
class MuseCheckpoint:
    source: MuseSource
    index: TensorIndex
    plan: ShardPlan
    package_digest: str

    def validate(self) -> None:
        self.source.validate()
        if self.source.digest != self.package_digest:
            raise ValueError("Muse package differs from the compiled checkpoint")


def plan_muse(
    source: MuseSource,
    size: int,
    output_rank: int,
    *,
    full_kv: bool = False,
    gather_rows: bool = False,
) -> MuseCheckpoint:
    """Compile a single inventory, including adapters and output-only heads."""
    source.validate()
    index = inspect_headers(source.files)
    available = {(t.file, t.key): t for t in index.tensors}

    def take(file: str, key: str, dtype: torch.dtype) -> TensorInfo:
        value = available.pop((file, key), None)
        if value is None or value.dtype != dtype:
            raise ValueError(f"missing, repeated or mistyped tensor: {file}:{key}")
        return value

    base = {
        key.removeprefix(source.prefix): take(file, key, torch.bfloat16)
        for key, file in source.backbone.items()
    }
    adapters = []
    for adapter in source.adapters:
        pairs = {}
        for path in adapter.targets:
            a, b = adapter.keys(path)
            pairs[path] = (
                take(adapter.file, a, torch.float32),
                take(adapter.file, b, torch.float32),
            )
        adapters.append(BranchAdapter(adapter.name, adapter.rank, adapter.alpha, pairs))
    layout = muse_layout(
        source.config, base, adapters, full_kv=full_kv, gather_rows=gather_rows
    )
    if any(len(f"{b.projection}.lora.{b.adapter}") > MAX_TAG for b in layout.branches):
        raise ValueError("adapter collective tag exceeds the transport limit")
    outputs = []
    for head in source.heads:
        tensor = take(head.file, head.key, torch.float32)
        if tensor.shape != head.shape:
            raise ValueError(f"wrong readout shape: {head.name}")
        outputs.append(Weight(head.name, (Segment(tensor, Split.OWNER),)))
    if available or not outputs:
        raise ValueError("incomplete Muse tensor inventory")
    layout = replace(layout, weights=layout.weights + tuple(outputs))
    plan = compile_layout(layout, index, size, output_rank)
    return MuseCheckpoint(source, index, plan, source.digest)


def load_budget(rank: RankPlan, reserve_bytes: int) -> RankBudget:
    """Include FP32 RoPE frequencies, in addition to distinct planned storage."""
    if rank.heads is None:
        raise ValueError("missing Muse attention layout")
    budget = rank.budget(reserve_bytes=reserve_bytes)
    frequencies = ((rank.heads.head_dim + 1) // 2) * torch.float32.itemsize
    return replace(budget, resident_bytes=budget.resident_bytes + frequencies)
