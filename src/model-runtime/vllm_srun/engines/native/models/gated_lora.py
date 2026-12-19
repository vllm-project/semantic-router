"""Gated LoRA: several adapters on one backbone's Linears, at most one on per row.

A family switches adapters on for some rows of a batch
(``ForwardBatch.adapter``) and leaves the base computation untouched
everywhere else. ``GatedLinear`` computes, in eval mode:

    y = base(x) + ((x.float() @ A.T) @ B.T * alpha / r).to(y.dtype)

on each adapter's rows, and ``torch.where`` keeps ``base(x)`` bit for bit on
the others; with no adapter on (or none this layer holds) it returns
``base(x)`` itself. Each product runs over the whole batch, as a forward with
that adapter alone runs it, so a row's values do not depend on the adapters of
the other rows. Factors stay FP32 whatever the backbone holds, and are
plain tensors, not parameters: the backbone's parameter count, dtype casts
and checkpoint layout are the base's.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path

import torch
from torch import nn

from ....plugins.base import AdapterGate, GatedAdapterSpec


def spread(
    adapter: AdapterGate | tuple[str | None, ...] | None,
) -> tuple[tuple[str, ...], tuple[tuple[bool, ...], ...] | None]:
    """The adapters ``adapter`` switches on, by name, and each one's rows (None: one adapter on every row)."""
    if adapter is None:
        return (), None
    if isinstance(adapter, AdapterGate):
        if adapter.rows is None or all(adapter.rows):
            return (adapter.name,), None
        return (adapter.name,), (adapter.rows,)
    names = tuple(sorted({name for name in adapter if name is not None}))
    if not names or (len(names) == 1 and None not in adapter):
        return names, None
    return names, tuple(tuple(row == name for row in adapter) for name in names)


class Gate(threading.local):
    """The adapters the current thread's forward runs, and the rows each covers.

    A graph cannot build the row masks, so a graphed forward reads them from a
    device buffer instead (``holding``), which each replay rewrites.
    """

    names: tuple[str, ...] = ()
    rows: tuple[tuple[bool, ...], ...] | None = None
    _mask: torch.Tensor | None = None
    _held: torch.Tensor | None = None

    @contextlib.contextmanager
    def on(
        self, adapter: AdapterGate | tuple[str | None, ...] | None
    ) -> Iterator[None]:
        saved = (self.names, self.rows, self._mask)
        self.names, self.rows = spread(adapter)
        self._mask = None
        try:
            yield
        finally:
            self.names, self.rows, self._mask = saved

    @contextlib.contextmanager
    def holding(self, rows: torch.Tensor) -> Iterator[None]:
        """Read the gated rows from ``rows`` (``buffer``'s form) until the block ends."""
        saved = self._held
        self._held = rows
        try:
            yield
        finally:
            self._held = saved

    def buffer(self, batch: int, device: torch.device) -> torch.Tensor:
        """The gated rows as a device tensor ``[adapters, batch]``, every row True when one adapter covers them all."""
        mask = self.mask(batch, device)
        if mask is None:
            return torch.ones(len(self.names), batch, dtype=torch.bool, device=device)
        return mask

    def mask(self, batch: int, device: torch.device) -> torch.Tensor | None:
        """Each adapter's row mask ``[adapters, batch]`` (built once per forward), or None for one adapter on every row."""
        if self._held is not None:
            return self._held
        if self.rows is None:
            return None
        if len(self.rows[0]) != batch:
            raise ValueError(
                f"the adapter gate covers {len(self.rows[0])} rows; the batch has {batch}"
            )
        if self._mask is None or self._mask.device != device:
            self._mask = torch.tensor(self.rows, dtype=torch.bool, device=device)
        return self._mask


class GatedLinear(nn.Module):
    """A Linear with gated LoRA adapters (``GatedAdapterSpec``)."""

    def __init__(self, base: nn.Module, gate: Gate):
        super().__init__()
        self.base = base
        self.gate = gate
        # name -> (A [r, in], B [out, r], scaling); FP32 plain tensors.
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}

    def add(self, name: str, a: torch.Tensor, b: torch.Tensor, scaling: float) -> None:
        self.factors[name] = (a.float(), b.float(), float(scaling))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_delta(x, self.base(x))

    def add_delta(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``y``, the base output for ``x``, plus each gated adapter's update on its own rows."""
        present = [(i, n) for i, n in enumerate(self.gate.names) if n in self.factors]
        if not present:
            return y
        masks = self.gate.mask(y.shape[0], y.device)
        out = y
        for index, name in present:
            a, b, scaling = self.factors[name]
            delta = ((x.float() @ a.T) @ b.T * scaling).to(y.dtype)
            if masks is None:
                return y + delta
            rows = masks[index].view(-1, *([1] * (y.dim() - 1)))
            out = torch.where(rows, y + delta, out)
        return out


def attach_gated(
    backbone: nn.Module,
    adapters: Mapping[str, GatedAdapterSpec],
    gate: Gate,
    device: torch.device,
) -> dict[str, int]:
    """Wrap every Linear an adapter names and load its factors onto ``device``; returns modules per adapter."""
    from safetensors.torch import load_file

    counts = {}
    for name, spec in adapters.items():
        tensors = load_file(str(Path(spec.weight_file)))
        modules = sorted({key.rsplit(".", 1)[0] for key in tensors})
        if len(tensors) != 2 * len(modules):
            raise ValueError(f"adapter {name}: unpaired A / B tensors")
        for module in modules:
            parent_path, _, attr = module.rpartition(".")
            parent = backbone.get_submodule(parent_path)
            layer = getattr(parent, attr)
            if not isinstance(layer, GatedLinear):
                if not isinstance(layer, nn.Linear):
                    raise ValueError(f"adapter {name}: {module} is not a Linear layer")
                layer = GatedLinear(layer, gate)
                setattr(parent, attr, layer)
            base = layer.base
            a, b = tensors[f"{module}.A"], tensors[f"{module}.B"]
            if a.shape != (spec.rank, base.in_features) or b.shape != (
                base.out_features,
                spec.rank,
            ):
                raise ValueError(f"adapter {name}: factor shapes do not fit {module}")
            layer.add(name, a.to(device), b.to(device), spec.alpha / spec.rank)
        counts[name] = len(modules)
    return counts
