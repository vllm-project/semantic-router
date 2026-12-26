"""Gated LoRA: several adapters on one backbone's Linears, routed per row in a single forward.

A family switches one adapter on for some rows of a batch (``AdapterGate(name, rows)``)
or routes each row to its own adapter in one pass (``AdapterGate(per_row=...)``) and
leaves the base computation untouched everywhere else. ``GatedLinear`` computes, in eval mode:

    y = base(x) + ((x.float() @ A.T) @ B.T * alpha / r).to(y.dtype)

on each active adapter's rows (with ``A.T`` and ``B.T * scaling`` precomputed once at
load time, FP32 input slices cached across sibling projections that read the same ``x``,
and 2D ``torch.mm`` applied only to active row slices), keeping ``base(x)`` untouched on
base rows; with no adapter on (or none this layer holds) it returns ``base(x)`` itself.
Factors stay FP32 whatever the backbone holds, and are plain tensors, not parameters:
the backbone's parameter count, dtype casts and checkpoint layout are the base's.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path

import torch
from torch import nn

from ....plugins.base import AdapterGate, GatedAdapterSpec


def _row_selector(
    indices: list[int], batch: int, device: torch.device
) -> torch.Tensor | slice | None:
    """Compact row selector: ``None`` for all rows, ``slice`` for contiguous runs, else index tensor."""
    count = len(indices)
    if count == batch:
        return None
    if indices[-1] - indices[0] + 1 == count:
        return slice(indices[0], indices[-1] + 1)
    return torch.tensor(indices, dtype=torch.long, device=device)


class Gate(threading.local):
    """The adapter(s) the current thread's forward runs, and the rows each covers.

    A graph cannot build the row selectors, so a graphed forward reads them from
    device buffers instead (``holding``), which each replay rewrites.
    """

    name: str | None = None
    rows: tuple[bool, ...] | None = None
    per_row: tuple[str | None, ...] | None = None
    _mask: torch.Tensor | None = None
    _groups: tuple[tuple[str, torch.Tensor | slice | None], ...] | None = None
    _groups_key: tuple[int, torch.device] | None = None
    _held: tuple[tuple[str, torch.Tensor], ...] | None = None
    _cached_x: torch.Tensor | None = None
    _cached_x_version: int = -1
    _cached_full: torch.Tensor | None = None
    _cached_rows_2d: dict[object, torch.Tensor] | None = None

    @contextlib.contextmanager
    def on(self, adapter: AdapterGate | None) -> Iterator[None]:
        saved = (
            self.name,
            self.rows,
            self.per_row,
            self._mask,
            self._groups,
            self._groups_key,
            self._cached_x,
            self._cached_x_version,
            self._cached_full,
            self._cached_rows_2d,
        )
        if adapter is None:
            self.name = None
            self.rows = None
            self.per_row = None
        elif adapter.per_row is not None:
            self.name = None
            self.rows = None
            self.per_row = adapter.per_row
        else:
            self.name = adapter.name
            self.rows = (
                adapter.rows
                if adapter.rows is not None and not all(adapter.rows)
                else None
            )
            self.per_row = None
        self._mask = None
        self._groups = None
        self._groups_key = None
        self._cached_x = None
        self._cached_x_version = -1
        self._cached_full = None
        self._cached_rows_2d = None
        try:
            yield
        finally:
            (
                self.name,
                self.rows,
                self.per_row,
                self._mask,
                self._groups,
                self._groups_key,
                self._cached_x,
                self._cached_x_version,
                self._cached_full,
                self._cached_rows_2d,
            ) = saved

    @contextlib.contextmanager
    def holding(self, groups: tuple[tuple[str, torch.Tensor], ...]) -> Iterator[None]:
        """Read the gated rows from ``groups`` (``indices``' form) until the block ends."""
        saved = (
            self._held,
            self._cached_x,
            self._cached_x_version,
            self._cached_full,
            self._cached_rows_2d,
        )
        self._held = groups
        self.clear_input_cache()
        try:
            yield
        finally:
            (
                self._held,
                self._cached_x,
                self._cached_x_version,
                self._cached_full,
                self._cached_rows_2d,
            ) = saved

    def indices(
        self, batch: int, device: torch.device
    ) -> tuple[tuple[str, torch.Tensor], ...]:
        """Each active adapter's rows as an index tensor, in the adapters' name order."""
        every = torch.arange(batch, device=device)
        return tuple(
            (name, every if rows is None else every[rows])
            for name, rows in sorted(
                self.active_groups(batch, device), key=lambda group: group[0]
            )
        )

    def clear_input_cache(self) -> None:
        """Drop any cached FP32 input slices so non-sibling layers do not pin activations."""
        self._cached_x = None
        self._cached_x_version = -1
        self._cached_full = None
        self._cached_rows_2d = None

    def _ensure_input(self, x: torch.Tensor) -> None:
        version = -1 if x.is_inference() else int(x._version)
        if self._cached_x is not x or self._cached_x_version != version:
            self._cached_x = x
            self._cached_x_version = version
            self._cached_full = None
            self._cached_rows_2d = {}

    def float_full(self, x: torch.Tensor) -> torch.Tensor:
        """Cached FP32 tensor of ``x`` shared across sibling projections on the same tensor."""
        self._ensure_input(x)
        if self._cached_full is None:
            self._cached_full = x.float()
        return self._cached_full

    def float_rows_2d(
        self, x: torch.Tensor, name: str, idx: torch.Tensor | slice | None
    ) -> torch.Tensor:
        """Cached 2D FP32 ``[-1, in_features]`` slice of ``x`` for ``(name, idx)``."""
        self._ensure_input(x)
        assert self._cached_rows_2d is not None
        if idx is None:
            key: object = None
        elif isinstance(idx, slice):
            key = (idx.start, idx.stop, idx.step)
        else:
            idx_version = -1 if idx.is_inference() else int(idx._version)
            key = (name, idx.data_ptr(), idx_version)
        cached = self._cached_rows_2d.get(key)
        if cached is None:
            if idx is None:
                sub = x
            elif isinstance(idx, slice):
                sub = x[idx]
            else:
                sub = x.index_select(0, idx)
            cached = sub.reshape(-1, sub.shape[-1]).float()
            self._cached_rows_2d[key] = cached
        return cached

    def mask(self, batch: int, device: torch.device) -> torch.Tensor | None:
        """The row mask as a device tensor (built once per forward), or None for every row."""
        if self.rows is None:
            return None
        if len(self.rows) != batch:
            raise ValueError(
                f"the adapter gate covers {len(self.rows)} rows; the batch has {batch}"
            )
        if self._mask is None or self._mask.device != device:
            self._mask = torch.tensor(self.rows, dtype=torch.bool, device=device)
        return self._mask

    def active_groups(
        self, batch: int, device: torch.device
    ) -> tuple[tuple[str, torch.Tensor | slice | None], ...]:
        """Active ``(adapter_name, selector)`` pairs, built once per forward.

        ``selector`` is ``None`` when the single adapter covers every row, a
        contiguous ``slice`` for contiguous runs, or a 1D index tensor.
        """
        if self._held is not None:
            return self._held
        if self.name is None and self.per_row is None:
            return ()
        key = (batch, device)
        if self._groups is not None and self._groups_key == key:
            return self._groups
        if self.per_row is not None:
            if len(self.per_row) != batch:
                raise ValueError(
                    f"the adapter gate covers {len(self.per_row)} rows; the batch has {batch}"
                )
            grouped: dict[str, list[int]] = {}
            for row, adapter_name in enumerate(self.per_row):
                if adapter_name is not None:
                    grouped.setdefault(adapter_name, []).append(row)
            if not grouped:
                groups: tuple[tuple[str, torch.Tensor | slice | None], ...] = ()
            else:
                groups = tuple(
                    (adapter_name, _row_selector(indices, batch, device))
                    for adapter_name, indices in grouped.items()
                )
        else:
            assert self.name is not None
            if self.rows is None:
                groups = ((self.name, None),)
            else:
                if len(self.rows) != batch:
                    raise ValueError(
                        f"the adapter gate covers {len(self.rows)} rows; the batch has {batch}"
                    )
                indices = [row for row, active in enumerate(self.rows) if active]
                if not indices:
                    groups = ()
                else:
                    groups = ((self.name, _row_selector(indices, batch, device)),)
        self._groups = groups
        self._groups_key = key
        return groups


class GatedLinear(nn.Module):
    """A Linear with gated LoRA adapters (``GatedAdapterSpec``)."""

    def __init__(self, base: nn.Module, gate: Gate, *, share_input: bool = True):
        super().__init__()
        self.base = base
        self.gate = gate
        self._share_input = share_input
        # name -> (A [r, in], B [out, r], scaling); FP32 plain tensors.
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        # name -> (A.T [in, r], (B * scaling).T [r, out]); precomputed contiguous FP32.
        self._prepared: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def add(self, name: str, a: torch.Tensor, b: torch.Tensor, scaling: float) -> None:
        a_f = a.float()
        b_f = b.float()
        scale = float(scaling)
        self.factors[name] = (a_f, b_f, scale)
        self._prepared[name] = (
            a_f.T.contiguous(),
            (b_f * scale).T.contiguous(),
        )

    def _apply_prepared(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        groups: tuple[tuple[str, torch.Tensor | slice | None], ...],
    ) -> torch.Tensor:
        """Apply pre-transposed FP32 factors via 2D ``torch.mm`` with sibling input caching."""
        for name, idx in groups:
            prepared = self._prepared.get(name)
            if prepared is None:
                continue
            a_t, b_scaled_t = prepared
            if self._share_input:
                x_2d = self.gate.float_rows_2d(x, name, idx)
            elif idx is None:
                x_2d = x.reshape(-1, x.shape[-1]).float()
            elif isinstance(idx, slice):
                x_2d = x[idx].reshape(-1, x.shape[-1]).float()
            else:
                x_2d = x.index_select(0, idx).reshape(-1, x.shape[-1]).float()
            delta_2d = torch.mm(torch.mm(x_2d, a_t), b_scaled_t).to(y.dtype)
            if idx is None:
                y.add_(delta_2d.reshape(y.shape))
            elif isinstance(idx, slice):
                y_sub = y[idx]
                y_sub.add_(delta_2d.reshape(y_sub.shape))
            else:
                y.index_add_(0, idx, delta_2d.reshape(idx.shape[0], *y.shape[1:]))
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._share_input:
            self.gate.clear_input_cache()
        return self.add_delta(x, self.base(x))

    def add_delta(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``y``, the base output for ``x``, plus each gated adapter's update on its rows."""
        if not self._share_input:
            self.gate.clear_input_cache()
        groups = self.gate.active_groups(y.shape[0], y.device)
        if not groups:
            return y
        if x.device.type == "cpu":
            # Preserve exact full-batch matmul shape and scaling order on CPU so
            # single-row and multi-row gates remain bit-for-bit identical under
            # BLAS/oneDNN tile selection while still sharing one backbone pass.
            x_f: torch.Tensor | None = None
            for name, idx in groups:
                factor = self.factors.get(name)
                if factor is None:
                    continue
                if x_f is None:
                    x_f = self.gate.float_full(x) if self._share_input else x.float()
                a, b, scaling = factor
                delta = ((x_f @ a.T) @ b.T * scaling).to(y.dtype)
                if idx is None:
                    y = y + delta
                elif isinstance(idx, slice):
                    y[idx] = y[idx] + delta[idx]
                else:
                    y.index_add_(0, idx, delta.index_select(0, idx))
            return y
        return self._apply_prepared(x, y, groups)


def attach_gated(
    backbone: nn.Module,
    adapters: Mapping[str, GatedAdapterSpec],
    gate: Gate,
    device: torch.device,
) -> dict[str, int]:
    """Wrap every Linear an adapter names and load its factors onto ``device``; returns modules per adapter."""
    from safetensors.torch import load_file

    counts = {}
    sibling_groups: dict[tuple[int, int], list[GatedLinear]] = {}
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
                in_features = layer.in_features
                layer = GatedLinear(layer, gate)
                setattr(parent, attr, layer)
                sibling_groups.setdefault((id(parent), in_features), []).append(layer)
            base = layer.base
            a, b = tensors[f"{module}.A"], tensors[f"{module}.B"]
            if a.shape != (spec.rank, base.in_features) or b.shape != (
                base.out_features,
                spec.rank,
            ):
                raise ValueError(f"adapter {name}: factor shapes do not fit {module}")
            layer.add(name, a.to(device), b.to(device), spec.alpha / spec.rank)
        counts[name] = len(modules)
    for siblings in sibling_groups.values():
        shared = len(siblings) > 1
        for layer in siblings:
            layer._share_input = shared
    return counts
