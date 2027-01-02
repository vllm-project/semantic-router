"""A stack of vLLM decoder layers with looped blocks, and its readout, without importing vLLM."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn

from ..engines.native.models.recurrence import damped


def run_layers(
    layers: Sequence[Callable[..., Any]],
    norm: Callable[..., Any],
    passes: Sequence[tuple[int, int, float]],
    positions: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """The layers in order, each pass moving the stream by its step from the pass's input towards its output.

    A vLLM layer returns its last sum unfinished, as (update, residual), for
    the next layer's norm to add. A pass needs the stream itself on both ends,
    so it is summed there.
    """
    residual: torch.Tensor | None = None
    pending = iter(passes)
    start, end, step = next(pending, (-1, -1, 1.0))
    entered = hidden
    for index, layer in enumerate(layers):
        if index == start:
            if residual is not None:
                hidden, residual = residual + hidden, None
            entered = hidden
        hidden, residual = layer(
            positions=positions, hidden_states=hidden, residual=residual
        )
        if index + 1 == end:
            assert residual is not None
            hidden, residual = damped(entered, residual + hidden, step), None
            start, end, step = next(pending, (-1, -1, 1.0))
    if residual is None:
        out: torch.Tensor = norm(hidden)
        return out
    out, _ = norm(hidden, residual)
    return out


def share_weights(layer: nn.Module, source: nn.Module) -> None:
    """Give ``layer`` the weights of ``source``. Its caches and other state stay its own.

    A projection or a norm is shared as the module it is, so vLLM converts the
    weights of a quantized one once after loading. A module that also holds
    others, such as an attention layer, shares only its own parameters.
    """
    for name, held in list(source.named_modules()):
        if not held._parameters:
            continue
        parent, _, leaf = name.rpartition(".")
        if name and not held._modules:
            setattr(layer.get_submodule(parent), leaf, held)
        else:
            layer.get_submodule(name)._parameters.update(held._parameters)


def fill_readout(readout: torch.Tensor, path: str) -> None:
    """Copy the package's readout in. ``copy_`` alone would repeat a single row or column over all of it."""
    stored = load_file(path)["readout"]
    if stored.shape != readout.shape:
        raise ValueError(
            f"the readout is {tuple(stored.shape)}, not {tuple(readout.shape)}"
        )
    with torch.no_grad():
        readout.copy_(stored)
