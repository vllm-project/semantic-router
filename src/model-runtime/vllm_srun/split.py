"""A model's decoder layers in contiguous stages on several devices of one accelerator."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Split:
    """``layers[i]`` indexes ``devices`` for decoder layer ``i``, in non-decreasing order.

    The embeddings, the towers and the heads run on ``devices[towers]``. The
    final norm runs on the device of the last layer.
    """

    devices: tuple[torch.device, ...]
    layers: tuple[int, ...]
    towers: int = 0
