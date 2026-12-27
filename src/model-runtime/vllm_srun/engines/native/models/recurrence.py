"""What running a looped block needs (``vllm_srun.recurrence`` says what a loop is): the step, and a layer's memory."""

from __future__ import annotations

import torch


class Memory:
    """What one layer keeps of a forward's states for the question passes after it.

    Full attention: the states' ``keys`` and ``values``, rotary applied.
    Gated delta: ``leads``, the convolution's input rows in front of every
    block (its state's last rows), and ``initial``, the recurrent state every
    block starts from.
    """

    __slots__ = ("initial", "keys", "leads", "values")

    def __init__(self) -> None:
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.leads: torch.Tensor | None = None
        # One tensor over the blocks, or one per block where segments run one at a time.
        self.initial: torch.Tensor | list[torch.Tensor | None] | None = None


def damped(x: torch.Tensor, y: torch.Tensor, step: float) -> torch.Tensor:
    """``x + step * (y - x)`` in FP32, rounded once to ``x``'s dtype; ``y`` itself at step 1."""
    if step == 1:
        return y
    wide = x.float()
    return (wide + step * (y.float() - wide)).to(x.dtype)
