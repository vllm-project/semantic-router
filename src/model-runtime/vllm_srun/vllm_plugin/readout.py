"""The FP32 readout over a MOBIUS package's answer codes, in the place of vLLM's LM head."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn

from . import package_file


class CodeReadout:
    """Mixed in before the vLLM model class. ``init_readout`` ends its ``__init__``, and its ``load_weights``
    calls ``load_readout``."""

    def init_readout(
        self, model_config: Any, decision: Mapping[str, Any], hidden: int, vocab: int
    ) -> None:
        codes = decision["code_token_ids"]
        self.vocabulary = vocab
        self.readout = nn.Parameter(
            torch.empty(len(codes), hidden, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer("codes", torch.tensor(codes), persistent=False)  # type: ignore[attr-defined]
        scale = decision["logit_transform"]
        self.multiplier = float(scale["multiplier"])
        self.softcap = scale.get("softcap")
        self.readout_file = package_file(
            model_config.model, "readout.safetensors", model_config.revision
        )

    def load_readout(self) -> set[str]:
        # vLLM reads the files the index names, and the readout is not one of them.
        with torch.no_grad():
            self.readout.copy_(load_file(self.readout_file)["readout"])
        return {"readout"}

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The answer codes' logits at their tokens, read in FP32. No other token can be an answer."""
        read = hidden_states.float() @ self.readout.T * self.multiplier
        if self.softcap is not None:
            read = self.softcap * torch.tanh(read / self.softcap)
        shape = (hidden_states.shape[0], self.vocabulary)
        logits = read.new_full(shape, float("-inf"))
        logits[:, self.codes] = read  # type: ignore[index]
        return logits
