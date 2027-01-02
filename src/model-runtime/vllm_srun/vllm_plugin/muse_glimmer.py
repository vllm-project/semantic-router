"""MOBIUS-1 in vLLM: its Muse Glimmer model, whose full-attention layers read the state and each question both ways."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from vllm.model_executor.models.muse_glimmer import (
    MuseGlimmerAttention,
    MuseGlimmerForCausalLM,
)
from vllm.model_executor.models.prefix_lm_utils import PrefixLMMixin

from . import package_file
from .readout import CodeReadout

INDEX = "model.safetensors.index.json"


class MobiusModelState(PrefixLMMixin): ...  # type: ignore[misc]


class MobiusForDecision(CodeReadout, MuseGlimmerForCausalLM):  # type: ignore[misc]
    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        text, model = self.text_config, vllm_config.model_config
        for module in self.modules():
            if (
                isinstance(module, MuseGlimmerAttention)
                and text.layer_types[module.layer_idx] == "full_attention"
            ):
                module.attn.doc_range_segments = True
                module.attn.use_mm_prefix = True
        del self.lm_head
        self.index_file = package_file(model.model, INDEX, model.revision)
        self.init_readout(
            model, model.hf_config.mobius_decision, text.hidden_size, text.vocab_size
        )

    @staticmethod
    def get_model_state_cls() -> type[MobiusModelState]:
        return MobiusModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """vLLM's own check passes over linear layers, so a missing shard would load as uninitialised memory."""
        missing = set(json.loads(Path(self.index_file).read_text())["weight_map"])

        def read() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                missing.discard(name)
                yield name, tensor

        loaded: set[str] = super().load_weights(read())
        if missing:
            raise ValueError(
                f"{len(missing)} of the package's tensors are not in its files: {min(missing)}"
            )
        return loaded | self.load_readout()
