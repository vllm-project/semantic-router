"""MOBIUS-1 Flash in vLLM: its Qwen3.5 slot model with looped layers and an FP32 readout over the answer codes."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from vllm.model_executor.models import qwen3_5
from vllm.model_executor.models.qwen3_5_slot import Qwen3_5ForSlotDecision
from vllm.model_executor.models.utils import PPMissingLayer

from .passes import run_layers, share_weights
from .readout import CodeReadout

LAYERS = "model.language_model.layers."


class LoopedModel(qwen3_5.Qwen3_5Model):  # type: ignore[misc]
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        passes = self.config.mobius_passes
        return run_layers(self.layers, self.norm, passes, positions, inputs_embeds)


@contextlib.contextmanager
def looped_stack() -> Iterator[None]:
    """Build the looped stack where vLLM builds its Qwen3.5 one.

    ``torch.compile`` takes a stack's ``forward`` when the stack is made, so a
    class given to it afterwards would run in eager mode only.
    """
    plain, qwen3_5.Qwen3_5Model = qwen3_5.Qwen3_5Model, LoopedModel
    try:
        yield
    finally:
        qwen3_5.Qwen3_5Model = plain


class MobiusFlashForDecision(CodeReadout, Qwen3_5ForSlotDecision):  # type: ignore[misc]
    def __init__(self, *, vllm_config: Any, prefix: str = "model") -> None:
        parallel = vllm_config.parallel_config
        if parallel.world_size != 1:
            raise ValueError("this plugin runs MOBIUS-1 Flash on one GPU")
        with looped_stack():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        text, decision = self.config.text_config, self.config.mobius_decision
        layers = self.language_model.model.layers
        self.first: dict[int, int] = {}
        for index, source in enumerate(text.mobius_sources):
            first = self.first.setdefault(source, index)
            if first != index:
                share_weights(layers[index], layers[first])
        self.language_model.lm_head = PPMissingLayer()
        self.init_readout(
            vllm_config.model_config, decision, text.hidden_size, int(text.vocab_size)
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def placed() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if name == "readout":
                    continue
                if not name.startswith(LAYERS):
                    yield name, tensor
                    continue
                source, _, rest = name[len(LAYERS) :].partition(".")
                yield f"{LAYERS}{self.first[int(source)]}.{rest}", tensor

        loaded: set[str] = super().load_weights(placed())
        return loaded | self.load_readout()
