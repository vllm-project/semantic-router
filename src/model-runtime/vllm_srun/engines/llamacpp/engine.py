from __future__ import annotations

import os
from contextlib import ExitStack
from functools import lru_cache
from importlib import import_module
from typing import Any, ClassVar

import numpy as np
import torch

from ...plugins.base import (
    Accelerator,
    DeviceInfo,
    Engine,
    EngineModel,
    EngineOptions,
    ForwardBatch,
    ForwardOutput,
    ModelSpec,
)
from . import vision


@lru_cache(maxsize=1)
def _backend() -> Any:
    lib = import_module("llama_cpp.llama_cpp")
    lib.llama_backend_init()
    return lib


MAX_SEQUENCES = 4


class LlamaCppModel(EngineModel):
    def __init__(self, spec: ModelSpec, device: DeviceInfo, options: EngineOptions):
        self.device_info = device
        self.device = torch.device("cpu")
        self.limit = spec.max_input_tokens
        self.width = int(spec.backbone.config["hidden_size"])
        lib = self.lib = _backend()
        params = lib.llama_model_default_params()
        params.n_gpu_layers = -1 if device.accelerator == "mps" else 0
        with ExitStack() as cleanup:
            model = lib.llama_model_load_from_file(
                os.fsencode(spec.backbone.weight_files[0]), params
            )
            if not model:
                raise RuntimeError("llama.cpp could not load the GGUF backbone")
            cleanup.callback(lib.llama_model_free, model)
            if lib.llama_model_n_embd_out(model) != self.width:
                raise ValueError("GGUF hidden size differs from the readout")
            self.parameters = int(lib.llama_model_n_params(model))
            config = lib.llama_context_default_params()
            config.n_seq_max = MAX_SEQUENCES
            config.n_ctx = self.limit * config.n_seq_max
            config.n_batch = config.n_ubatch = self.limit
            config.attention_type = lib.LLAMA_ATTENTION_TYPE_NON_CAUSAL
            config.pooling_type = lib.LLAMA_POOLING_TYPE_LAST
            config.embeddings = True
            if options.threads:
                config.n_threads = config.n_threads_batch = options.threads
            self.ctx = lib.llama_init_from_model(model, config)
            if not self.ctx:
                raise RuntimeError("llama.cpp could not create the context")
            cleanup.callback(lib.llama_free, self.ctx)
            if lib.llama_get_causal_attn(self.ctx):
                raise ValueError("the llama.cpp engine needs noncausal attention")
            self.batch = lib.llama_batch_init(self.limit, 0, 1)
            cleanup.callback(lib.llama_batch_free, self.batch)
            self.projector = None
            if spec.towers:
                self.parameters += int(spec.towers["vision"].config["parameters"])
                self.projector = vision.Projector(
                    spec.towers["vision"].weight_files[0],
                    model,
                    device.accelerator == "mps",
                    options.threads,
                )
                cleanup.callback(self.projector.close)
            self.cleanup = cleanup.pop_all()

    def forward(self, batch: ForwardBatch) -> ForwardOutput:
        if (
            batch.packed
            or batch.shared_prefix
            or (batch.images is not None and self.projector is None)
            or batch.states is not None
            or batch.adapter is not None
            or not torch.equal(batch.gather, batch.query[:, None])
            or not torch.all(batch.query == batch.input_ids.size(1) - 1)
        ):
            raise ValueError(
                "the llama.cpp engine takes left-padded text rows with a last-token readout"
            )
        width = batch.input_ids.size(1)
        lengths = torch.as_tensor(batch.lengths)
        if torch.any((lengths <= 0) | (lengths > min(self.limit, width))):
            raise ValueError("invalid llama.cpp input length")
        mask = torch.arange(width)[None, :] >= width - lengths[:, None]
        if not torch.equal(batch.attention_mask.bool(), mask):
            raise ValueError("the llama.cpp engine needs left padding")
        out = torch.empty((len(batch.lengths), self.width), dtype=torch.float32)
        lib = self.lib
        if batch.images is not None:
            vision.decode(lib, self.ctx, batch, out)
            return ForwardOutput(gathered=out[:, None, :], query=out)
        pos = 0
        while pos < len(batch.lengths):
            end = pos
            inputs = self.batch
            inputs.n_tokens = 0
            while end < min(pos + MAX_SEQUENCES, len(batch.lengths)):
                length = batch.lengths[end]
                if inputs.n_tokens + length > self.limit:
                    break
                for j, token in enumerate(batch.input_ids[end, -length:].tolist()):
                    idx = inputs.n_tokens
                    inputs.token[idx] = token
                    inputs.pos[idx] = j
                    inputs.n_seq_id[idx] = 1
                    inputs.seq_id[idx][0] = end - pos
                    inputs.logits[idx] = 1
                    inputs.n_tokens += 1
                end += 1
            memory = lib.llama_get_memory(self.ctx)
            if memory:
                lib.llama_memory_clear(memory, True)
            status = lib.llama_decode(self.ctx, inputs)
            if status:
                raise RuntimeError(f"llama.cpp decode failed with status {status}")
            for i in range(pos, end):
                row = lib.llama_get_embeddings_seq(self.ctx, i - pos)
                if not row:
                    raise RuntimeError("llama.cpp returned no last-token embedding")
                out[i].numpy()[:] = np.ctypeslib.as_array(row, shape=(self.width,))
            pos = end
        return ForwardOutput(gathered=out[:, None, :], query=out)

    def tower_features(
        self,
        name: str,
        pixel_values: torch.Tensor,
        grids: list[tuple[int, int, int]],
        packed: bool = False,
    ) -> torch.Tensor:
        if name != "vision" or not self.projector or any(t != 1 for t, _, _ in grids):
            raise ValueError(
                "llama.cpp needs the d3-nano vision projector for image inputs"
            )
        patches = torch.split(pixel_values, [h * w for _, h, w in grids])
        return torch.cat(
            [
                self.projector.encode(rows, h, w, self.width)
                for rows, (_, h, w) in zip(patches, grids)
            ]
        )

    def parameter_count(self) -> int:
        return self.parameters

    def close(self) -> None:
        self.cleanup.close()


class LlamaCppEngine(Engine):
    name: ClassVar[str] = "llamacpp"
    auto: ClassVar[bool] = False

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        return {
            **super().descriptor(),
            "architectures": ["qwen3_5_text_gguf"],
            "outputs": ["gathered"],
            "devices": ["cpu", "mps"],
        }

    def supports(self, spec: ModelSpec, device: DeviceInfo) -> str | None:
        if device.accelerator not in ("cpu", "mps"):
            return "the llama.cpp engine runs on CPU or Metal only"
        backbone = spec.backbone
        if (
            spec.encoder
            or spec.graphs
            or (
                spec.towers
                and (
                    set(spec.towers) != {"vision"}
                    or spec.towers["vision"].model_type != "qwen3_5_vision_gguf"
                )
            )
            or backbone.model_type != "qwen3_5_text_gguf"
            or backbone.config.get("attention_mode") != "noncausal_full_attention"
            or len(backbone.weight_files) != 1
        ):
            return "the llama.cpp engine needs one noncausal Decision 3.0 GGUF backbone"
        try:
            lib = _backend()
        except (ImportError, OSError) as exc:
            return f"install the runtime's llamacpp extra to use llama.cpp ({exc})"
        if device.accelerator == "mps" and not lib.llama_supports_gpu_offload():
            return "the llama.cpp engine needs a Metal build of llama-cpp-python on MPS"
        return None

    def load(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> LlamaCppModel:
        return LlamaCppModel(spec, device, options)
