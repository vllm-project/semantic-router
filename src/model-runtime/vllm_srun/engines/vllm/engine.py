"""vLLM engine: runs a decoder backbone with vLLM's pooling runner.

vLLM returns the final-normalized hidden state of every token
(``token_embed`` without activation); the engine gathers the positions the
family's readout needs. The engine core runs in this process, so a batch's
requests step together and a rerun returns the same hidden states. Padded
text rows on one CUDA or ROCm gfx942 device only.
"""

from __future__ import annotations

import gc
import itertools
from typing import Any, ClassVar, get_args

import torch

from ...placement import estimate_bytes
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
from ...registry.artifacts import safetensors_elements

INSTALL_HINT = (
    "install the runtime's vllm extra from a repository checkout: "
    "pip install './src/model-runtime[vllm]'"
)
ARCHITECTURES = {"qwen3": "Qwen3ForCausalLM", "qwen3_5_text": "Qwen3_5ForCausalLM"}


def backbone_parameters(spec: ModelSpec) -> int:
    backbone = spec.backbone
    total = sum(
        safetensors_elements(path, backbone.weight_prefix)
        for path in backbone.weight_files
    )
    if backbone.lora is not None:
        total += sum(safetensors_elements(path) for path in backbone.lora.weight_files)
    return total


def skip_vision_weights() -> None:
    from vllm.model_executor.models.utils import WeightsMapper
    from vllm.models.qwen3_5 import Qwen3_5ForCausalLM

    Qwen3_5ForCausalLM.hf_to_vllm_mapper |= WeightsMapper(
        orig_to_new_prefix={"model.visual.": None}
    )


class VllmModel(EngineModel):
    """A backbone loaded in an in-process vLLM engine on one GPU."""

    def __init__(
        self,
        llm: Any,
        spec: ModelSpec,
        device: torch.device,
        device_info: DeviceInfo,
        lora_request: Any = None,
    ):
        self.llm = llm
        self.lora_request = lora_request
        self.device = device
        self.device_info = device_info
        self.parameters = backbone_parameters(spec)
        self.request_ids = itertools.count()

    def forward(self, batch: ForwardBatch) -> ForwardOutput:
        from vllm import PoolingParams, TokensPrompt

        if (
            batch.shared_prefix
            or batch.packed
            or batch.images is not None
            or batch.states is not None
            or batch.adapter is not None
            or batch.noncausal
        ):
            raise ValueError("the vllm engine runs padded causal text rows only")
        rows = {}
        try:
            for row, length in enumerate(batch.lengths):
                request_id = str(next(self.request_ids))
                rows[request_id] = row
                self.llm.add_request(
                    request_id,
                    TokensPrompt(
                        prompt_token_ids=batch.input_ids[row, :length].tolist()
                    ),
                    PoolingParams(task="token_embed", use_activation=False),
                    lora_request=self.lora_request,
                )
            hidden: list[Any] = [None] * len(rows)
            while self.llm.has_unfinished_requests():
                for output in self.llm.step():
                    if output.finished:
                        hidden[rows[output.request_id]] = output.outputs.data
        except Exception:
            self.llm.abort_request(list(rows))
            raise
        gathered = []
        queried = []
        for row, data in enumerate(hidden):
            states = data.to(self.device, torch.float32)
            gathered.append(states[batch.gather[row].to(self.device)])
            queried.append(states[int(batch.query[row])])
        return ForwardOutput(gathered=torch.stack(gathered), query=torch.stack(queried))

    def parameter_count(self) -> int:
        return self.parameters

    def close(self) -> None:
        self.llm = None
        gc.collect()
        torch.cuda.empty_cache()


class VllmEngine(Engine):
    name: ClassVar[str] = "vllm"
    auto: ClassVar[bool] = False

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        return {
            **super().descriptor(),
            "architectures": sorted(ARCHITECTURES),
            "outputs": ["gathered"],
            "devices": ["cuda", "rocm"],
        }

    def supports(self, spec: ModelSpec, device: DeviceInfo) -> str | None:
        backbone = spec.backbone
        if device.accelerator != "cuda" and not (
            device.accelerator == "rocm" and device.arch == "gfx942"
        ):
            return "the vllm engine runs on CUDA or ROCm gfx942 devices only"
        if spec.encoder or spec.towers or spec.graphs:
            return "the vllm engine runs decoder text backbones only"
        if backbone.model_type not in ARCHITECTURES:
            return f"the vllm engine has no {backbone.model_type!r} backbone"
        if (
            (backbone.weight_prefix and backbone.lora is None)
            or backbone.branches
            or backbone.adapters
            or backbone.gated
            or backbone.quantized is not None
        ):
            return "the vllm engine runs plain backbone checkpoints only"
        if len({path.parent for path in backbone.weight_files}) != 1:
            return "the vllm engine reads a backbone from one directory"
        try:
            import vllm  # noqa: F401
        except ImportError:
            return f"vllm is not installed ({INSTALL_HINT})"
        return None

    def load(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> VllmModel:
        from vllm import EngineArgs, LLMEngine
        from vllm.config import PoolerConfig
        from vllm.config.lora import MaxLoRARanks
        from vllm.lora.request import LoRARequest
        from vllm.usage.usage_lib import UsageContext
        from vllm.v1.executor import Executor

        dtype = spec.dtype.autocast or spec.dtype.gpu_weights or spec.dtype.weights
        target = accelerator.torch_device(device)
        needed = estimate_bytes(spec, backbone_parameters(spec), device.accelerator)
        assert device.total_memory is not None
        lora = spec.backbone.lora
        lora_args: dict[str, Any] = {}
        if lora is not None:
            ranks = (rank for rank in get_args(MaxLoRARanks) if rank >= lora.rank)
            lora_args = {
                "enable_lora": True,
                "max_lora_rank": min(ranks, default=lora.rank),
                "lora_split_k_reduction": "kernel",
            }
        if spec.backbone.weight_prefix:
            skip_vision_weights()
        config = EngineArgs(
            model=str(spec.backbone.weight_files[0].parent),
            runner="pooling",
            convert="embed",
            hf_overrides={"architectures": [ARCHITECTURES[spec.backbone.model_type]]},
            pooler_config=PoolerConfig(task="token_embed", tok_pooling_type="ALL"),
            skip_tokenizer_init=True,
            dtype=dtype,
            max_model_len=spec.max_input_tokens,
            enable_prefix_caching=False,
            gpu_memory_utilization=needed / device.total_memory,
            additional_config={"compile_cache_device": str(target)},
            **lora_args,
        ).create_engine_config(UsageContext.ENGINE_CONTEXT)
        config.device_config.device = target
        llm = LLMEngine(
            vllm_config=config,
            executor_class=Executor.get_class(config),
            log_stats=False,
            multiprocess_mode=False,
        )
        lora_request = None
        if lora is not None:
            lora_request = LoRARequest(spec.name, 1, str(lora.weight_files[0].parent))
            llm.add_lora(lora_request)
        return VllmModel(llm, spec, target, device, lora_request)
