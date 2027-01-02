import ctypes
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.engines.llamacpp import engine
from vllm_srun.plugins.base import (
    BackboneSpec,
    DeviceInfo,
    DtypePolicy,
    EngineOptions,
    ForwardBatch,
    ModelSpec,
)
from vllm_srun.runtime import choose_engine

CPU = DeviceInfo(accelerator="cpu", index=None, name="cpu")
SPEC = ModelSpec(
    name="tiny",
    backbone=BackboneSpec(
        model_type="qwen3_5_text_gguf",
        config={"hidden_size": 2, "attention_mode": "noncausal_full_attention"},
        weight_files=(Path("model.gguf"),),
    ),
    dtype=DtypePolicy(),
    max_input_tokens=64,
)


@pytest.fixture
def lib(monkeypatch):
    backend = Mock()
    backend.llama_token = ctypes.c_int32
    backend.llama_model_default_params.return_value = SimpleNamespace()
    backend.llama_context_default_params.return_value = SimpleNamespace()
    backend.llama_model_n_embd_out.return_value = 2
    backend.llama_model_n_params.return_value = 16
    backend.llama_get_causal_attn.return_value = False
    backend.llama_decode.return_value = 0
    monkeypatch.setattr(engine, "_backend", lambda: backend)
    return backend


@pytest.fixture
def batch():
    return ForwardBatch(
        input_ids=torch.tensor([[0, 9, 4], [5, 6, 7]]),
        attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
        lengths=[2, 3],
        gather=torch.tensor([[2], [2]]),
        query=torch.tensor([2, 2]),
    )


def test_llamacpp_is_opt_in(lib):
    with pytest.raises(RuntimeError, match="no engine"):
        choose_engine("auto", SPEC, CPU)
    name, runner = choose_engine("llamacpp", SPEC, CPU)
    assert name == "llamacpp"
    assert runner.supports(replace(SPEC, encoder=True), CPU)
    assert runner.supports(SPEC, replace(CPU, accelerator="cuda"))
    assert runner.supports(
        replace(SPEC, backbone=replace(SPEC.backbone, config={})), CPU
    )


def test_missing_llamacpp_extra(monkeypatch):
    monkeypatch.setattr(engine, "_backend", Mock(side_effect=ImportError()))
    with pytest.raises(RuntimeError, match="llamacpp extra"):
        choose_engine("llamacpp", SPEC, CPU)


def test_forward_keeps_one_independent_last_token_per_row(lib, batch):
    row = (ctypes.c_float * 2)()
    seen = []

    def tokens(ids, length):
        seen.append(list(ids))
        row[:] = [length, ids[-1]]
        return ids

    lib.llama_batch_get_one.side_effect = tokens
    lib.llama_get_embeddings_seq.return_value = row
    model = engine.LlamaCppEngine().load(
        SPEC, CPUAccelerator(), CPU, EngineOptions(threads=3)
    )
    config = lib.llama_context_default_params.return_value
    assert config.embeddings and config.n_threads_batch == 3
    assert config.pooling_type == lib.LLAMA_POOLING_TYPE_LAST
    assert config.attention_type == lib.LLAMA_ATTENTION_TYPE_NON_CAUSAL
    assert config.n_ubatch == SPEC.max_input_tokens
    assert lib.llama_model_default_params.return_value.n_gpu_layers == 0
    assert model.parameter_count() == 16
    output = model.forward(batch)
    assert seen == [[9, 4], [5, 6, 7]]
    assert lib.llama_memory_clear.call_count == 2
    assert output.query.tolist() == [[2, 4], [3, 7]]
    assert torch.equal(output.gathered, output.query[:, None])
    model.close()
    model.close()
    lib.llama_free.assert_called_once()
    lib.llama_model_free.assert_called_once()


def test_bad_rows_and_failed_decode(lib, batch):
    model = engine.LlamaCppModel(SPEC, CPU, EngineOptions())
    with pytest.raises(ValueError, match="last-token"):
        model.forward(replace(batch, packed=True))
    with pytest.raises(ValueError, match="last-token"):
        model.forward(replace(batch, query=torch.tensor([1, 2])))
    with pytest.raises(ValueError, match="left padding"):
        model.forward(replace(batch, attention_mask=batch.attention_mask.flip(1)))
    with pytest.raises(ValueError, match="length"):
        model.forward(replace(batch, lengths=[2, 4]))
    lib.llama_decode.return_value = -1
    with pytest.raises(RuntimeError, match="decode failed"):
        model.forward(batch)
    model.close()


def test_bad_context_releases_model(lib):
    lib.llama_get_causal_attn.return_value = True
    with pytest.raises(ValueError, match="noncausal"):
        engine.LlamaCppModel(SPEC, CPU, EngineOptions())
    lib.llama_free.assert_called_once()
    lib.llama_model_free.assert_called_once()


def test_metal_requires_offload_and_requests_all_layers(lib):
    device = replace(CPU, accelerator="mps")
    lib.llama_supports_gpu_offload.return_value = False
    with pytest.raises(RuntimeError, match="Metal build"):
        choose_engine("llamacpp", SPEC, device)
    lib.llama_supports_gpu_offload.return_value = True
    assert choose_engine("llamacpp", SPEC, device)[0] == "llamacpp"
    model = engine.LlamaCppModel(SPEC, device, EngineOptions())
    assert model.device_info == device
    assert lib.llama_model_default_params.return_value.n_gpu_layers == -1
    model.close()
