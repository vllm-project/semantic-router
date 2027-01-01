"""The vllm engine: what it refuses, how it gathers readout positions, and parity with native on a GPU."""

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path

import pytest
import torch
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.accel.rocm import ROCmAccelerator
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.engines.vllm.engine import VllmEngine, VllmModel
from vllm_srun.families.decision2.family import Decision2Family
from vllm_srun.placement import GIB, estimate_bytes
from vllm_srun.plugins import registry
from vllm_srun.plugins.base import (
    BackboneSpec,
    DeviceInfo,
    DtypePolicy,
    Engine,
    EngineModel,
    EngineOptions,
    ForwardBatch,
    ModelSpec,
    PackageRef,
    RegistryOptions,
)
from vllm_srun.runtime import choose_engine
from vllm_srun.testing.fixtures import save, write_package

CUDA = DeviceInfo(accelerator="cuda", index=0, name="cuda", bf16=True)
CPU = DeviceInfo(accelerator="cpu", index=None, name="cpu")


class FakeLLM:
    def __init__(self, table: torch.Tensor):
        self.table = table
        self.pending: list[tuple[str, list[int]]] = []
        self.lora_requests: list[object] = []

    def add_request(self, request_id, prompt, params, lora_request=None):
        assert params == {"task": "token_embed", "use_activation": False}
        self.lora_requests.append(lora_request)
        self.pending.append((request_id, prompt["prompt_token_ids"]))

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        request_id, ids = self.pending.pop()
        data = self.table[torch.tensor(ids)]
        return [
            types.SimpleNamespace(request_id="other", finished=False, outputs=None),
            types.SimpleNamespace(
                request_id=request_id,
                finished=True,
                outputs=types.SimpleNamespace(data=data),
            ),
        ]


class RejectingLLM(FakeLLM):
    def __init__(self, table: torch.Tensor):
        super().__init__(table)
        self.aborted: list[str] = []

    def add_request(self, request_id, prompt, params, lora_request=None):
        if self.pending and not self.aborted:
            raise RuntimeError("rejected")
        super().add_request(request_id, prompt, params, lora_request)

    def abort_request(self, request_ids):
        self.aborted += request_ids
        self.pending = [p for p in self.pending if p[0] not in request_ids]


@pytest.fixture
def fake_vllm(monkeypatch):
    module = types.ModuleType("vllm")
    module.PoolingParams = dict
    module.TokensPrompt = dict
    monkeypatch.setitem(sys.modules, "vllm", module)


def spec(tmp_path: Path, model_type: str = "qwen3", **changes) -> ModelSpec:
    backbone = changes.pop("backbone", {})
    return ModelSpec(
        name="tiny",
        backbone=BackboneSpec(
            model_type=model_type,
            config={},
            weight_files=backbone.pop(
                "weight_files", (tmp_path / "model.safetensors",)
            ),
            **backbone,
        ),
        dtype=DtypePolicy(autocast="bfloat16"),
        max_input_tokens=64,
        **changes,
    )


def rows(lengths: list[int], generator: torch.Generator) -> ForwardBatch:
    width = max(lengths)
    input_ids = torch.zeros(len(lengths), width, dtype=torch.long)
    attention_mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, length in enumerate(lengths):
        input_ids[row, :length] = torch.randint(4, 300, (length,), generator=generator)
        attention_mask[row, :length] = 1
    return ForwardBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        gather=torch.tensor([[1, length - 2, length - 1] for length in lengths]),
        query=torch.tensor([length - 1 for length in lengths]),
        lengths=list(lengths),
    )


def test_unsupported_specs_say_why(tmp_path, monkeypatch, fake_vllm):
    engine = VllmEngine()
    assert engine.supports(spec(tmp_path), CUDA) is None
    assert engine.supports(spec(tmp_path, "qwen3_5_text"), CUDA) is None
    rocm = dataclasses.replace(CUDA, accelerator="rocm", arch="gfx942")
    assert engine.supports(spec(tmp_path), rocm) is None
    assert "gfx942" in engine.supports(
        spec(tmp_path), dataclasses.replace(rocm, arch="gfx1100")
    )
    assert "CUDA or ROCm" in engine.supports(spec(tmp_path), CPU)
    assert engine.descriptor()["devices"] == ["cuda", "rocm"]
    assert "no 'modernbert' backbone" in engine.supports(
        spec(tmp_path, "modernbert"), CUDA
    )
    assert "decoder text backbones only" in engine.supports(
        spec(tmp_path, encoder=True), CUDA
    )
    assert "plain backbone checkpoints only" in engine.supports(
        spec(tmp_path, backbone={"weight_prefix": "model."}), CUDA
    )
    split = (tmp_path / "a" / "1.safetensors", tmp_path / "b" / "2.safetensors")
    assert "from one directory" in engine.supports(
        spec(tmp_path, backbone={"weight_files": split}), CUDA
    )
    monkeypatch.setitem(sys.modules, "vllm", None)
    assert "[vllm]" in engine.supports(spec(tmp_path), CUDA)


def fake_model(tmp_path: Path, table: torch.Tensor) -> VllmModel:
    weights = tmp_path / "model.safetensors"
    save({"embed_tokens.weight": table, "norm.weight": torch.ones(8)}, weights)
    return VllmModel(FakeLLM(table), spec(tmp_path), torch.device("cpu"), CPU)


def test_forward_gathers_each_rows_positions_from_its_hidden_states(
    tmp_path, fake_vllm
):
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(300, 8, generator=generator, dtype=torch.bfloat16)
    model = fake_model(tmp_path, table)
    assert model.parameter_count() == 300 * 8 + 8
    batch = rows([5, 9, 3], generator)
    out = model.forward(batch)
    for row, length in enumerate(batch.lengths):
        states = table[batch.input_ids[row, :length]].float()
        assert torch.equal(out.gathered[row], states[batch.gather[row]])
        assert torch.equal(out.query[row], states[length - 1])
    assert out.gathered.dtype == torch.float32


def test_load_asks_vllm_for_the_placement_estimate(tmp_path, monkeypatch, fake_vllm):
    asked = {}

    def engine_args(**kwargs):
        asked.update(kwargs)
        config = types.SimpleNamespace(device_config=types.SimpleNamespace())
        return types.SimpleNamespace(create_engine_config=lambda _: config)

    vllm = sys.modules["vllm"]
    vllm.EngineArgs = engine_args
    vllm.LLMEngine = lambda **_: None
    for name, value in (
        ("config.PoolerConfig", dict),
        ("config.lora.MaxLoRARanks", None),
        ("lora.request.LoRARequest", None),
        ("usage.usage_lib.UsageContext", types.SimpleNamespace(ENGINE_CONTEXT=None)),
        ("v1.executor.Executor", types.SimpleNamespace(get_class=lambda _: None)),
    ):
        path, _, attribute = f"vllm.{name}".rpartition(".")
        module = types.ModuleType(path)
        setattr(module, attribute, value)
        monkeypatch.setitem(sys.modules, path, module)
    save({"norm.weight": torch.ones(8)}, tmp_path / "model.safetensors")
    device = dataclasses.replace(CUDA, total_memory=80 * GIB)
    VllmEngine().load(spec(tmp_path), CUDAAccelerator(), device, EngineOptions())
    needed = estimate_bytes(spec(tmp_path), 8, "cuda")
    assert asked["gpu_memory_utilization"] == needed / (80 * GIB)


def test_every_row_of_an_adapter_package_names_its_adapter(adapter_package, fake_vllm):
    base = adapter_package.parent / f"{adapter_package.name}-base"
    family = Decision2Family(RegistryOptions(base_path=base))
    package = family.verify(PackageRef(adapter_package))
    model_spec = family.describe(package)
    assert VllmEngine().supports(model_spec, CUDA) is None
    llm = FakeLLM(torch.zeros(300, 8))
    adapter = object()
    model = VllmModel(llm, model_spec, torch.device("cpu"), CPU, adapter)
    model.forward(rows([5, 3], torch.Generator().manual_seed(0)))
    assert llm.lora_requests == [adapter, adapter]
    packaged = package.manifest["parameters"]
    assert model.parameter_count() == packaged["loaded"] - packaged["packaged"]["head"]


def test_a_failed_batch_leaves_no_request_for_the_next(tmp_path, fake_vllm):
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(300, 8, generator=generator)
    model = fake_model(tmp_path, table)
    model.llm = RejectingLLM(table)
    with pytest.raises(RuntimeError, match="rejected"):
        model.forward(rows([5, 9], generator))
    assert model.llm.aborted == ["0", "1"]
    batch = rows([4, 6], generator)
    out = model.forward(batch)
    for row, length in enumerate(batch.lengths):
        assert torch.equal(out.query[row], table[batch.input_ids[row, length - 1]])


def test_auto_never_falls_back_to_vllm(tmp_path, monkeypatch, fake_vllm):
    for name in registry.names("engines"):
        if name != "vllm":
            engine = registry.plugin("engines", name).load()
            monkeypatch.setattr(engine, "supports", lambda *_: "declines")
    with pytest.raises(RuntimeError, match="no engine can run") as error:
        choose_engine("auto", spec(tmp_path), CUDA)
    assert "vllm" not in str(error.value)
    assert choose_engine("vllm", spec(tmp_path), CUDA)[0] == "vllm"


def test_forward_refuses_batches_other_than_padded_causal_text(tmp_path, fake_vllm):
    model = fake_model(tmp_path, torch.zeros(300, 8))
    batch = rows([4], torch.Generator().manual_seed(0))
    for change in ({"shared_prefix": 2}, {"packed": True}, {"noncausal": True}):
        with pytest.raises(ValueError, match="padded causal text rows only"):
            model.forward(dataclasses.replace(batch, **change))


def tiny(
    tmp_path: Path, backbone: str, adapter: bool = False
) -> tuple[CUDAAccelerator | ROCmAccelerator, ModelSpec]:
    pytest.importorskip("vllm")
    accelerator = ROCmAccelerator() if torch.version.hip else CUDAAccelerator()
    if not accelerator.available():
        pytest.skip("needs a CUDA or ROCm GPU")
    if torch.version.hip and accelerator.devices()[0].arch != "gfx942":
        pytest.skip("needs gfx942 on ROCm")
    base = tmp_path / f"{backbone}-base" if adapter else None
    family = Decision2Family(RegistryOptions(base_path=base))
    package = family.verify(
        PackageRef(
            write_package(
                tmp_path / backbone,
                backbone=backbone,
                seed=1,
                adapter=adapter,
                attention_head_dim=32 if torch.version.hip else None,
            )
        )
    )
    return accelerator, family.describe(package)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("backbone", "adapter"),
    [("qwen3", False), ("qwen3_5", False), ("qwen3_5", True)],
)
def test_vllm_forward_matches_native_on_a_tiny_backbone(tmp_path, backbone, adapter):
    accelerator, model_spec = tiny(tmp_path, backbone, adapter)
    device = accelerator.devices()[0]
    options = EngineOptions(exact_kernels_only=False, reduced_precision=True)
    vllm_engine = VllmEngine()
    assert vllm_engine.supports(model_spec, device) is None
    native = NativeEngine().load(model_spec, accelerator, device, options)
    model = vllm_engine.load(model_spec, accelerator, device, options)
    batch = rows([7, 30, 12, 4], torch.Generator().manual_seed(3))
    want = native.forward(batch)
    got = model.forward(batch)
    again = model.forward(batch)
    assert torch.equal(got.gathered, again.gathered)
    torch.testing.assert_close(
        got.gathered, want.gathered.float(), atol=0.15, rtol=0.02
    )
    torch.testing.assert_close(got.query, want.query.float(), atol=0.15, rtol=0.02)
    assert model.parameter_count() == native.parameter_count()
    model.close()


@pytest.mark.gpu
def test_vllm_on_cuda_1_serves_next_to_native_on_cuda_0(tmp_path):
    accelerator, model_spec = tiny(tmp_path, "qwen3")
    devices = accelerator.devices()
    if len(devices) < 2:
        pytest.skip("needs two CUDA GPUs")
    batch = rows([5, 9], torch.Generator().manual_seed(0))

    def load(engine: Engine, device: DeviceInfo) -> EngineModel:
        return accelerator.execute(
            device,
            lambda: engine.load(model_spec, accelerator, device, EngineOptions()),
        )

    def forward(model: EngineModel, device: DeviceInfo) -> torch.Tensor:
        return accelerator.execute(device, lambda: model.forward(batch)).gathered

    warm = load(VllmEngine(), devices[0])
    forward(warm, devices[0])
    warm.close()
    native = load(NativeEngine(), devices[0])
    want = forward(native, devices[0])
    free = torch.cuda.mem_get_info(0)[0]
    model = load(VllmEngine(), devices[1])
    got = forward(model, devices[1])
    assert got.device == torch.device("cuda", 1)
    assert torch.equal(forward(native, devices[0]), want)
    assert torch.cuda.mem_get_info(0)[0] > free - (2 << 30)
    model.close()
    native.close()


@pytest.mark.gpu
def test_vllm_holds_its_estimate_next_to_native_on_one_gpu(tmp_path):
    accelerator, model_spec = tiny(tmp_path, "qwen3")
    device = accelerator.devices()[0]
    batch = rows([5, 9], torch.Generator().manual_seed(0))
    native = NativeEngine().load(model_spec, accelerator, device, EngineOptions())
    want = native.forward(batch).gathered
    free = torch.cuda.mem_get_info(0)[0]
    model = VllmEngine().load(model_spec, accelerator, device, EngineOptions())
    model.forward(batch)
    held = free - torch.cuda.mem_get_info(0)[0]
    needed = estimate_bytes(model_spec, model.parameter_count(), device.accelerator)
    assert held < needed + GIB
    assert torch.equal(native.forward(batch).gathered, want)
    model.close()
    native.close()
