import re
from dataclasses import replace

import pytest
import torch
from starlette.testclient import TestClient
from vllm_srun.accel import gpu
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.accel.rocm import ROCmAccelerator
from vllm_srun.api.app import create_app
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PackageError, PlacementError, UnsupportedDeviceError
from vllm_srun.placement import (
    Placement,
    assign_layers,
    auto_order,
    device_kind,
    estimate_bytes,
    parse_device,
    parse_devices,
    place,
    stages,
)
from vllm_srun.plugins import registry
from vllm_srun.plugins.base import (
    BackboneSpec,
    DeviceInfo,
    DtypePolicy,
    ModelSpec,
    PackageRef,
)
from vllm_srun.quantization import FLOAT8, FLOAT8_DEVICES, QuantizedWeights
from vllm_srun.runtime import Runtime
from vllm_srun.split import Split
from vllm_srun.testing.fixtures import write_fixture

SPEC = ModelSpec("tiny", BackboneSpec("qwen3", {}, ()), DtypePolicy(), 1024)
GPU = torch.cuda.is_available()
GIB = 1 << 30


def test_a_grafted_lm_head_counts_toward_placement(tmp_path):
    from safetensors.torch import save_file
    from vllm_srun.placement import lm_head_parameters
    from vllm_srun.plugins.base import LMHeadSpec

    assert lm_head_parameters(SPEC) == 0
    tied = replace(SPEC, backbone=replace(SPEC.backbone, lm_head=LMHeadSpec()))
    assert lm_head_parameters(tied) == 0
    path = tmp_path / "labeldef_lm_head.safetensors"
    save_file({"lm_head.weight": torch.zeros(48, 16)}, str(path))
    grafted = replace(
        SPEC,
        backbone=replace(
            SPEC.backbone, lm_head=LMHeadSpec(tied=False, weight_file=path)
        ),
    )
    assert lm_head_parameters(grafted) == 48 * 16
    save_file({"other.weight": torch.zeros(2)}, str(path))
    with pytest.raises(PackageError, match=r"has no lm_head\.weight"):
        lm_head_parameters(grafted)


def test_parse_device():
    assert parse_device("auto") == ("auto", None)
    assert parse_device("rocm:3") == ("rocm", 3)
    assert parse_device("CPU") == ("cpu", None)
    for bad in ("gpu", "cuda:x", "rocm:-1", ""):
        with pytest.raises(UnsupportedDeviceError, match="--device must be"):
            parse_device(bad)


@pytest.mark.parametrize(
    ("avx512_bf16", "amx", "native"),
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_cpu_devices_report_native_bf16(monkeypatch, avx512_bf16, amx, native):
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: avx512_bf16)
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: amx)
    (device,) = CPUAccelerator().devices()
    assert device.bf16 is native
    assert CPUAccelerator().capabilities(device)["native_bf16"] is native


def test_cpu_placement_and_budget():
    placement = place(SPEC, "cpu", 1_000_000)
    assert placement.device.accelerator == "cpu" and placement.accelerator.validated
    with pytest.raises(PlacementError, match="memory-budget"):
        place(SPEC, "cpu", 10_000_000_000, memory_budget_gib=1)


def test_models_file_memory_budgets_reach_placement(
    tmp_path, qwen3_package, monkeypatch
):
    import vllm_srun.runtime as runtime_module
    from vllm_srun.config import ServeConfig, load_models_file
    from vllm_srun.runtime import Runtime

    path = tmp_path / "models.yaml"
    package = str(qwen3_package)
    path.write_text(
        "models:\n"
        f"  - {{model: {package!r}, name: omitted, device: cpu}}\n"
        f"  - {{model: {package!r}, name: null-budget, device: cpu, memory_budget_gib: null}}\n"
        f"  - {{model: {package!r}, name: fractional, device: cpu, memory_budget_gib: 1.25}}\n",
        encoding="utf-8",
    )
    models = load_models_file(path)
    budgets: list[float | None] = []

    def placing(spec, device, parameters, memory_budget_gib=None, *args):
        budgets.append(memory_budget_gib)
        raise PlacementError("placed")

    monkeypatch.setattr(runtime_module, "place", placing)
    for process_budget, expected in (
        (8.0, [8.0, 8.0, 1.25]),
        (None, [None, None, 1.25]),
    ):
        budgets.clear()
        runtime = Runtime(ServeConfig(models=models, memory_budget_gib=process_budget))
        for served in runtime.served:
            with pytest.raises(PlacementError, match=r"^placed$"):
                served.load()
        assert budgets == expected


@pytest.mark.skipif(GPU, reason="checks the CPU-only fallback")
def test_auto_falls_back_to_cpu_without_gpus():
    assert place(SPEC, "auto", 1000).device.accelerator == "cpu"
    with pytest.raises(PlacementError, match="not available"):
        place(SPEC, "rocm:0", 1000)


@pytest.mark.parametrize(
    ("device", "reason"),
    [
        pytest.param(
            "rocm:0",
            "rocm: not available on this host",
            marks=pytest.mark.skipif(GPU, reason="needs a host without ROCm"),
        ),
        ("cpu:7", "cpu: no device 7"),
        pytest.param(
            "cuda:0,cuda:1",
            "cuda: not available on this host",
            marks=pytest.mark.skipif(GPU, reason="needs a host without CUDA"),
        ),
    ],
)
def test_an_unusable_device_fails_before_the_model_is_resolved(
    monkeypatch, device, reason
):
    import vllm_srun.runtime as runtime_module
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.runtime import Runtime

    def resolve(*args, **kwargs):
        raise AssertionError("the model was resolved before the device was checked")

    monkeypatch.setattr(runtime_module, "resolve", resolve)
    model = ModelConfig(model="vllm-sr/Decision-2.0-Kai-0.6B", device=device)
    with pytest.raises(PlacementError, match=reason):
        Runtime(ServeConfig(models=(model,))).load()


@pytest.mark.parametrize(
    ("device", "listed", "attempts", "reason"),
    [
        ("gpu", None, 1, "UnsupportedDeviceError: --device must be auto or one of"),
        ("cpu:7", None, 1, "UnsupportedDeviceError: .*cpu: no device 7"),
        ("cuda:5", [0], 1, "UnsupportedDeviceError: .*cuda: no device 5"),
        # PyTorch keeps CUDA's first device count until the process exits.
        ("cuda", None, 1, "UnsupportedDeviceError: .*cuda: not available on this"),
        ("cuda:5", None, 1, "UnsupportedDeviceError: .*cuda: not available on this"),
        ("cuda:5", [], 1, "UnsupportedDeviceError: .*cuda: no device 5"),
        # Another driver may still be starting, and memory may be freed.
        ("rocm", None, 3, "PlacementError: .*rocm: not available on this host"),
        ("rocm:5", None, 3, "PlacementError: .*rocm: not available on this host"),
        ("rocm:5", [], 3, "PlacementError: .*rocm: no device 5"),
        ("rocm:5", [0], 1, "UnsupportedDeviceError: .*rocm: no device 5"),
        ("cuda:0", [0], 3, "PlacementError: .*0.0 GiB free"),
    ],
)
def test_only_a_device_that_can_never_serve_is_not_retried(
    tmp_path, monkeypatch, device, listed, attempts, reason
):
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.runtime import Runtime, ServedModel
    from vllm_srun.testing.fixtures import write_fixture

    def devices(self):
        return [
            DeviceInfo(self.name, index, "fake", free_memory=0, bf16=True)
            for index in listed or []
        ]

    for accelerator in (CUDAAccelerator, ROCmAccelerator):
        monkeypatch.setattr(accelerator, "available", lambda self: listed is not None)
        monkeypatch.setattr(accelerator, "devices", devices)
    loads = []
    load = ServedModel.load

    def counted(self):
        loads.append(self.label)
        load(self)

    monkeypatch.setattr(ServedModel, "load", counted)
    package = write_fixture(tmp_path / "package", family="decision2")
    model = ModelConfig(model=str(package), device=device)
    runtime = Runtime(
        ServeConfig(models=(model,), load_attempts=3, load_retry_seconds=0.01)
    )
    runtime.start(background=True)
    try:
        assert not runtime.wait(30)
        assert runtime.health.state == "failed"
        assert len(loads) == attempts
        assert re.match(reason, runtime.served[0].health.reason)
    finally:
        runtime.stop()


@pytest.mark.parametrize("bad_first", [False, True])
def test_a_wrong_device_name_fails_only_its_own_model(tmp_path, bad_first):
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.runtime import Runtime
    from vllm_srun.testing.fixtures import write_fixture

    package = str(write_fixture(tmp_path / "package", family="decision2"))
    good = ModelConfig(model=package, name="good", device="cpu")
    bad = ModelConfig(model=package, name="bad", device="gpu")
    models = (bad, good) if bad_first else (good, bad)
    runtime = Runtime(ServeConfig(models=models, load_retry_seconds=0.01))
    runtime.start(background=True)
    try:
        assert not runtime.wait(30)
        assert runtime.lookup("good").health.state == "ready"
        assert runtime.lookup("bad").health.state == "failed"
    finally:
        runtime.stop()


def test_cuda_and_rocm_are_validated():
    assert CUDAAccelerator.validated is True
    assert ROCmAccelerator.validated is True
    assert CUDAAccelerator.descriptor()["validated"] is True


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm device")
def test_gpu_devices_report_memory_and_bf16():
    accelerator = ROCmAccelerator() if torch.version.hip else CUDAAccelerator()
    devices = accelerator.devices()
    assert devices and devices[0].total_memory and devices[0].index == 0


def test_unvalidated_devices_parse():
    assert parse_device("xpu:1") == ("xpu", 1)
    assert parse_device("mps") == ("mps", None)
    assert parse_device("npu:1") == ("npu", 1)


def test_device_names_and_the_auto_order_come_from_the_accelerators():
    assert auto_order() == ["rocm", "cuda", "cpu"]
    assert CPUAccelerator.descriptor()["auto_priority"] == 100
    with pytest.raises(PlacementError, match="one of cpu, cuda, mps, npu, rocm, xpu"):
        parse_device("tpu:0")
    assert device_kind("rocm:1") == "rocm"
    if not GPU:
        assert device_kind("auto") == "cpu"


GATED_DELTA_BACKBONE = BackboneSpec("qwen3_5_text", {}, ())
GATED_DELTA = ModelSpec(
    "Decision-2.0-Eos-0.8B",
    GATED_DELTA_BACKBONE,
    DtypePolicy(),
    1024,
    requires=GATED_DELTA_BACKBONE.requires,
)


def test_only_the_qwen3_5_backbone_requires_lapack_on_the_cpu():
    assert GATED_DELTA_BACKBONE.requires == {"cpu": ("lapack",)}
    for model_type in ("qwen3", "modernbert"):
        assert BackboneSpec(model_type, {}, ()).requires == {}


@pytest.mark.parametrize("lapack", [True, False])
def test_a_cpu_without_lapack_refuses_models_that_require_it(monkeypatch, lapack):
    monkeypatch.setattr(torch._C, "has_lapack", lapack)
    (device,) = CPUAccelerator().devices()
    assert CPUAccelerator().capabilities(device)["lapack"] is lapack
    assert place(SPEC, "cpu", 1000).device.accelerator == "cpu"
    if lapack:
        assert place(GATED_DELTA, "cpu", 1000).device.accelerator == "cpu"
        return
    with pytest.raises(UnsupportedDeviceError) as refused:
        place(GATED_DELTA, "cpu", 1000)
    message = str(refused.value)
    assert message.startswith("no device can serve Decision-2.0-Eos-0.8B: cpu: ")
    assert "built without LAPACK" in message
    assert "the router's CPU image" in message and "a GPU device" in message


def test_nvfp4_weights_require_fp4_tensor_cores_everywhere():
    from vllm_srun.plugins.registry import names
    from vllm_srun.quantization import NVFP4, QuantizedWeights

    nvfp4 = QuantizedWeights(NVFP4, targets=("Linear",), ignore=(), group_size=16)
    everywhere = dict.fromkeys(names("accelerators"), ("nvfp4",))
    assert BackboneSpec("qwen3_5_text", {}, (), quantized=nvfp4).requires == {
        **everywhere,
        "cpu": ("lapack", "nvfp4"),
    }
    assert BackboneSpec("qwen3", {}, (), quantized=nvfp4).requires == everywhere


def test_a_pytorch_without_the_private_lapack_flag_still_places_on_the_cpu(
    monkeypatch,
):
    monkeypatch.delattr(torch._C, "has_lapack")
    (device,) = CPUAccelerator().devices()
    assert CPUAccelerator().capabilities(device)["lapack"] is True
    assert place(GATED_DELTA, "cpu", 1000).device.accelerator == "cpu"


def test_the_refusal_comes_before_any_weights_load_and_is_final(
    monkeypatch, qwen3_package, qwen35_package
):
    import vllm_srun.runtime as runtime_module
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.engines.native.engine import NativeEngine
    from vllm_srun.runtime import Runtime

    monkeypatch.setattr(torch._C, "has_lapack", False)
    loads, placements = [], []
    load, placed = NativeEngine.load, runtime_module.place

    def counted(self, spec, *args, **kwargs):
        loads.append(spec.name)
        return load(self, spec, *args, **kwargs)

    def placing(spec, *args, **kwargs):
        placements.append(spec.name)
        return placed(spec, *args, **kwargs)

    monkeypatch.setattr(NativeEngine, "load", counted)
    monkeypatch.setattr(runtime_module, "place", placing)
    models = (
        ModelConfig(model=str(qwen35_package), name="gated", device="cpu"),
        ModelConfig(model=str(qwen3_package), name="dense", device="cpu"),
    )
    runtime = Runtime(ServeConfig(models=models, load_retry_seconds=0.01))
    runtime.start(background=True)
    try:
        runtime.wait(timeout=60)
        gated, dense = runtime.lookup("gated"), runtime.lookup("dense")
        assert gated.health.state == "failed"
        assert gated.health.reason.startswith("UnsupportedDeviceError: ")
        assert "built without LAPACK" in gated.health.reason
        assert dense.health.ready
        assert loads == ["Decision-2.0-Tiny-Qwen3"]
        assert placements.count("Decision-2.0-Tiny-Qwen3.5") == 1
    finally:
        runtime.stop()


@pytest.mark.parametrize(
    ("family", "variant", "requires"),
    [
        ("decision2", "qwen3_5", {"cpu": ("lapack",)}),
        ("decision2", "qwen3", {}),
        ("decision1", "qwen3.5-decision", {"cpu": ("lapack",)}),
        ("decision1", "vela-encoder", {}),
        ("vela2", "decoder", {"cpu": ("lapack",)}),
        ("vela2", "encoder", {}),
    ],
)
def test_the_qwen3_5_families_require_lapack_on_the_cpu(
    tmp_path, family, variant, requires
):
    from vllm_srun.plugins import registry
    from vllm_srun.plugins.base import PackageRef
    from vllm_srun.testing.fixtures import write_fixture

    package = write_fixture(tmp_path / "package", family=family, variant=variant)
    plugin = registry.plugin("families", family).load()()
    assert plugin.describe(plugin.verify(PackageRef(package))).requires == requires


D3_PARAMETERS = 26_086_635_760
D3 = ModelSpec(
    "d3",
    GATED_DELTA_BACKBONE,
    DtypePolicy(autocast=None, bf16_resident=False, gpu_weights="bfloat16"),
    262_144,
    requires=GATED_DELTA_BACKBONE.requires,
)
# Loaded parameters, and the device memory above the idle baseline that
# loading plus the model card's text, image and video requests reached in
# Engine mode on MI325X (docs/records/decision3-device-memory.md).
DECISION3_PEAKS_GIB = {
    "d3": (D3_PARAMETERS, 50.28),
    "d3-flash": (8_393_739_504, 17.21),
    "d3-mini": (4_539_918_336, 10.09),
    "d3-nano": (2_213_763_904, 5.74),
    "d3-lite": (853_247_040, 3.13),
    "d3-edge": (594_582_720, 2.61),
}


def test_the_estimate_counts_weights_in_the_dtype_the_device_holds():
    billion = 1_000_000_000
    assert estimate_bytes(SPEC, billion, "rocm") == 4 * billion + 2 * GIB
    assert estimate_bytes(SPEC, billion, "cpu") == 4 * billion + 2 * GIB
    assert estimate_bytes(D3, billion, "rocm") == 2_200_000_000 + 2 * GIB
    assert estimate_bytes(D3, billion, "cpu") == 4 * billion + 2 * GIB
    bf16_on_cpu = replace(D3, dtype=replace(D3.dtype, cpu_weights="bfloat16"))
    assert estimate_bytes(bf16_on_cpu, billion, "cpu") == 2_200_000_000 + 2 * GIB


def test_d3_on_a_cpu_needs_its_fp32_size_unless_it_runs_bfloat16(monkeypatch):
    monkeypatch.setattr(ROCmAccelerator, "available", lambda self: False)
    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: False)
    monkeypatch.setattr(torch._C, "has_lapack", True)
    with pytest.raises(
        PlacementError, match=r"cpu: d3 needs about 99\.2 GiB, above --memory-budget 64"
    ):
        place(D3, "cpu", D3_PARAMETERS, 64)
    placement = place(D3, "cpu", D3_PARAMETERS, 64, dtype="bfloat16")
    assert placement.estimated_bytes / GIB == pytest.approx(55.45, abs=0.01)


AMD_BF16 = "cpu:x86_64:avx512:bf16_native:amd"
D3_RECORDED = replace(
    D3, dtype=replace(D3.dtype, cpu_bf16_references=frozenset({AMD_BF16}))
)


def cpu_host(monkeypatch, key, bf16=True):
    monkeypatch.setattr(ROCmAccelerator, "available", lambda self: False)
    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: False)
    monkeypatch.setattr(torch._C, "has_lapack", True)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: bf16)
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    accelerator = CPUAccelerator()
    (device,) = accelerator.devices()
    return accelerator, device


def test_auto_holds_bf16_only_on_a_native_cpu_class_with_its_own_references(
    monkeypatch,
):
    from vllm_srun import dtypes

    accelerator, device = cpu_host(monkeypatch, AMD_BF16)
    consenting = replace(
        D3_RECORDED,
        dtype=replace(
            D3_RECORDED.dtype, reduced_cpu="int8", approximate_cpu_kernels=True
        ),
    )
    held = dtypes.on_host(consenting, "auto", accelerator, device).dtype
    assert held.cpu_weights == "bfloat16"
    # The consents rest on records at the policy's own precision, FP32.
    assert held.reduced_cpu is None and held.approximate_cpu_kernels is False
    assert dtypes.published(held, False) == "bfloat16"
    # Explicit dtypes keep their meaning.
    for explicit in ("bfloat16", "float32"):
        assert dtypes.on_host(D3_RECORDED, explicit, accelerator, device) is D3_RECORDED
    # No references for the class (another vendor, or none recorded).
    assert dtypes.on_host(D3, "auto", accelerator, device) is D3
    _, intel = cpu_host(monkeypatch, "cpu:x86_64:avx512:bf16_native:intel")
    assert dtypes.on_host(D3_RECORDED, "auto", CPUAccelerator(), intel) is D3_RECORDED
    # A class whose BF16 is emulated stays FP32, references or not.
    emulated_key = "cpu:x86_64:avx2:bf16_emulated:amd"
    emulated_spec = replace(
        D3, dtype=replace(D3.dtype, cpu_bf16_references=frozenset({emulated_key}))
    )
    accelerator, emulated = cpu_host(monkeypatch, emulated_key, bf16=False)
    assert dtypes.on_host(emulated_spec, "auto", accelerator, emulated) is emulated_spec
    # A package already in BF16 on CPUs (quantized) is unchanged.
    accelerator, device = cpu_host(monkeypatch, AMD_BF16)
    quantized = replace(
        D3_RECORDED, dtype=replace(D3_RECORDED.dtype, cpu_weights="bfloat16")
    )
    assert dtypes.on_host(quantized, "auto", accelerator, device) is quantized


def test_d3_is_placed_at_its_bf16_size_where_auto_holds_bf16(monkeypatch):
    cpu_host(monkeypatch, AMD_BF16)
    placement = place(D3_RECORDED, "cpu", D3_PARAMETERS, 64)
    assert placement.estimated_bytes / GIB == pytest.approx(55.45, abs=0.01)
    # Loading again in FP32 after a BF16 golden mismatch needs the FP32 size.
    with pytest.raises(PlacementError, match=r"needs about 99\.2 GiB"):
        place(D3_RECORDED, "cpu", D3_PARAMETERS, 64, cpu_bf16=False)
    cpu_host(monkeypatch, "cpu:x86_64:avx512:bf16_native:intel")
    with pytest.raises(PlacementError, match=r"needs about 99\.2 GiB"):
        place(D3_RECORDED, "cpu", D3_PARAMETERS, 64)


def test_a_bf16_resident_family_counts_its_bf16_linear_weights_on_gpus():
    billion, linear = 1_000_000_000, 750_000_000
    held = 1_500_000_000 + 150_000_000 + 4 * 250_000_000
    assert estimate_bytes(SPEC, billion, "cuda", linear) == held + 2 * GIB
    assert estimate_bytes(SPEC, billion, "cpu", linear) == 4 * billion + 2 * GIB
    fp32 = replace(SPEC, dtype=replace(SPEC.dtype, bf16_resident=False))
    assert estimate_bytes(fp32, billion, "cuda", linear) == 4 * billion + 2 * GIB
    assert estimate_bytes(D3, billion, "cuda", linear) == 2_200_000_000 + 2 * GIB


# docs/records/bf16-resident-device-memory.md: parameters, BF16-stored Linear
# parameters and the peak with short requests on an RTX 4090, which had
# 22.8 GiB free.
BF16_RESIDENT_PEAKS_GIB = {
    "Decision-2.0-Lux-9B": (7_940_895_744, 6_918_504_448, 19.03),
    "Vela-2.0-9B": (7_949_850_627, 6_918_504_448, 18.48),
}
RTX_4090_FREE_GIB = 22.8


@pytest.mark.parametrize("model", sorted(BF16_RESIDENT_PEAKS_GIB))
def test_the_estimate_covers_each_measured_bf16_resident_peak_on_a_24_gb_gpu(model):
    parameters, bf16, peak = BF16_RESIDENT_PEAKS_GIB[model]
    needed = estimate_bytes(SPEC, parameters, "cuda", bf16) / GIB
    assert peak + 0.6 <= needed < RTX_4090_FREE_GIB


def test_an_explicit_dtype_is_estimated_as_it_holds_the_weights(monkeypatch):
    _one_rocm_device(monkeypatch, 22.8)
    parameters, bf16, _ = BF16_RESIDENT_PEAKS_GIB["Decision-2.0-Lux-9B"]
    published = place(SPEC, "rocm:0", parameters, bf16_parameters=bf16)
    with pytest.raises(PlacementError, match=r"needs about 31\.6 GiB, 22\.8 GiB free"):
        place(SPEC, "rocm:0", parameters, bf16_parameters=bf16, dtype="float32")
    # BF16 autocast is the published precision on a GPU, so bfloat16 keeps it.
    held = place(SPEC, "rocm:0", parameters, bf16_parameters=bf16, dtype="bfloat16")
    assert held.estimated_bytes == published.estimated_bytes
    _one_rocm_device(monkeypatch, 70.2)
    with pytest.raises(PlacementError, match=r"needs about 99\.2 GiB, 70\.2 GiB free"):
        place(D3, "rocm:0", D3_PARAMETERS, dtype="float32")


def test_float32_needs_no_bf16_support(monkeypatch):
    _one_rocm_device(monkeypatch, 40.0)
    (device,) = ROCmAccelerator().devices()
    monkeypatch.setattr(
        ROCmAccelerator, "devices", lambda self: [replace(device, bf16=False)]
    )
    with pytest.raises(PlacementError, match="no BF16 support"):
        place(SPEC, "rocm:0", 1_000_000)
    assert place(SPEC, "rocm:0", 1_000_000, dtype="float32").device.index == 0


# "all" is a stock checkpoint (the Qwen base under Decision-2.0-Vega-27B): its
# embeddings, norms and convolutions are BF16 too, but stay FP32 on the GPU.
@pytest.mark.parametrize("stored", ["linear", "all"])
def test_the_bf16_count_is_what_the_native_engine_holds_on_a_gpu(tmp_path, stored):
    from vllm_srun.engines.native.engine import (
        bf16_resident_parameters,
        build_on_meta,
    )
    from vllm_srun.engines.native.weights import keep_linear_bf16, load_backbone
    from vllm_srun.testing.fixtures import qwen3_5_config, random_backbone, save

    config = qwen3_5_config(384)
    state = random_backbone("qwen3_5_text", config, seed=3)
    if stored == "all":
        state = {name: value.to(torch.bfloat16) for name, value in state.items()}
    save({f"backbone.{n}": v for n, v in state.items()}, tmp_path / "m.safetensors")
    spec = BackboneSpec(
        config["model_type"], config, (tmp_path / "m.safetensors",), "backbone."
    )
    module = build_on_meta(spec)
    load_backbone(module, spec.weight_files, spec.weight_prefix)
    keep_linear_bf16(module)
    held = sum(p.numel() for p in module.parameters() if p.dtype == torch.bfloat16)
    assert 0 < held < sum(p.numel() for p in module.parameters())
    assert bf16_resident_parameters(spec) == held


@pytest.mark.parametrize("model", sorted(DECISION3_PEAKS_GIB))
def test_the_estimate_covers_each_measured_decision3_peak_with_margin(model):
    parameters, peak = DECISION3_PEAKS_GIB[model]
    needed = estimate_bytes(D3, parameters, "rocm") / GIB
    assert needed >= 1.1 * peak and needed >= peak + 0.6
    assert needed < (4 * parameters + 2 * GIB) / GIB


def _one_rocm_device(monkeypatch, free_gib):
    device = DeviceInfo(
        accelerator="rocm",
        index=0,
        name="AMD Instinct MI300X",
        total_memory=192 * GIB,
        free_memory=int(free_gib * GIB),
        bf16=True,
    )
    monkeypatch.setattr(ROCmAccelerator, "available", lambda self: True)
    monkeypatch.setattr(ROCmAccelerator, "devices", lambda self: [device])
    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: False)
    monkeypatch.setattr(torch._C, "has_lapack", False)


def test_d3_fits_the_free_memory_of_a_shared_gpu(monkeypatch):
    _one_rocm_device(monkeypatch, 70.2)
    placement = place(D3, "auto", D3_PARAMETERS)
    assert placement.device.label == "rocm:0"
    assert placement.estimated_bytes / GIB == pytest.approx(55.45, abs=0.01)


def test_a_full_gpu_states_need_and_free_memory_before_the_cpu(monkeypatch):
    _one_rocm_device(monkeypatch, 40.0)
    with pytest.raises(PlacementError) as refused:
        place(D3, "auto", D3_PARAMETERS)
    assert type(refused.value) is PlacementError
    message = str(refused.value)
    assert message.startswith(
        "no device can serve d3: rocm:0: d3 needs about 55.4 GiB, 40.0 GiB free; cpu: "
    )
    assert "built without LAPACK" in message
    assert "cuda" not in message


def test_an_fp8_package_refuses_devices_without_fp8_units_before_loading(
    monkeypatch,
):
    _one_rocm_device(monkeypatch, 70.2)
    backbone = replace(D3.backbone, quantized=QuantizedWeights(FLOAT8, ("Linear",), ()))
    fp8 = replace(D3, backbone=backbone, requires=backbone.requires)
    monkeypatch.setattr(gpu, "float8_format", lambda device: torch.float8_e4m3fnuz)
    assert place(fp8, "rocm:0", D3_PARAMETERS).device.label == "rocm:0"
    monkeypatch.setattr(gpu, "float8_format", lambda device: None)
    for device in ("rocm:0", "cpu"):
        with pytest.raises(UnsupportedDeviceError) as refused:
            place(fp8, device, D3_PARAMETERS)
        assert f"{device}: {FLOAT8_DEVICES}" in str(refused.value)


def test_a_host_without_gpus_still_names_the_accelerators_it_lacks(monkeypatch):
    monkeypatch.setattr(ROCmAccelerator, "available", lambda self: False)
    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: False)
    monkeypatch.setattr(torch._C, "has_lapack", False)
    with pytest.raises(PlacementError) as refused:
        place(D3, "auto", D3_PARAMETERS)
    assert str(refused.value).startswith(
        "no device can serve d3: rocm: not available on this host; "
        "cuda: not available on this host; cpu: this PyTorch is built without LAPACK"
    )


def _fake_cuda_host(monkeypatch, *, integrated, cuda_free_gib, total_gib=120.0):
    """A one-GPU CUDA host; ``integrated=None`` leaves off the ``is_integrated`` flag."""
    from types import SimpleNamespace

    if integrated is None:
        properties = SimpleNamespace(
            name="Discrete GPU", total_memory=int(total_gib * GIB)
        )
    else:
        properties = SimpleNamespace(
            name="Shared GPU",
            total_memory=int(total_gib * GIB),
            is_integrated=integrated,
        )
    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda *args: (int(cuda_free_gib * GIB), int(total_gib * GIB)),
    )
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)


def _fake_host_memory(monkeypatch, available_gib, limit_gib=None):
    monkeypatch.setattr(
        gpu, "_host_mem_available_bytes", lambda: int(available_gib * GIB)
    )
    monkeypatch.setattr(
        gpu,
        "_cgroup_limit_bytes",
        lambda: None if limit_gib is None else int(limit_gib * GIB),
    )


def test_an_integrated_gpu_reports_host_mem_available(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=0.5)
    _fake_host_memory(monkeypatch, 60.0)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(60.0 * GIB)


@pytest.mark.parametrize(
    "flag, integrated", [(True, True), (False, False), (None, False)]
)
def test_a_gpu_reports_whether_it_is_integrated(monkeypatch, flag, integrated):
    _fake_cuda_host(monkeypatch, integrated=flag, cuda_free_gib=3.0)
    (device,) = CUDAAccelerator().devices()
    assert device.integrated is integrated


def test_an_integrated_gpu_admits_a_model_that_fits_host_memory(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=0.5)
    _fake_host_memory(monkeypatch, 1.0)
    with pytest.raises(PlacementError, match=r"1\.0 GiB free"):
        place(SPEC, "cuda:0", 1_000_000_000)
    _fake_host_memory(monkeypatch, 60.0)
    assert place(SPEC, "cuda:0", 1_000_000_000).device.label == "cuda:0"


def test_a_discrete_gpu_keeps_mem_get_info(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=False, cuda_free_gib=3.0)
    _fake_host_memory(monkeypatch, 60.0)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(3.0 * GIB)


def test_a_gpu_without_the_integrated_flag_keeps_mem_get_info(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=None, cuda_free_gib=3.0)
    _fake_host_memory(monkeypatch, 60.0)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(3.0 * GIB)


def test_integrated_free_memory_clamps_to_the_device_size(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=0.5, total_gib=120.0)
    _fake_host_memory(monkeypatch, 200.0)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(120.0 * GIB)


def test_integrated_free_memory_respects_the_container_limit(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=0.5)
    _fake_host_memory(monkeypatch, 60.0, limit_gib=10.0)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(10.0 * GIB)


def test_an_integrated_gpu_falls_back_to_mem_get_info_without_host_memory(
    monkeypatch,
):
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=2.2, total_gib=121.0)
    monkeypatch.setattr(gpu, "_host_mem_available_bytes", lambda: None)
    monkeypatch.setattr(gpu, "_cgroup_limit_bytes", lambda: None)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(2.2 * GIB)


def test_gb10_integrated_gpu_admits_a_model_from_host_memory(monkeypatch):
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=2.2, total_gib=121.0)
    _fake_host_memory(monkeypatch, 104.0)
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == int(104 * GIB)
    assert place(SPEC, "cuda:0", 1_000_000_000).device.label == "cuda:0"
    _fake_cuda_host(monkeypatch, integrated=False, cuda_free_gib=2.2, total_gib=121.0)
    with pytest.raises(PlacementError, match=r"2\.2 GiB free"):
        place(SPEC, "cuda:0", 1_000_000_000)


def _write_cgroup(root, *parts, content):
    target = root.joinpath(*parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target


def test_cgroup_limit_subtracts_current_usage(tmp_path, monkeypatch):
    limit, used = int(8.0 * GIB), (617 * 1024 * 1024)
    _write_cgroup(tmp_path, "memory.max", content=str(limit))
    _write_cgroup(tmp_path, "memory.current", content=str(used))
    proc = _write_cgroup(tmp_path, "cgroup", content="0::/\n")
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == limit - used
    monkeypatch.setattr(gpu, "_host_mem_available_bytes", lambda: int(60.0 * GIB))
    assert (
        gpu.host_free_bytes(
            int(120.0 * GIB), cgroup_root=str(tmp_path), proc_path=str(proc)
        )
        == limit - used
    )


def test_nested_service_cgroup_reads_the_service_limit(tmp_path, monkeypatch):
    limit, used = int(1.0 * GIB), (100 * 1024 * 1024)
    _write_cgroup(tmp_path, "memory.max", content="max\n")
    _write_cgroup(
        tmp_path,
        "system.slice/myservice.service/memory.max",
        content=str(limit),
    )
    _write_cgroup(
        tmp_path,
        "system.slice/myservice.service/memory.current",
        content=str(used),
    )
    proc = _write_cgroup(
        tmp_path, "cgroup", content="0::/system.slice/myservice.service\n"
    )
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == limit - used
    _fake_cuda_host(monkeypatch, integrated=True, cuda_free_gib=0.5)
    monkeypatch.setattr(gpu, "_CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu, "_PROC_SELF_CGROUP", str(proc))
    monkeypatch.setattr(gpu, "_host_mem_available_bytes", lambda: int(98.74 * GIB))
    (device,) = CUDAAccelerator().devices()
    assert device.free_memory == limit - used


def test_host_cgroupns_container_reads_its_nested_limit(tmp_path, monkeypatch):
    limit, used = int(8.0 * GIB), (300 * 1024 * 1024)
    _write_cgroup(tmp_path, "memory.max", content="max\n")
    _write_cgroup(tmp_path, "docker/abc123/memory.max", content=str(limit))
    _write_cgroup(tmp_path, "docker/abc123/memory.current", content=str(used))
    proc = _write_cgroup(tmp_path, "cgroup", content="0::/docker/abc123\n")
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == limit - used


def test_v1_nested_limit_subtracts_usage(tmp_path):
    limit, used = int(8.0 * GIB), (617 * 1024 * 1024)
    _write_cgroup(
        tmp_path, "memory/memory.limit_in_bytes", content="9223372036854771712\n"
    )
    _write_cgroup(
        tmp_path,
        "memory/kubepods/pod123/memory.limit_in_bytes",
        content=str(limit),
    )
    _write_cgroup(
        tmp_path,
        "memory/kubepods/pod123/memory.usage_in_bytes",
        content=str(used),
    )
    proc = _write_cgroup(
        tmp_path,
        "cgroup",
        content="2:memory:/kubepods/pod123\n1:name=systemd:/kubepods/pod123\n",
    )
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == limit - used


def test_nested_limits_take_the_minimum_ancestor(tmp_path):
    parent, child = int(4.0 * GIB), int(8.0 * GIB)
    _write_cgroup(tmp_path, "memory.max", content="max\n")
    _write_cgroup(tmp_path, "parent/memory.max", content=str(parent))
    _write_cgroup(tmp_path, "parent/memory.current", content="0\n")
    _write_cgroup(tmp_path, "parent/child/memory.max", content=str(child))
    _write_cgroup(tmp_path, "parent/child/memory.current", content="0\n")
    proc = _write_cgroup(tmp_path, "cgroup", content="0::/parent/child\n")
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == parent


def test_unresolvable_cgroup_falls_back_to_the_root_files(tmp_path):
    limit, used = int(8.0 * GIB), (617 * 1024 * 1024)
    _write_cgroup(tmp_path, "memory.max", content=str(limit))
    _write_cgroup(tmp_path, "memory.current", content=str(used))
    missing = tmp_path / "no-cgroup"
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(missing)) == limit - used


def test_v2_remaining_excludes_inactive_file_cache(tmp_path):
    limit = int(24.0 * GIB)
    anon = int(1.0 * GIB)
    inactive = int(11.2 * GIB)
    _write_cgroup(tmp_path, "memory.max", content=str(limit))
    _write_cgroup(tmp_path, "memory.current", content=str(anon + inactive))
    _write_cgroup(
        tmp_path,
        "memory.stat",
        content=f"anon {anon}\nactive_file 0\ninactive_file {inactive}\n",
    )
    proc = _write_cgroup(tmp_path, "cgroup", content="0::/\n")
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == limit - anon


def test_v1_remaining_excludes_inactive_file_cache(tmp_path):
    limit = int(8.0 * GIB)
    anon = int(1.0 * GIB)
    inactive = int(6.0 * GIB)
    _write_cgroup(
        tmp_path, "memory/memory.limit_in_bytes", content="9223372036854771712\n"
    )
    _write_cgroup(
        tmp_path,
        "memory/kubepods/pod123/memory.limit_in_bytes",
        content=str(limit),
    )
    _write_cgroup(
        tmp_path,
        "memory/kubepods/pod123/memory.usage_in_bytes",
        content=str(anon + inactive),
    )
    _write_cgroup(
        tmp_path,
        "memory/kubepods/pod123/memory.stat",
        content=f"total_anon {anon}\ntotal_active_file 0\ntotal_inactive_file {inactive}\n",
    )
    proc = _write_cgroup(
        tmp_path,
        "cgroup",
        content="2:memory:/kubepods/pod123\n1:name=systemd:/kubepods/pod123\n",
    )
    assert gpu._cgroup_limit_bytes(str(tmp_path), str(proc)) == limit - anon


def test_a_device_list_names_distinct_cuda_devices():
    assert parse_devices("cuda:1") == ("cuda", (1,))
    assert parse_devices("auto") == ("auto", (None,))
    assert parse_devices("cuda:1, cuda:0") == ("cuda", (1, 0))
    assert device_kind("cuda:0,cuda:1") == "cuda"
    for bad, reason in (
        ("auto,cuda:1", "auto takes one device"),
        ("cuda:0,rocm:1", "devices of one accelerator"),
        ("cpu,cpu", "across cuda devices only"),
        ("rocm:0,rocm:1", "across cuda devices only"),
        ("cuda,cuda:1", "distinct devices with :N"),
        ("cuda:0,cuda:0", "distinct devices with :N"),
        ("cuda:0,", "must be auto or one of"),
    ):
        with pytest.raises(PlacementError, match=reason):
            parse_devices(bad)


def test_layers_go_to_devices_in_contiguous_ranges_by_room():
    assert assign_layers([1, 1, 1, 1], [10, 10]) == (0, 0, 1, 1)
    assert assign_layers([1, 1, 1, 1], [30, 10]) == (0, 0, 0, 1)
    assert assign_layers([1, 1, 1, 1], [float("inf"), float("inf")]) == (0, 0, 1, 1)
    assert assign_layers([1, 1, 1, 9], [10, 10]) == (0, 0, 0, 1)
    assert assign_layers([10, 10, 10, 10], [19, 30]) == (0, 1, 1, 1)
    assert assign_layers([1, 1, 9, 1], [2, 1, 20]) == (0, 1, 2, 2)
    assert assign_layers([1, 1, 1, 1], [3, 0.5]) is None
    assert assign_layers([1], [10, 10]) is None
    assert assign_layers([4, 4], [3, 10]) is None


def test_stages_report_each_devices_layer_range():
    split = Split((torch.device("cuda", 0), torch.device("cuda", 1)), (0, 0, 0, 1))
    assert stages(split) == [
        {"device": "cuda:0", "layers": [0, 2]},
        {"device": "cuda:1", "layers": [3, 3]},
    ]
    one, two = (DeviceInfo("cuda", index, "fake") for index in (0, 1))
    placement = Placement(CUDAAccelerator(), one, 0, (one, two), split)
    assert placement.label == "cuda:0,cuda:1"
    assert Placement(CUDAAccelerator(), one, 0).label == "cuda:0"


@pytest.fixture()
def fake_gpus(monkeypatch):
    free = {0: 40 * GIB, 1: 40 * GIB, 2: 40 * GIB}

    def devices(self):
        return [
            DeviceInfo(
                "cuda",
                index,
                "fake",
                total_memory=80 * GIB,
                free_memory=memory,
                bf16=True,
                arch="sm_90",
            )
            for index, memory in free.items()
        ]

    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: True)
    monkeypatch.setattr(CUDAAccelerator, "devices", devices)
    return free


@pytest.fixture()
def qwen35_spec(tmp_path):
    package = write_fixture(tmp_path / "package", family="decision2", variant="qwen3_5")
    family = registry.plugin("families", "decision2").load()()
    verified = family.verify(PackageRef(package))
    return family.describe(verified), verified.loaded_parameters


def test_a_device_list_splits_the_layers_by_free_memory(fake_gpus, qwen35_spec):
    spec, parameters = qwen35_spec
    placement = place(spec, "cuda:1,cuda:0", parameters)
    assert placement.device.index == 1
    assert [device.index for device in placement.devices] == [1, 0]
    assert placement.split is not None
    assert placement.split.devices == (torch.device("cuda", 1), torch.device("cuda", 0))
    assert placement.split.layers == (0, 0, 1, 1)
    assert placement.label == "cuda:1,cuda:0"
    fake_gpus[1] = 40 * GIB + 1
    fake_gpus[0] = 2 * GIB + 300_000
    lopsided = place(spec, "cuda:1,cuda:0", parameters)
    assert lopsided.split is not None and lopsided.split.layers == (0, 0, 0, 1)


def test_a_split_needs_room_for_every_stage(fake_gpus, qwen35_spec):
    spec, parameters = qwen35_spec
    with pytest.raises(PlacementError, match="cuda:0,cuda:1 have about"):
        place(spec, "cuda:0,cuda:1", 30 * 10**9)
    with pytest.raises(PlacementError, match="under --memory-budget 2"):
        place(spec, "cuda:0,cuda:1", parameters, memory_budget_gib=2)
    with pytest.raises(PlacementError, match="cuda: no device 7"):
        place(spec, "cuda:0,cuda:7", parameters)


def test_only_qwen3_5_backbones_split(fake_gpus):
    with pytest.raises(PlacementError, match="splits qwen3_5_text backbones only"):
        place(SPEC, "cuda:0,cuda:1", 1000)


def test_an_engine_that_cannot_split_refuses_a_device_list(
    fake_gpus, qwen35_package, monkeypatch
):
    from vllm_srun.engines.native.engine import NativeEngine

    monkeypatch.setattr(NativeEngine, "splits", False)
    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(qwen35_package), device="cuda:0,cuda:1"),),
            load_retry_seconds=0.01,
        )
    )
    client = TestClient(create_app(runtime))
    runtime.start(background=True)
    try:
        assert not runtime.wait(timeout=60)
        assert client.get("/health").json()["reason"] == (
            "UnsupportedArgumentError: the native engine cannot run a model "
            "across a --device list"
        )
    finally:
        runtime.stop()


def test_a_split_model_takes_every_device_lock_in_index_order(monkeypatch):
    taken = []

    class Recorded:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            taken.append(self.index)

        def __exit__(self, *exc):
            taken.append(-1)

    monkeypatch.setattr(gpu, "device_lock", Recorded)
    monkeypatch.setattr(
        CUDAAccelerator, "execute", lambda self, device, work: (device.index, work())
    )
    devices = [DeviceInfo("cuda", index, "fake") for index in (2, 0, 1)]
    result = CUDAAccelerator().execute_all(devices, lambda: list(taken))
    assert result == (2, [0, 1, 2])
    assert taken == [0, 1, 2, -1, -1, -1]
