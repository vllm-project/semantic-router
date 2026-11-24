"""Automatic encoder settings depend on the selected worker device and model path."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm_srun import dtypes, encoder_options
from vllm_srun.config import EngineArgs, ModelConfig
from vllm_srun.plugins.base import BackboneSpec, DeviceInfo, DtypePolicy, ModelSpec
from vllm_srun.quantization import QuantizedWeights

AARCH64 = DeviceInfo("cpu", None, "test", bf16=True, arch="aarch64")
ENCODER = ModelSpec(
    "tiny", BackboneSpec("bert", {}, ()), DtypePolicy(), 512, encoder=True
)


@pytest.fixture(autouse=True)
def linux_cpu_only_torch(monkeypatch):
    monkeypatch.setattr(encoder_options, "system", lambda: "Linux")
    for backend in ("cuda", "hip", "xpu"):
        monkeypatch.setattr(torch.version, backend, None, raising=False)


def resolved(args=None, spec=ENCODER, device=AARCH64, engine="native"):
    if args is None:
        args = EngineArgs()
    result = encoder_options.resolve(args, spec, device, engine)
    assert isinstance(result.compile, bool)
    assert isinstance(result.autocast, bool)
    assert isinstance(result.bf16_autocast, bool)
    return result.compile, result.bf16_autocast


@pytest.mark.parametrize("arch", ["aarch64", "arm64", "ARM64"])
@pytest.mark.parametrize("bf16", [False, True])
def test_aarch64_defaults_require_native_bf16_for_autocast_only(arch, bf16):
    assert resolved(device=replace(AARCH64, arch=arch, bf16=bf16)) == (True, bf16)


@pytest.mark.parametrize("backend", ["cuda", "hip", "xpu"])
def test_gpu_torch_builds_do_not_default_to_compile_on_cpu(monkeypatch, backend):
    monkeypatch.setattr(torch.version, backend, "test")
    assert resolved() == (False, True)
    assert resolved(EngineArgs(encoder_enable_compile=True)) == (True, True)


@pytest.mark.parametrize(
    "module,name",
    [
        ("_dynamo.exc", "FailOnRecompileLimitHit"),
        ("_dynamo.config", "specialize_float"),
        ("_inductor.config", "freezing"),
        ("_inductor.config", "freezing_discard_parameters"),
        ("_inductor.config", "cpp_cache_precompile_headers"),
    ],
)
def test_missing_compiler_features_disable_default_and_reject_opt_in(
    monkeypatch, module, name
):
    import importlib

    parent_name, attribute = module.rsplit(".", 1)
    parent = importlib.import_module(f"torch.{parent_name}")
    original = importlib.import_module(f"torch.{module}")
    names = (
        "FailOnRecompileLimitHit",
        "patch",
        "specialize_float",
        "freezing",
        "freezing_discard_parameters",
        "cpp_cache_precompile_headers",
    )
    replacement = SimpleNamespace(
        __name__=original.__name__,
        **{
            key: getattr(original, key)
            for key in names
            if key != name and hasattr(original, key)
        },
    )
    monkeypatch.setattr(parent, attribute, replacement)
    assert resolved() == (False, True)
    assert resolved(EngineArgs(encoder_enable_compile=False)) == (False, True)
    with pytest.raises(ValueError, match=f"encoder_enable_compile.*{name}"):
        resolved(EngineArgs(encoder_enable_compile=True))


def test_missing_compile_api_disables_default_and_rejects_opt_in(monkeypatch):
    monkeypatch.delattr(torch, "compile")
    assert resolved() == (False, True)
    with pytest.raises(ValueError, match=r"missing torch\.compile"):
        resolved(EngineArgs(encoder_enable_compile=True))


def test_missing_compiler_module_disables_default_and_rejects_opt_in(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch._inductor", None)
    assert resolved() == (False, True)
    with pytest.raises(ValueError, match="encoder_enable_compile requires torch"):
        resolved(EngineArgs(encoder_enable_compile=True))


@pytest.mark.parametrize("arch", ["x86_64", "AMD64", None])
def test_other_or_unknown_architectures_stay_off(arch):
    assert resolved(device=replace(AARCH64, arch=arch)) == (False, False)


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5_text", "unknown"])
@pytest.mark.parametrize("dtype", ["auto", "bfloat16"])
def test_unsupported_encoder_backbones_stay_off_and_reject_opt_in(model_type, dtype):
    spec = replace(ENCODER, backbone=replace(ENCODER.backbone, model_type=model_type))
    spec = dtypes.apply(spec, dtype, False)
    policy = encoder_options.resolve(EngineArgs(dtype=dtype), spec, AARCH64, "native")
    assert policy == encoder_options.EncoderPolicy(False, False, False)
    for name in ("encoder_enable_compile", "encoder_enable_autocast"):
        with pytest.raises(ValueError, match=f"{name}.*backbone '{model_type}'"):
            resolved(EngineArgs(dtype=dtype, **{name: True}), spec)
    assert resolved(
        EngineArgs(
            dtype=dtype, encoder_enable_compile=False, encoder_enable_autocast=False
        ),
        spec,
    ) == (False, False)


@pytest.mark.parametrize("model_type", ["bert", "modernbert", "ultrabert"])
def test_supported_encoder_backbones_keep_aarch64_defaults(model_type):
    spec = replace(ENCODER, backbone=replace(ENCODER.backbone, model_type=model_type))
    assert resolved(spec=spec) == (True, True)


@pytest.mark.parametrize("bf16", [False, True])
def test_explicit_true_enables_compatible_non_aarch64_cpus_without_requiring_bf16(bf16):
    args = EngineArgs(encoder_enable_compile=True, encoder_enable_autocast=True)
    assert resolved(args, device=replace(AARCH64, arch="x86_64", bf16=bf16)) == (
        True,
        bf16,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"engine": "onnxruntime"},
        {"engine": "other"},
        {"device": replace(AARCH64, accelerator="cuda", index=0)},
        {"spec": replace(ENCODER, encoder=False)},
        {"spec": replace(ENCODER, kernel_variants={"linear": "float32-packed"})},
        {
            "spec": replace(
                ENCODER, dtype=replace(ENCODER.dtype, reduced_cpu="bfloat16")
            )
        },
        {"spec": replace(ENCODER, dtype=replace(ENCODER.dtype, cpu_weights="float16"))},
        {
            "spec": replace(
                ENCODER,
                backbone=replace(
                    ENCODER.backbone,
                    quantized=QuantizedWeights("int4", ("Linear",), ()),
                ),
            )
        },
    ],
)
@pytest.mark.parametrize("name", ["encoder_enable_compile", "encoder_enable_autocast"])
def test_unsupported_paths_stay_off_and_reject_opt_in(changes, name):
    assert resolved(**changes) == (False, False)
    with pytest.raises(ValueError, match=f"{name} requires "):
        resolved(EngineArgs(**{name: True}), **changes)
    assert resolved(
        EngineArgs(encoder_enable_compile=False, encoder_enable_autocast=False),
        **changes,
    ) == (
        False,
        False,
    )


@pytest.mark.parametrize("reduced", ["bfloat16", "float32-packed", "int8"])
@pytest.mark.parametrize("dtype", ["auto", "float32"])
def test_published_reduced_paths_are_not_replaced(reduced, dtype):
    spec = replace(ENCODER, dtype=replace(ENCODER.dtype, reduced_cpu=reduced))
    assert resolved(EngineArgs(dtype=dtype), dtypes.apply(spec, dtype, False)) == (
        False,
        False,
    )


@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("auto", (True, True)),
        ("float32", (True, False)),
        ("bfloat16", (True, False)),
        ("float16", (False, False)),
    ],
)
def test_explicit_dtype_takes_precedence_even_if_it_matches_published_precision(
    dtype, expected
):
    args = EngineArgs(dtype=dtype)
    assert resolved(args, dtypes.apply(ENCODER, dtype, False)) == expected


def test_published_bf16_weights_do_not_need_automatic_autocast():
    spec = replace(ENCODER, dtype=replace(ENCODER.dtype, cpu_weights="bfloat16"))
    assert resolved(spec=spec) == (True, False)


@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("arch", ["aarch64", "x86_64"])
def test_selections_are_independent_of_each_other_and_automatic_defaults(
    compile, autocast, arch
):
    args = EngineArgs(encoder_enable_compile=compile, encoder_enable_autocast=autocast)
    result = encoder_options.resolve(
        args, ENCODER, replace(AARCH64, arch=arch), "native"
    )
    assert (result.compile, result.autocast, result.bf16_autocast) == (
        compile,
        autocast,
        autocast,
    )


@pytest.mark.parametrize("name", ["encoder_enable_compile", "encoder_enable_autocast"])
def test_disabling_one_aarch64_default_does_not_disable_the_other(name):
    result = encoder_options.resolve(
        EngineArgs(**{name: False}), ENCODER, AARCH64, "native"
    )
    assert result.compile is (name != "encoder_enable_compile")
    assert result.autocast is (name != "encoder_enable_autocast")


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("dtype", ["auto", "float32", "bfloat16"])
def test_autocast_selection_remains_observable_when_dtype_or_hardware_prevents_bf16(
    dtype, bf16
):
    args = EngineArgs(
        encoder_enable_compile=False, encoder_enable_autocast=True, dtype=dtype
    )
    device = replace(AARCH64, bf16=bf16)
    result = encoder_options.resolve(
        args, dtypes.apply(ENCODER, dtype, False), device, "native"
    )
    assert not result.compile and result.autocast
    assert result.bf16_autocast is (dtype == "auto" and bf16)


def test_model_inheritance_is_independent_per_flag():
    args = ModelConfig("m", encoder_enable_compile=False).engine_args(
        EngineArgs(encoder_enable_compile=True, encoder_enable_autocast=True)
    )
    assert not args.encoder_enable_compile and args.encoder_enable_autocast
