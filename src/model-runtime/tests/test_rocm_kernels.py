"""The ROCm accelerator registers the fused gated-delta prep of the default convolution only on gfx942.

The kernel modules are replaced by stand-ins so the registration runs without Triton or a GPU.
"""

from __future__ import annotations

import sys
import types

import pytest
from vllm_srun.accel import gpu, rocm
from vllm_srun.accel.kernels import INVARIANT
from vllm_srun.plugins.base import DeviceInfo


@pytest.fixture
def stand_ins(monkeypatch):
    fused = types.ModuleType("vllm_srun.accel.triton_gfx942")
    for name in (*rocm.FUSED, *rocm.FUSED_GATED_DELTA, "head_prep"):
        setattr(fused, name, lambda *args, _name=name: _name)
    fp64 = types.ModuleType("vllm_srun.accel.triton_fp64_conv")
    fp64.FP64_ACCUMULATE = "fp64_accumulate"
    fp64.FP64_NAIVE = "fp64_naive"
    fp64.fp64_conv = lambda default, minimum=None: default
    fp64.gdn_prep_fp64 = lambda *args: "gdn_prep_fp64"
    rms = types.ModuleType("vllm_srun.accel.triton_rms_norm")
    rms.rms_norm = lambda *args: "rms_norm"
    fp8 = types.ModuleType("vllm_srun.accel.triton_fp8")
    fp8.silu_mul_codes = fp8.sigmoid_gate_codes = lambda *args: "codes"
    tiles = types.ModuleType("vllm_srun.accel.triton_branch_attention")
    tiles.branch_attention = lambda *args: "branch_attention"
    sandwich = types.ModuleType("vllm_srun.accel.triton_sandwich")
    sandwich.norm_add_rmsnorm = lambda *args: "norm_add_rmsnorm"
    for name, module in (
        ("triton_gfx942", fused),
        ("triton_fp64_conv", fp64),
        ("triton_rms_norm", rms),
        ("triton_fp8", fp8),
        ("triton_branch_attention", tiles),
        ("triton_sandwich", sandwich),
    ):
        monkeypatch.setitem(sys.modules, f"vllm_srun.accel.{name}", module)
        monkeypatch.setattr(f"vllm_srun.accel.{name}", module, raising=False)
    monkeypatch.setattr(rocm, "_optional", lambda module, attribute: "3.6.0")

    def conv(x, weight, bias=None, activation=None):
        return x

    def delta(q, k, v, **kwargs):
        return v, None

    # causal-conv1d and FLA are installed, whatever the test environment has.
    found = {"causal_conv1d": conv, "fla.ops.gated_delta_rule": delta}
    monkeypatch.setattr(gpu, "_optional", lambda module, attribute: found.get(module))


def kernels(arch):
    device = DeviceInfo(accelerator="rocm", index=0, name="test", bf16=True, arch=arch)
    return rocm.ROCmAccelerator().kernels(device)


@pytest.mark.parametrize("arch", rocm.FUSED_ARCHS)
def test_the_fused_element_wise_kernels_run_on_every_validated_arch(stand_ins, arch):
    selected = kernels(arch)
    assert {selected.select(name).source for name in rocm.FUSED} == {"triton-gfx942"}


@pytest.mark.parametrize("arch", rocm.FUSED_ARCHS)
def test_the_default_conv_gated_delta_prep_runs_only_where_it_was_checked(
    stand_ins, arch
):
    selected = kernels(arch)
    assert selected.has("gdn_prep") is (arch in rocm.FUSED_GATED_DELTA_ARCHS)
    # Decision 3.0's FP64 convolution variant has its own prep on every fused arch.
    selected.use_variants({"gdn_prep": "fp64_naive"})
    assert selected.select("gdn_prep").source == "triton-gfx942-fp64-naive"


@pytest.mark.parametrize("arch", rocm.FUSED_ARCHS)
def test_the_invariant_rms_norm_runs_only_on_gfx942(stand_ins, arch):
    selected = kernels(arch)
    assert selected.select("rms_norm").source == "torch-reference"
    selected.use_variants({"rms_norm": INVARIANT})
    source = "triton" if arch == "gfx942" else "torch-reference"
    assert selected.select("rms_norm").source == source


@pytest.mark.parametrize("arch", rocm.FUSED_ARCHS)
def test_the_approximate_kernels_need_gfx942_and_consent(stand_ins, arch):
    """MOBIUS-1's attention, sandwich and transposed products: gfx942's, and off for a family that names no slot."""
    selected = kernels(arch)
    names = ("branch_attention", "norm_add_rmsnorm")
    assert not any(selected.has(name) for name in names)
    # The exact ones that no other architecture was checked on.
    for name in ("head_prep", "silu_mul_codes", "sigmoid_gate_codes"):
        assert selected.has(name) is (arch == "gfx942")
    selected.use_variants({"linear": "transposed"})
    assert selected.select("linear").source == "torch-reference"
    selected.consent(frozenset({*names, "linear"}))
    assert all(selected.has(name) is (arch == "gfx942") for name in names)
    source = "hipblaslt-transposed" if arch == "gfx942" else "torch-reference"
    assert selected.select("linear").source == source
    # An engine that runs exact kernels only keeps the released ones.
    selected.consent(frozenset({*names, "linear"}), exact_only=True)
    assert not any(selected.has(name) for name in names)
