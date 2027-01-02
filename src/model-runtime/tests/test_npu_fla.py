"""The fla-npu chunk slot with the wrapper faked: unit-tested without fla_npu or a device."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm_srun.accel import npu_fla
from vllm_srun.accel.kernels import causal_conv1d_ref, chunk_gated_delta_rule_ref
from vllm_srun.accel.npu import NPUAccelerator


def device(name: str) -> SimpleNamespace:
    """The device fields the accelerator's gates read."""
    return SimpleNamespace(label="npu:0", index=0, name=name)


DEVICE = device("Ascend950DT_9572")


def fake_flash_gated_delta_rule(query, key, value, g=None, beta=None, scale=None, **kw):
    """A stand-in wrapper: asserts the head-major input layout, returns plausible outputs.

    The real wrapper reads [B, H, T, D] projections and returns the output
    already in [B, T, H, D] (its internal layout handling), with the recurrent
    state in [B, H, K, V]. Query and key may carry grouped heads (the GVA path).
    """
    assert (
        query.shape[2] == value.shape[2]
        and query.shape[1] == key.shape[1]
        and value.shape[1] % query.shape[1] == 0
    ), "the wrapper reads the head-major (NTD) projections: [B, H, T, D]"
    batch, _, time, k_dim = query.shape
    heads = value.shape[1]
    v_dim = value.shape[-1]
    output = torch.zeros(batch, time, heads, v_dim, dtype=query.dtype)
    state = None
    if kw.get("output_final_state"):
        state = torch.zeros(batch, heads, k_dim, v_dim, dtype=query.dtype)
    return output, state


def fake_conv(x, weight, bias=None, *, activation=None):
    """A stand-in causal convolution: asserts the op's NLC layout and returns the input."""
    assert x.ndim == 3 and x.is_contiguous(), "the op reads contiguous [B, T, C]"
    assert weight.ndim == 2 and weight.is_contiguous(), "the op reads contiguous [W, C]"
    assert weight.shape[1] == x.shape[-1] and bias is None
    assert activation in (None, "silu", "swish")
    return x.clone()


MEASURED_DEVICES = (
    "Ascend950DT_9572",
    "Ascend910B1",
    "Ascend910B2",
    "Ascend910_9362",
)


@pytest.fixture
def fake_wrapper(monkeypatch):
    """The fla_npu package import resolving to the stand-in wrapper."""
    package = ModuleType("fla_npu")
    module = ModuleType("fla_npu.flash_gated_delta_rule")
    module.flash_gated_delta_rule = fake_flash_gated_delta_rule
    package.flash_gated_delta_rule = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.setitem(sys.modules, "fla_npu.flash_gated_delta_rule", module)
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    return fake_flash_gated_delta_rule


def test_package_import_wins_over_the_examples_path(fake_wrapper, monkeypatch):
    """The loader prefers the installed package's wrapper over FLA_NPU_EXAMPLES."""
    monkeypatch.setenv("FLA_NPU_EXAMPLES", "/nonexistent/examples")
    assert npu_fla.available_wrapper() is fake_flash_gated_delta_rule


@pytest.mark.parametrize("name", MEASURED_DEVICES)
def test_chunk_registers_approximate_where_measured(fake_wrapper, monkeypatch, name):
    """On the measured SoCs, opted in, the slot carries the fla-npu kernel, dormant without consent."""
    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device(name))
    assert kernels.preferred_source("chunk_gated_delta_rule") == "fla-npu-ascendc"
    assert kernels.available["chunk_gated_delta_rule"][0].exact is False
    # without the family's consent the slot serves the reference (dormant)
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"


def test_chunk_stays_off_by_default(fake_wrapper, monkeypatch):
    """No opt-in: the slot is not registered, even where measured with the wrapper present.

    The quantized d3 packages consent to approximate kernels by default
    (``DtypePolicy.approximate_kernels``) but have no accuracy record for this
    combination -- the opt-in keeps the slot off for them too.
    """
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(DEVICE)
    kernels.allow_approximate = True
    assert kernels.preferred_source("chunk_gated_delta_rule") == "torch-reference"


@pytest.mark.parametrize("name", MEASURED_DEVICES)
def test_chunk_selects_under_consent(fake_wrapper, monkeypatch, name):
    """Opted in, with the family's approximate consent the slot selects the fla-npu kernel."""
    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device(name))
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "fla-npu-ascendc"


@pytest.mark.parametrize(
    ("name", "selected"),
    [
        ("Ascend910_9362", "fla-npu-ascendc"),
        ("Ascend950DT_9572", "torch-reference"),
        ("Ascend910B1", "torch-reference"),
    ],
)
def test_the_decision3_consent_selects_the_chunk_only_on_ascend910_93(
    fake_wrapper, monkeypatch, name, selected
):
    """The BF16 decision3 consent is scoped to ascend910_93; 950DT and 910B1 keep the reference.

    The chain the engine applies: ``DtypePolicy.consents_on`` with the
    device's ``Accelerator.kernel_target``.
    """
    from vllm_srun.plugins.base import DeviceInfo, DtypePolicy

    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    policy = DtypePolicy(
        approximate_kernels=True,
        approximate_accelerators=frozenset({"npu:ascend910_93"}),
    )
    accelerator = NPUAccelerator()
    info = DeviceInfo(accelerator="npu", index=0, name=name)
    kernels = accelerator.kernels(info)
    kernels.consent(
        policy.consents_on(accelerator.name, False, accelerator.kernel_target(info))
    )
    assert kernels.select("chunk_gated_delta_rule").source == selected


@pytest.mark.parametrize(
    "name", ["Ascend910B4", "Ascend910_9999", "Ascend910", "AscendNPU"]
)
def test_chunk_stays_reference_on_unmeasured_socs(fake_wrapper, monkeypatch, name):
    """Only the SoCs with a record register it: sibling and unrecorded variants never do.

    ``Ascend910B4`` shares the ``Ascend910B`` family prefix with the measured
    ``Ascend910B1`` and ``Ascend910B2``; ``Ascend910_9999`` shares the 910B3-class
    shape with ``Ascend910_9362`` without a record.
    """
    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device(name))
    assert kernels.preferred_source("chunk_gated_delta_rule") == "torch-reference"


def test_chunk_stays_reference_without_the_wrapper(monkeypatch):
    """An install without fla-npu leaves the reference kernel in the slot."""
    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    monkeypatch.delenv("FLA_NPU_EXAMPLES", raising=False)
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(DEVICE)
    assert kernels.preferred_source("chunk_gated_delta_rule") == "torch-reference"


def test_wrapper_loaded_from_the_examples_directory(tmp_path, monkeypatch):
    """Without the package's wrapper module, the FLA_NPU_EXAMPLES path supplies it."""
    (tmp_path / "flash_gated_delta_rule.py").write_text(
        "def flash_gated_delta_rule(*args, **kwargs):\n    return 'sentinel'\n",
        encoding="ascii",
    )
    package = ModuleType("fla_npu")  # the package without the wrapper module
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.delitem(sys.modules, "fla_npu.flash_gated_delta_rule", raising=False)
    monkeypatch.setenv("FLA_NPU_EXAMPLES", str(tmp_path))
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    wrapper = npu_fla._load_wrapper()
    assert wrapper is not None and wrapper() == "sentinel"


def test_wrapper_loader_without_any_install(monkeypatch):
    """No package and no examples directory: the loader returns None."""
    monkeypatch.delenv("FLA_NPU_EXAMPLES", raising=False)
    monkeypatch.delitem(sys.modules, "fla_npu", raising=False)
    monkeypatch.delitem(sys.modules, "fla_npu.flash_gated_delta_rule", raising=False)
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    assert npu_fla._load_wrapper() is None


def test_wrapper_loader_with_a_missing_examples_file(tmp_path, monkeypatch):
    """An examples directory without the wrapper file: the loader returns None."""
    package = ModuleType("fla_npu")
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.delitem(sys.modules, "fla_npu.flash_gated_delta_rule", raising=False)
    monkeypatch.setenv("FLA_NPU_EXAMPLES", str(tmp_path))
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    assert npu_fla._load_wrapper() is None


def test_self_test_reports_a_missing_wrapper(monkeypatch):
    """Without a wrapper or direct op there is nothing to probe: the reason names the wrapper."""
    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": None, "direct": None})
    assert npu_fla.self_test(0) == "no fla-npu wrapper"


def test_self_test_is_inert_without_a_device(fake_wrapper, monkeypatch):
    """A host with no torch.npu has nothing to run, and the probe blocks nothing."""
    monkeypatch.setattr(torch, "npu", SimpleNamespace(), raising=False)
    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": fake_wrapper})
    assert npu_fla.self_test(0) is None


def test_wrapper_transposes_to_the_head_major_layout(fake_wrapper):
    """The wrapper reads [B, H, T, D] and the output comes back in [B, T, H, D]."""
    torch.manual_seed(0)
    batch, time, heads, dim = 1, 96, 32, 128
    # the slot contract: every input carries the v-head count (the caller repeats)
    query = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, heads, dtype=torch.bfloat16)
    beta = torch.randn(batch, time, heads, dtype=torch.bfloat16)
    output, state = npu_fla.chunk_gated_delta_rule(
        query, key, value, g, beta, output_final_state=True
    )
    assert output.shape == query.shape
    assert output.dtype == torch.bfloat16
    assert state is not None and state.shape[1] == heads


def test_initial_state_passes_through_to_the_wrapper(fake_wrapper, monkeypatch):
    """The tree layout's state handoff: the wrapper gets the caller's state, the final state returns."""
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    torch.manual_seed(0)
    batch, time, heads, dim = 1, 96, 32, 128
    query = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, heads, dtype=torch.bfloat16)
    beta = torch.randn(batch, time, heads, dtype=torch.bfloat16)
    state = torch.randn(batch, heads, dim, dim, dtype=torch.bfloat16).contiguous()
    received: dict[str, object] = {}

    def recording_wrapper(q, k, v, g=None, beta=None, scale=None, **kw):
        received["initial_state"] = kw.get("initial_state")
        received["output_final_state"] = kw.get("output_final_state")
        received["use_qk_l2norm_in_kernel"] = kw.get("use_qk_l2norm_in_kernel")
        return torch.zeros(batch, time, heads, dim, dtype=q.dtype), state

    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": recording_wrapper})
    out, final = npu_fla.chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert received == {
        "initial_state": state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    assert final is state and out.shape == query.shape


def test_tree_and_branch_layouts_stay_on_the_padded_path(fake_wrapper, monkeypatch):
    """The fla-npu chunk takes no cu_seqlens: tree/branch/packed layouts run per segment.

    The tree, branch and packed layouts route varlen through the kernel only
    when its signature takes ``cu_seqlens`` (the FLA production path); the
    fla-npu wrapper's varlen support is unmeasured, so the bound kernel stays
    varlen-free and those layouts keep the per-segment padded path.
    """
    from vllm_srun.engines.native.models.tree import varlen

    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(DEVICE)
    kernels.allow_approximate = True
    assert varlen(kernels("chunk_gated_delta_rule")) is False


def test_grouped_value_heads_pass_unexpanded(fake_wrapper, monkeypatch):
    """Key heads below value heads reach the wrapper unexpanded (the GVA path)."""
    monkeypatch.setattr(npu_fla, "_CACHE", {})
    torch.manual_seed(0)
    batch, time, k_heads, v_heads, dim = 1, 96, 16, 32, 128
    query = torch.randn(batch, time, k_heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, k_heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, v_heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, v_heads, dtype=torch.bfloat16)
    beta = torch.randn(batch, time, v_heads, dtype=torch.bfloat16)
    received: dict[str, object] = {}

    def recording_wrapper(q, k, v, g=None, beta=None, scale=None, **kw):
        received["q_heads"] = q.shape[1]
        received["k_heads"] = k.shape[1]
        received["v_heads"] = v.shape[1]
        return fake_flash_gated_delta_rule(q, k, v, g=g, beta=beta, scale=scale, **kw)

    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": recording_wrapper})
    output, state = npu_fla.chunk_gated_delta_rule(
        query, key, value, g, beta, output_final_state=True
    )
    assert npu_fla.chunk_gated_delta_rule.grouped_heads is True
    assert received == {"q_heads": k_heads, "k_heads": k_heads, "v_heads": v_heads}
    assert output.shape == (batch, time, v_heads, dim)
    assert state is not None and state.shape[1] == v_heads


def test_non_bf16_fallback_expands_grouped_heads(fake_wrapper, monkeypatch):
    """The reference fallback receives expanded q/k, like the released callers pass it."""
    calls = []

    def counting_wrapper(*args, **kw):
        calls.append(args)
        return fake_flash_gated_delta_rule(*args, **kw)

    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": counting_wrapper})
    torch.manual_seed(0)
    batch, time, k_heads, v_heads, dim = 1, 96, 16, 32, 128
    query = torch.randn(batch, time, k_heads, dim, dtype=torch.float32)
    key = torch.randn(batch, time, k_heads, dim, dtype=torch.float32)
    value = torch.randn(batch, time, v_heads, dim, dtype=torch.float32)
    g = torch.randn(batch, time, v_heads)
    beta = torch.randn(batch, time, v_heads)
    expected, _ = chunk_gated_delta_rule_ref(
        query.repeat_interleave(2, dim=2),
        key.repeat_interleave(2, dim=2),
        value,
        g,
        beta,
    )
    got, _ = npu_fla.chunk_gated_delta_rule(query, key, value, g, beta)
    assert torch.allclose(got, expected, equal_nan=True)
    assert calls == []


def test_gated_delta_heads_expand_only_for_ungrouped_rules():
    """The helper repeats q/k for the released kernels and keeps a grouped kernel's unexpanded."""
    from vllm_srun.accel.kernels import gated_delta_heads

    query = torch.randn(1, 8, 2, 4)
    key = torch.randn(1, 8, 2, 4)
    value = torch.randn(1, 8, 4, 4)

    def plain(*args, **kwargs):
        return None

    def grouped(*args, **kwargs):
        return None

    grouped.grouped_heads = True  # type: ignore[attr-defined]
    q, k = gated_delta_heads(plain, query, key, value)
    assert torch.equal(q, query.repeat_interleave(2, dim=2))
    assert torch.equal(k, key.repeat_interleave(2, dim=2))
    q, k = gated_delta_heads(grouped, query, key, value)
    assert q is query and k is key


def test_conv_uses_the_nlc_view_without_copying(monkeypatch):
    """The op reads the projection's contiguous [B, T, C] view and returns that layout."""
    monkeypatch.setattr(npu_fla, "_CACHE", {"conv": fake_conv})
    monkeypatch.setattr(npu_fla, "_conv_eligible", lambda *args: True)
    x_nlc = torch.randn(1, 32, 64, dtype=torch.bfloat16)
    hidden = x_nlc.transpose(1, 2)  # the slot's [B, C, T] view of x_nlc
    weight = torch.randn(64, 4, dtype=torch.bfloat16)
    out = npu_fla.causal_conv1d(hidden, weight, activation="silu")
    assert out.shape == hidden.shape
    assert out.transpose(1, 2).is_contiguous()
    assert torch.equal(out.transpose(1, 2), x_nlc)


def test_conv_falls_back_when_the_input_is_not_an_nlc_view(monkeypatch):
    """A contiguous [B, C, T] input is not a transposed view; the reference keeps its contract."""
    calls = []

    def recording_conv(*args, **kwargs):
        calls.append(args)
        return fake_conv(*args, **kwargs)

    monkeypatch.setattr(npu_fla, "_CACHE", {"conv": recording_conv})
    monkeypatch.setattr(npu_fla, "_conv_eligible", lambda *args: True)
    hidden = torch.randn(1, 64, 32, dtype=torch.float32)
    weight = torch.randn(64, 4, dtype=torch.float32)
    out = npu_fla.causal_conv1d(hidden, weight, activation="silu")
    expected = causal_conv1d_ref(hidden, weight, activation="silu")
    assert calls == []
    assert torch.allclose(out, expected)


def test_conv_falls_back_off_the_npu(monkeypatch):
    """On CPU inputs the reference runs, even with the op loaded."""
    calls = []

    def recording_conv(*args, **kwargs):
        calls.append(args)
        return fake_conv(*args, **kwargs)

    monkeypatch.setattr(npu_fla, "_CACHE", {"conv": recording_conv})
    hidden = torch.randn(1, 64, 32, dtype=torch.float32)
    weight = torch.randn(64, 4, dtype=torch.float32)
    bias = torch.randn(64, dtype=torch.float32)
    out = npu_fla.causal_conv1d(hidden, weight, bias=bias, activation="silu")
    expected = causal_conv1d_ref(hidden, weight, bias=bias, activation="silu")
    assert calls == []
    assert torch.allclose(out, expected)


def test_conv_marks_the_nlc_layout():
    """The branch convolution skips the vendor tiling split for an NLC kernel."""
    assert npu_fla.causal_conv1d.channels_last is True


def test_conv_loader_reads_the_op(monkeypatch):
    package = ModuleType("fla_npu")
    ops = ModuleType("fla_npu.ops")
    ascendc = ModuleType("fla_npu.ops.ascendc")
    sentinel = lambda *args, **kwargs: None  # noqa: E731
    ascendc.causal_conv1d_fn = sentinel  # type: ignore[attr-defined]
    ops.ascendc = ascendc  # type: ignore[attr-defined]
    package.ops = ops  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", ops)
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", ascendc)
    assert npu_fla._load_conv() is sentinel


def test_conv_loader_without_the_op(monkeypatch):
    package = ModuleType("fla_npu")
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.delitem(sys.modules, "fla_npu.ops", raising=False)
    monkeypatch.delitem(sys.modules, "fla_npu.ops.ascendc", raising=False)
    assert npu_fla._load_conv() is None


def test_conv_self_test_reports_a_missing_op(monkeypatch):
    monkeypatch.setattr(npu_fla, "_CACHE", {"conv": None})
    assert npu_fla.self_test_conv(0) == "no fla-npu causal_conv1d"


def test_conv_self_test_is_inert_without_a_device(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(), raising=False)
    monkeypatch.setattr(npu_fla, "_CACHE", {"conv": fake_conv})
    assert npu_fla.self_test_conv(0) is None


def test_conv_registers_approximate_under_the_same_gate(fake_wrapper, monkeypatch):
    """On a measured SoC, opted in, the conv slot carries fla-npu and stays dormant without consent."""
    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": fake_wrapper, "conv": fake_conv})
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device("Ascend910_9362"))
    assert kernels.preferred_source("causal_conv1d") == "fla-npu-ascendc"
    assert kernels.available["causal_conv1d"][0].exact is False
    assert kernels.select("causal_conv1d").source == "torch-reference"
    kernels.allow_approximate = True
    assert kernels.select("causal_conv1d").source == "fla-npu-ascendc"


def test_conv_stays_reference_without_the_op(fake_wrapper, monkeypatch):
    """An install without the causal convolution op keeps the reference in its slot."""
    monkeypatch.setenv("FLA_NPU_APPROXIMATE", "1")
    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": fake_wrapper, "conv": None})
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(DEVICE)
    assert kernels.preferred_source("causal_conv1d") == "torch-reference"
    assert kernels.preferred_source("chunk_gated_delta_rule") == "fla-npu-ascendc"


def test_conv_stays_off_without_the_opt_in(fake_wrapper, monkeypatch):
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": fake_wrapper, "conv": fake_conv})
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(DEVICE)
    kernels.allow_approximate = True
    assert kernels.preferred_source("causal_conv1d") == "torch-reference"


def test_wrapper_guards_non_bf16_inputs(fake_wrapper, monkeypatch):
    """An fp32 backbone falls back to the reference: the kernel is bf16-only."""
    calls = []

    def counting_wrapper(*args, **kw):
        calls.append(args)
        return fake_flash_gated_delta_rule(*args, **kw)

    monkeypatch.setattr(npu_fla, "_CACHE", {"wrapper": counting_wrapper})
    torch.manual_seed(0)
    batch, time, heads, dim = 1, 96, 32, 128
    query = torch.randn(batch, time, heads, dim, dtype=torch.float32)
    key = torch.randn(batch, time, heads, dim, dtype=torch.float32)
    value = torch.randn(batch, time, heads, dim, dtype=torch.float32)
    g = torch.randn(batch, time, heads)
    beta = torch.randn(batch, time, heads)
    expected, _ = chunk_gated_delta_rule_ref(query, key, value, g, beta)
    got, _ = npu_fla.chunk_gated_delta_rule(query, key, value, g, beta)
    # the fallback IS the reference call: identical outputs (NaN-safe on the
    # degenerate random inputs the eager triangular solve can produce)
    assert torch.allclose(got, expected, equal_nan=True)
    assert calls == []


def test_direct_loader_reads_the_op(monkeypatch):
    package = ModuleType("fla_npu")
    ops = ModuleType("fla_npu.ops")
    ascendc = ModuleType("fla_npu.ops.ascendc")
    sentinel = lambda *args, **kwargs: None  # noqa: E731
    ascendc.chunk_gated_delta_rule_fwd = sentinel  # type: ignore[attr-defined]
    ops.ascendc = ascendc  # type: ignore[attr-defined]
    package.ops = ops  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", ops)
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", ascendc)
    assert npu_fla._load_direct() is sentinel


def test_direct_loader_without_the_op(monkeypatch):
    package = ModuleType("fla_npu")
    monkeypatch.setitem(sys.modules, "fla_npu", package)
    monkeypatch.delitem(sys.modules, "fla_npu.ops", raising=False)
    monkeypatch.delitem(sys.modules, "fla_npu.ops.ascendc", raising=False)
    assert npu_fla._load_direct() is None


def test_direct_chunk_runs_the_composite_op_with_fused_l2norm(monkeypatch):
    """The direct path normalizes via npu_rms_norm, keeps head-major views, and calls chunk 64."""
    torch.manual_seed(0)
    batch, time, k_heads, v_heads, dim = 1, 8, 16, 32, 128
    query = torch.randn(batch, time, k_heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, k_heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, v_heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, v_heads)
    beta = torch.randn(batch, time, v_heads, dtype=torch.bfloat16)
    state = torch.randn(batch, v_heads, dim, dim, dtype=torch.bfloat16)
    received: dict[str, object] = {}
    rms_calls: list[tuple[torch.Tensor, float]] = []

    def fake_rms_norm(x, gamma, eps):
        rms_calls.append((gamma.clone(), eps))
        return x * gamma, None

    def fake_direct(q, k, v, g, beta, **kw):
        received["q_shape"] = tuple(q.shape)
        received["k_shape"] = tuple(k.shape)
        received["v_shape"] = tuple(v.shape)
        received.update(kw)
        output = torch.zeros(batch, time, v_heads, dim, dtype=q.dtype)
        final = state if kw.get("output_final_state") else None
        return output, final

    monkeypatch.setattr(npu_fla, "_CACHE", {"direct": fake_direct})
    monkeypatch.setattr(npu_fla, "_direct_eligible", lambda *args: True)
    monkeypatch.setattr(npu_fla, "_device_soc", lambda _device: "ascend910_93")
    monkeypatch.setattr(
        npu_fla, "_l2_module", lambda: SimpleNamespace(npu_rms_norm=fake_rms_norm)
    )
    output, final = npu_fla.chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert output.shape == (batch, time, v_heads, dim)
    assert final is state
    assert received["q_shape"] == (batch, k_heads, time, dim)
    assert received["k_shape"] == (batch, k_heads, time, dim)
    assert received["v_shape"] == (batch, v_heads, time, dim)
    assert received["layout"] == "BNSD"
    assert received["chunk_size"] == 64
    assert received["use_qk_l2norm_in_kernel"] is False
    assert received["disable_recompute"] is True
    assert received["initial_state"] is state
    assert received["output_final_state"] is True
    assert received["scale"] == dim**-0.5
    assert len(rms_calls) == 2
    for gamma, eps in rms_calls:
        assert gamma.shape == (dim,)
        assert torch.allclose(gamma.float(), torch.full((dim,), dim**-0.5), atol=1e-2)
        assert eps == pytest.approx(1e-6 / dim)


def test_direct_path_requires_the_l2norm_flag(fake_wrapper, monkeypatch):
    """Without use_qk_l2norm_in_kernel the wrapper path stays in charge."""
    calls: list[tuple] = []

    def fake_direct(*args, **kwargs):
        calls.append(args)
        raise AssertionError("direct path must not run without the l2norm flag")

    monkeypatch.setattr(
        npu_fla, "_CACHE", {"direct": fake_direct, "wrapper": fake_wrapper}
    )
    monkeypatch.setattr(npu_fla, "_direct_eligible", lambda *args: True)
    torch.manual_seed(0)
    batch, time, heads, dim = 1, 8, 32, 128
    query = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, heads)
    beta = torch.randn(batch, time, heads)
    output, _ = npu_fla.chunk_gated_delta_rule(
        query, key, value, g, beta, use_qk_l2norm_in_kernel=False
    )
    assert output.shape == (batch, time, heads, dim)
    assert calls == []


def test_direct_path_falls_back_when_l2norm_is_unavailable(fake_wrapper, monkeypatch):
    """No npu_rms_norm: the wrapper path answers instead of the direct op."""
    direct_calls: list[tuple] = []
    wrapper_calls: list[tuple] = []

    def fake_direct(*args, **kwargs):
        direct_calls.append(args)
        raise AssertionError("direct path must not run without npu_rms_norm")

    def recording_wrapper(q, k, v, g=None, beta=None, scale=None, **kw):
        wrapper_calls.append((q, k, v))
        return fake_flash_gated_delta_rule(q, k, v, g=g, beta=beta, scale=scale, **kw)

    monkeypatch.setattr(
        npu_fla, "_CACHE", {"direct": fake_direct, "wrapper": recording_wrapper}
    )
    monkeypatch.setattr(npu_fla, "_direct_eligible", lambda *args: True)
    monkeypatch.setattr(npu_fla, "_device_soc", lambda _device: "ascend910_93")
    monkeypatch.setattr(npu_fla, "_l2_module", lambda: None)
    torch.manual_seed(0)
    batch, time, heads, dim = 1, 8, 32, 128
    query = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, heads)
    beta = torch.randn(batch, time, heads)
    output, _ = npu_fla.chunk_gated_delta_rule(
        query, key, value, g, beta, use_qk_l2norm_in_kernel=True
    )
    assert output.shape == (batch, time, heads, dim)
    assert direct_calls == []
    assert len(wrapper_calls) == 1


@pytest.mark.parametrize("soc", ["ascend950dt", "ascend910b"])
def test_direct_path_stays_on_the_wrapper_on_other_measured_socs(
    fake_wrapper, monkeypatch, soc
):
    """The direct path is only measured on ascend910_93; other SoCs keep the wrapper."""
    direct_calls: list[tuple] = []
    wrapper_calls: list[tuple] = []

    def fake_direct(*args, **kwargs):
        direct_calls.append(args)
        raise AssertionError("direct path must not run on an unmeasured direct SoC")

    def recording_wrapper(q, k, v, g=None, beta=None, scale=None, **kw):
        wrapper_calls.append((q, k, v))
        return fake_flash_gated_delta_rule(q, k, v, g=g, beta=beta, scale=scale, **kw)

    monkeypatch.setattr(
        npu_fla, "_CACHE", {"direct": fake_direct, "wrapper": recording_wrapper}
    )
    monkeypatch.setattr(npu_fla, "_direct_eligible", lambda *args: True)
    monkeypatch.setattr(npu_fla, "_device_soc", lambda _device: soc)
    torch.manual_seed(0)
    batch, time, heads, dim = 1, 8, 32, 128
    query = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, time, heads, dim, dtype=torch.bfloat16)
    g = torch.randn(batch, time, heads)
    beta = torch.randn(batch, time, heads)
    output, _ = npu_fla.chunk_gated_delta_rule(
        query, key, value, g, beta, use_qk_l2norm_in_kernel=True
    )
    assert output.shape == (batch, time, heads, dim)
    assert direct_calls == []
    assert len(wrapper_calls) == 1
