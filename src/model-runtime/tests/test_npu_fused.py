"""The NPU fused-op wrappers with ``torch_npu`` faked: unit-tested without torch_npu or a device."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm_srun.accel import npu_fused
from vllm_srun.accel.kernels import rotary_half_ref
from vllm_srun.accel.npu import NPUAccelerator

HAS_TORCH_NPU = importlib.util.find_spec("torch_npu") is not None


def fake_rotary_mul(
    inp: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor, rotary_mode: str = "half"
):
    """The op's documented half-mode algebra, in eager ops (its doc's formula)."""
    assert rotary_mode == "half"
    half = inp.shape[-1] // 2
    rotated = torch.cat((-inp[..., half:], inp[..., :half]), dim=-1)
    return r1 * inp + r2 * rotated


@pytest.fixture
def fake_torch_npu(monkeypatch):
    """A torch_npu module carrying the fused rotate-half op."""
    module = SimpleNamespace(npu_rotary_mul=fake_rotary_mul, __version__="2.10.0.test")
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return module


def test_rotary_half_registers_as_an_exact_fused_kernel(fake_torch_npu):
    """Where the measured SoC ships the op, the slot's kernel is the fused one, exact."""
    accelerator = NPUAccelerator()
    device = SimpleNamespace(label="npu:0", name="Ascend950DT_9572")
    kernels = accelerator.kernels(device)
    kernel = kernels.select("rotary_half")
    assert kernel.source == "torch-npu-fused"
    assert kernel.exact is True
    assert kernels.describe()["rotary_half"] == "torch-npu-fused"
    # the reference kernels stay in place for every other slot
    assert kernels.select("sdpa").source == "torch-reference"
    assert kernels.select("geglu").source == "torch-reference"


def test_rotary_half_stays_reference_on_unmeasured_socs(fake_torch_npu):
    """Exactness was measured on the 950DT: other SoCs keep the reference kernel."""
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(SimpleNamespace(label="npu:0", name="Ascend910B1"))
    assert kernels.select("rotary_half").source == "torch-reference"


def test_exact_registration_skips_the_approximate_rms_norm_slot(monkeypatch):
    """The exact loop never registers rms_norm as exact: it is approximate only."""

    def fake_rms_norm(x, gamma, eps):
        return x, None

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rotary_mul=fake_rotary_mul,
            npu_rms_norm=fake_rms_norm,
            __version__="2.10.0.test",
        ),
    )
    kernels = NPUAccelerator().kernels(
        SimpleNamespace(label="npu:0", name="Ascend950DT_9572")
    )
    rotary = kernels.select("rotary_half")
    assert rotary.source == "torch-npu-fused"
    assert rotary.exact is True
    assert [kernel.source for kernel in kernels.available["rms_norm"]] == [
        "torch-reference"
    ]
    assert kernels.select("rms_norm").source == "torch-reference"


def test_rotary_half_stays_reference_without_the_op(monkeypatch):
    """A torch_npu without the op leaves the reference kernel in the slot."""
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="2.10.0.test")
    )
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(
        SimpleNamespace(label="npu:0", name="Ascend950DT_9572")
    )
    assert kernels.select("rotary_half").source == "torch-reference"


def test_reference_kernels_without_torch_npu():
    """On hosts without torch_npu at all there is nothing fused to register."""
    if getattr(torch, "npu", None) is not None or HAS_TORCH_NPU:
        pytest.skip("needs an environment where torch_npu is absent")
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(
        SimpleNamespace(label="npu:0", name="Ascend950DT_9572")
    )
    assert all(source == "torch-reference" for source in kernels.describe().values())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rotary_half_wrapper_matches_the_reference(fake_torch_npu, dtype):
    """The wrapper's FP32 routing reproduces the reference bit for bit, on every dtype."""
    torch.manual_seed(0)
    query = torch.randn(2, 16, 473, 64, dtype=dtype)
    key = torch.randn(2, 16, 473, 64, dtype=dtype)
    cos = torch.randn(1, 473, 64)
    sin = torch.randn(1, 473, 64)
    expected_q, expected_k = rotary_half_ref(query, key, cos, sin)
    got_q, got_k = npu_fused.rotary_half(query, key, cos, sin)
    assert torch.equal(got_q, expected_q)
    assert torch.equal(got_k, expected_k)


@pytest.mark.parametrize("cos_dtype", [torch.float32, torch.bfloat16])
def test_rotary_half_wrapper_promotes_the_tables(fake_torch_npu, cos_dtype):
    """A BF16 rotary table promotes to FP32 exactly as the reference's broadcast does."""
    torch.manual_seed(0)
    query = torch.randn(1, 8, 195, 64, dtype=torch.bfloat16)
    key = torch.randn(1, 8, 195, 64, dtype=torch.bfloat16)
    cos = torch.randn(1, 195, 64, dtype=cos_dtype)
    sin = torch.randn(1, 195, 64, dtype=cos_dtype)
    expected_q, expected_k = rotary_half_ref(query, key, cos, sin)
    got_q, got_k = npu_fused.rotary_half(query, key, cos, sin)
    assert torch.equal(got_q, expected_q)
    assert torch.equal(got_k, expected_k)


def test_rotary_half_falls_back_beyond_the_op_limits(fake_torch_npu, monkeypatch):
    """Past B*N = 1000 rows*heads the wrapper returns the reference and never calls the op."""
    calls = []
    monkeypatch.setattr(
        npu_fused, "rotary_half_ref", lambda q, k, c, s: ("ref-q", "ref-k")
    )

    def counting_rotary_mul(inp, r1, r2, rotary_mode="half"):
        calls.append(inp.shape)
        return fake_rotary_mul(inp, r1, r2, rotary_mode)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rotary_mul=counting_rotary_mul, __version__="2.10.0.test"),
    )
    # 64 heads x 32 rows = 2048 >= 1000: the documented op limit is exceeded
    query = torch.randn(32, 64, 473, 64)
    key = torch.randn(32, 64, 473, 64)
    cos = torch.randn(1, 473, 64)
    sin = torch.randn(1, 473, 64)
    got_q, got_k = npu_fused.rotary_half(query, key, cos, sin)
    assert (got_q, got_k) == ("ref-q", "ref-k")
    assert calls == []


def test_available_wrappers_track_the_op_set(monkeypatch):
    """A torch_npu lacking npu_rotary_mul exposes no wrappers at all."""
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="2.10.0.test")
    )
    assert npu_fused.available_wrappers() == {}
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=fake_rotary_mul)
    )
    assert set(npu_fused.available_wrappers()) == {"rotary_half"}


def fake_fusion_attention(
    query,
    key,
    value,
    head_num,
    layout,
    *,
    pse=None,
    padding_mask=None,
    atten_mask=None,
    scale=1.0,
    keep_prob=1.0,
    pre_tockens=0,
    next_tockens=0,
    inner_precise=0,
    sparse_mode=0,
):
    """The op's dense contract in eager ops: scale the scores, mask, softmax, mix."""
    assert layout == "BNSD"
    scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) * scale
    if atten_mask is not None:
        scores = scores.masked_fill(~atten_mask.bool(), torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, value.float()).to(query.dtype), None


@pytest.fixture
def fake_fusion_npu(monkeypatch):
    """A torch_npu carrying the fused rotate-half op and the fused attention op."""
    module = SimpleNamespace(
        npu_rotary_mul=fake_rotary_mul,
        npu_fusion_attention=fake_fusion_attention,
        __version__="2.10.0.test",
    )
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return module


def _b1_device():
    """An Ascend 910B1 device, whose soc_version is ``ascend910b``."""
    return SimpleNamespace(label="npu:0", name="Ascend910B1")


def test_fused_attention_stays_reference_without_the_opt_in(
    fake_fusion_npu, monkeypatch
):
    """The measured soc_version alone does not register the slot: the deployment asks."""
    monkeypatch.setattr(npu_fused, "MEASURED_APPROXIMATE", frozenset({"ascend910b"}))
    monkeypatch.delenv(npu_fused.FUSED_ATTN_ENV, raising=False)
    kernels = NPUAccelerator().kernels(_b1_device())
    sources = [kernel.source for kernel in kernels.available.get("sdpa", [])]
    assert "torch-npu-fused" not in sources


def test_fused_attention_stays_reference_on_an_unmeasured_soc(
    fake_fusion_npu, monkeypatch
):
    """The opt-in alone does not register either: no record covers that soc_version."""
    monkeypatch.setattr(npu_fused, "MEASURED_APPROXIMATE", frozenset({"ascend910b"}))
    monkeypatch.setenv(npu_fused.FUSED_ATTN_ENV, "1")
    other = SimpleNamespace(label="npu:0", name="Ascend950DT_9572")
    kernels = NPUAccelerator().kernels(other)
    sources = [kernel.source for kernel in kernels.available.get("sdpa", [])]
    assert "torch-npu-fused" not in sources


def test_fused_attention_registers_as_approximate_on_a_measured_soc(
    fake_fusion_npu, monkeypatch
):
    """Measured soc_version plus opt-in: the slot is the fused op and it is not exact.

    ``select`` only takes it once the caller allows approximate kernels, which is
    the family's consent and not the deployment's opt-in.
    """
    monkeypatch.setattr(npu_fused, "MEASURED_APPROXIMATE", frozenset({"ascend910b"}))
    monkeypatch.setenv(npu_fused.FUSED_ATTN_ENV, "1")
    kernels = NPUAccelerator().kernels(_b1_device())
    fused = kernels.available["sdpa"][0]
    assert fused.source == "torch-npu-fused"
    assert fused.exact is False
    assert kernels.select("sdpa").source == "torch-reference"
    kernels.allow_approximate = True
    assert kernels.select("sdpa") is fused


@pytest.mark.parametrize("masked", [False, True])
def test_fused_attention_wrapper_matches_the_reference(fake_fusion_npu, masked):
    """A broadcast mask that hides nothing is dropped; a real one keeps the reference."""
    torch.manual_seed(0)
    query = torch.randn(1, 16, 96, 64)
    key = torch.randn(1, 16, 96, 64)
    value = torch.randn(1, 16, 96, 64)
    mask = torch.ones(1, 1, 1, 96, dtype=torch.bool)
    if masked:
        mask[..., 0, 7] = False
    expected = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        mask if masked else None,
        scale=0.125,
        is_causal=False,
        enable_gqa=False,
    )
    got = npu_fused.sdpa(
        query, key, value, mask, scale=0.125, is_causal=False, enable_gqa=False
    )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_fused_attention_wrapper_expands_grouped_heads(fake_fusion_npu):
    """Four KV heads against sixteen query heads reach the op already expanded."""
    torch.manual_seed(0)
    query = torch.randn(1, 16, 64, 64)
    key = torch.randn(1, 4, 64, 64)
    value = torch.randn(1, 4, 64, 64)
    got = npu_fused.sdpa(
        query, key, value, None, scale=0.125, is_causal=False, enable_gqa=True
    )
    assert got.shape == query.shape
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, None, scale=0.125, is_causal=False, enable_gqa=True
    )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_fused_attention_wrapper_keeps_causal_calls_on_the_reference(
    fake_fusion_npu, monkeypatch
):
    """A causal call is outside the measured shape and never reaches the op."""
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return None, None

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fusion_attention=counting, __version__="2.10.0.test"),
    )
    torch.manual_seed(0)
    query = torch.randn(1, 8, 32, 64)
    key = torch.randn(1, 8, 32, 64)
    value = torch.randn(1, 8, 32, 64)
    got = npu_fused.sdpa(
        query, key, value, None, scale=0.125, is_causal=True, enable_gqa=False
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, None, scale=0.125, is_causal=True, enable_gqa=False
    )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    assert calls == []


def fake_rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float):
    """The op's documented algebra, in eager ops: ``gamma * x * rsqrt(mean(x ** 2) + eps)``."""
    row = x.float()
    norm = row * torch.rsqrt(row.pow(2).mean(-1, keepdim=True) + eps)
    return (norm * gamma.float()).to(x.dtype), None


def fake_add_rms_norm_cast(x1, x2, gamma, eps):
    """``npu_add_rms_norm_cast``: the sum and the gamma-scaled norm, in eager ops."""
    summed = x1 + x2
    row = summed.float()
    norm = row * torch.rsqrt(row.pow(2).mean(-1, keepdim=True) + eps)
    normed = (norm * gamma.float()).to(x1.dtype)
    return normed.float(), normed, None, summed


def fake_swiglu(x, dim=-1):
    """``npu_swiglu``: ``swish(A) * B`` over the two halves of ``x`` along ``dim``."""
    a, b = x.chunk(2, dim=dim)
    return torch.nn.functional.silu(a) * b


def test_swiglu_slot_passes_dim_and_returns_none_off_the_npu(monkeypatch):
    """The SwiGLU slot calls the op with dim=-1; off the NPU it declines."""
    seen = []

    def recording(x, dim=-1):
        seen.append(dim)
        return fake_swiglu(x, dim=dim)

    monkeypatch.setattr(
        npu_fused, "_torch_npu", lambda: SimpleNamespace(npu_swiglu=recording)
    )
    monkeypatch.setattr(npu_fused, "_usable", lambda module, x: True)
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    out = npu_fused.swiglu(x)
    assert out is not None and out.shape == (3, 256)
    assert seen == [-1]
    monkeypatch.setattr(npu_fused, "_usable", lambda module, x: False)
    assert npu_fused.swiglu(x) is None


def test_rms_norm_weighted_slot_passes_gamma_and_epsilon(monkeypatch):
    """The weighted slot passes the module's gamma to the op and returns its output."""
    calls = []

    def recording(x, gamma, eps):
        calls.append((x, gamma, eps))
        return fake_rms_norm(x, gamma, eps)

    monkeypatch.setattr(
        npu_fused, "_torch_npu", lambda: SimpleNamespace(npu_rms_norm=recording)
    )
    monkeypatch.setattr(npu_fused, "_usable", lambda module, x: True)
    x = torch.randn(5, 2560, dtype=torch.bfloat16)
    gamma = torch.randn(2560, dtype=torch.float32)
    out = npu_fused.rms_norm_weighted(x, gamma, 1e-6)
    assert out is not None and out.shape == x.shape and out.dtype == x.dtype
    ((seen_x, seen_gamma, eps),) = calls
    assert seen_x.shape == x.shape
    assert eps == 1e-6
    assert seen_gamma.dtype == x.dtype
    assert seen_gamma.shape == (2560,)
    assert torch.equal(seen_gamma, gamma.to(x.dtype))


def test_rms_norm_weighted_slot_returns_none_off_the_npu():
    """Off the NPU the weighted slot declines, so the module keeps its reference path."""
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    gamma = torch.ones(256, dtype=torch.bfloat16)
    assert npu_fused.rms_norm_weighted(x, gamma, 1e-6) is None


def test_add_rms_norm_slot_returns_sum_and_normed(monkeypatch):
    """The add slot returns ``(residual + x, normed)`` from one op."""
    monkeypatch.setattr(
        npu_fused,
        "_torch_npu",
        lambda: SimpleNamespace(npu_add_rms_norm_cast=fake_add_rms_norm_cast),
    )
    monkeypatch.setattr(npu_fused, "_usable", lambda module, x: True)
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    residual = torch.randn(5, 256, dtype=torch.bfloat16)
    gamma = torch.ones(256, dtype=torch.bfloat16)
    got = npu_fused.add_rms_norm(residual, x, gamma, 1e-6)
    assert got is not None
    summed, normed = got
    assert torch.equal(summed, residual + x)
    assert normed.shape == x.shape and normed.dtype == x.dtype


def test_add_rms_norm_slot_declines_mismatched_inputs():
    """Shape or device mismatch declines so the module falls back to Add then norm."""
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    residual = torch.randn(3, 256, dtype=torch.bfloat16)
    gamma = torch.ones(256, dtype=torch.bfloat16)
    assert npu_fused.add_rms_norm(residual, x, gamma, 1e-6) is None


def test_rms_norm_slot_passes_an_ones_gamma_and_the_epsilon():
    """The slot normalizes only (the modules scale afterwards), so its gamma is ones."""
    calls = []

    def recording_rms_norm(x, gamma, eps):
        calls.append((x, gamma, eps))
        return fake_rms_norm(x, gamma, eps)

    module = SimpleNamespace(npu_rms_norm=recording_rms_norm)
    x = torch.randn(7, 2560, dtype=torch.bfloat16)
    out = npu_fused._fused_rms_norm(module, x, 1e-6)
    assert out.dtype == torch.bfloat16
    assert out.shape == x.shape
    ((_, gamma, eps),) = calls
    assert eps == 1e-6
    assert gamma.shape == (2560,)
    assert bool(torch.all(gamma == 1))


def test_rms_norm_slot_reuses_the_ones_gamma_per_width_and_dtype(monkeypatch):
    """The ones gamma is cached, so a layer's norms do not rebuild it."""
    monkeypatch.setattr(npu_fused, "_ONES", {})
    module = SimpleNamespace(npu_rms_norm=fake_rms_norm)
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    npu_fused._fused_rms_norm(module, x, 1e-6)
    first = npu_fused._ONES[(str(x.device), x.dtype, 128)]
    npu_fused._fused_rms_norm(module, x, 1e-6)
    assert npu_fused._ONES[(str(x.device), x.dtype, 128)] is first


def test_rms_norm_slot_runs_the_reference_off_the_npu(fake_torch_npu):
    """Off the NPU the slot is the reference, exactly, and the op is never called."""
    torch.manual_seed(0)
    x = torch.randn(5, 2560, dtype=torch.bfloat16)
    got = npu_fused.rms_norm(x, 1e-6)
    assert torch.equal(got, npu_fused.rms_norm_ref(x, 1e-6))


def test_rms_norm_slot_guard_needs_an_npu_aligned_row():
    """The guard admits an aligned row on the NPU only."""

    def stub(dtype=torch.bfloat16, width=2560):
        return SimpleNamespace(
            device=SimpleNamespace(type="npu"),
            dtype=dtype,
            shape=(1, 1, width),
        )

    module = SimpleNamespace()
    assert npu_fused._usable(module, stub())
    assert not npu_fused._usable(None, stub())
    assert not npu_fused._usable(module, stub(dtype=torch.float32))
    assert not npu_fused._usable(module, stub(width=12))
    assert not npu_fused._usable(
        module,
        SimpleNamespace(
            device=SimpleNamespace(type="cpu"),
            dtype=torch.bfloat16,
            shape=(1, 2560),
        ),
    )


def test_rms_norm_slot_contiguizes_a_strided_view(monkeypatch):
    """A packed-projection slice (q's half of query/gate) is made contiguous for the op."""
    seen = []

    def recording(x, gamma, eps):
        seen.append(x)
        return x, None

    monkeypatch.setattr(
        npu_fused, "_torch_npu", lambda: SimpleNamespace(npu_rms_norm=recording)
    )
    monkeypatch.setattr(npu_fused, "_usable", lambda module, x: True)
    packed = torch.randn(4, 8, dtype=torch.bfloat16)
    query = torch.chunk(packed, 2, dim=-1)[0]
    assert not query.is_contiguous()
    npu_fused.rms_norm(query, 1e-6)
    assert seen[0].is_contiguous()
    assert seen[0].shape == query.shape


def test_the_approximate_slot_needs_a_measured_soc_and_the_opt_in(monkeypatch):
    """The fused RMSNorm slots register approximate only where measured and opted in."""
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rms_norm=fake_rms_norm,
            npu_add_rms_norm_cast=fake_add_rms_norm_cast,
            npu_swiglu=fake_swiglu,
            __version__="2.10.0.test",
        ),
    )
    monkeypatch.delenv("NPU_FUSED_APPROXIMATE", raising=False)
    monkeypatch.setattr(
        npu_fused, "MEASURED_APPROXIMATE_SLOTS", frozenset({"ascend910_93"})
    )
    assert npu_fused.approximate("ascend910_93") == {}
    monkeypatch.setenv("NPU_FUSED_APPROXIMATE", "1")
    assert set(npu_fused.approximate("ascend910_93")) == {
        "rms_norm",
        "rms_norm_weighted",
        "add_rms_norm",
        "swiglu",
    }
    assert npu_fused.approximate("ascend910b") == {}


def test_the_approximate_slot_stays_reference_without_its_consent(monkeypatch):
    """Registered approximate, the slot selects only for a family that consents to it."""
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rms_norm=fake_rms_norm,
            npu_add_rms_norm_cast=fake_add_rms_norm_cast,
            npu_swiglu=fake_swiglu,
            __version__="2.10.0.test",
        ),
    )
    monkeypatch.setenv("NPU_FUSED_APPROXIMATE", "1")
    monkeypatch.setattr(
        npu_fused, "MEASURED_APPROXIMATE_SLOTS", frozenset({"ascend910_93"})
    )
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(SimpleNamespace(label="npu:7", name="Ascend910_9362"))
    assert kernels.select("rms_norm").source == "torch-reference"
    assert kernels.has("rms_norm_weighted") is False
    assert kernels.has("add_rms_norm") is False
    assert kernels.has("swiglu") is False
    kernels.consent(True)
    assert kernels.select("rms_norm").source == "torch-npu-fused"
    assert kernels.select("rms_norm_weighted").source == "torch-npu-fused"
    assert kernels.select("add_rms_norm").source == "torch-npu-fused"
    assert kernels.select("swiglu").source == "torch-npu-fused"


def test_exact_registration_keeps_every_approximate_slot_on_the_reference(monkeypatch):
    """On the 950DT the expanded approximate slots never register exact, even opted in."""
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rotary_mul=fake_rotary_mul,
            npu_rms_norm=fake_rms_norm,
            npu_add_rms_norm_cast=fake_add_rms_norm_cast,
            npu_swiglu=fake_swiglu,
            __version__="2.10.0.test",
        ),
    )
    monkeypatch.setenv("NPU_FUSED_APPROXIMATE", "1")
    kernels = NPUAccelerator().kernels(
        SimpleNamespace(label="npu:0", name="Ascend950DT_9572")
    )
    rotary = kernels.select("rotary_half")
    assert rotary.source == "torch-npu-fused"
    assert rotary.exact is True
    assert [kernel.source for kernel in kernels.available["rms_norm"]] == [
        "torch-reference"
    ]
    assert kernels.select("rms_norm").source == "torch-reference"
    assert kernels.has("rms_norm_weighted") is False
    assert kernels.has("add_rms_norm") is False
    assert kernels.has("swiglu") is False
