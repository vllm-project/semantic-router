"""Native CANN ACLNN and exact block-FP32 GDN slots on Ascend 910B2: unit-tested on CPU."""

from __future__ import annotations

import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm_srun.accel import npu_aclnn
from vllm_srun.accel.kernels import (
    Kernel,
    chunk_gated_delta_rule_ref,
    l2norm,
    reference_kernels,
)
from vllm_srun.accel.npu import NPUAccelerator
from vllm_srun.engines.native.engine import NativeEngineModel
from vllm_srun.engines.native.models.packed import packed_unavailable
from vllm_srun.engines.native.models.qwen3_5 import Qwen3_5Backbone
from vllm_srun.engines.native.models.tree import varlen


def device(name: str) -> SimpleNamespace:
    return SimpleNamespace(label="npu:0", index=0, name=name)


def fake_npu_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    actual_seq_lengths: torch.Tensor,
    scale: float,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stand-in CANN ACLNN op: checks packed 3D contract and runs exact per-seq ref."""
    assert q.ndim == 3 and k.ndim == 3 and v.ndim == 3
    assert q.dtype == torch.bfloat16
    assert k.dtype == torch.bfloat16
    assert v.dtype == torch.bfloat16
    assert beta.dtype == torch.bfloat16
    assert g.dtype == torch.float32
    assert actual_seq_lengths.dtype == torch.int32
    assert initial_state.dtype == torch.bfloat16
    num_seqs = int(actual_seq_lengths.numel())
    v_heads, v_dim = v.shape[1], v.shape[2]
    k_dim = k.shape[2]
    assert initial_state.shape == (num_seqs, v_heads, v_dim, k_dim)
    assert scale == pytest.approx(k_dim**-0.5)

    outs: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    offset = 0
    for idx, length in enumerate(actual_seq_lengths.tolist()):
        end = offset + int(length)
        out_i, st_i = chunk_gated_delta_rule_ref(
            q[offset:end].unsqueeze(0),
            k[offset:end].unsqueeze(0),
            v[offset:end].unsqueeze(0),
            g[offset:end].unsqueeze(0),
            beta[offset:end].unsqueeze(0),
            initial_state=initial_state[idx : idx + 1].transpose(-1, -2),
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        outs.append(out_i.squeeze(0))
        assert st_i is not None
        states.append(st_i.transpose(-1, -2).to(torch.bfloat16))
        offset = end
    assert offset == q.shape[0]
    return torch.cat(outs, dim=0), torch.cat(states, dim=0)


@pytest.fixture
def fake_torch_npu(monkeypatch):
    module = SimpleNamespace(
        npu_chunk_gated_delta_rule=fake_npu_chunk_gated_delta_rule,
        __version__="2.10.0.test",
    )
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    monkeypatch.setattr(npu_aclnn, "_CACHE", {})
    return module


def test_block_doubling_inverse_matches_solve_triangular_on_ill_conditioned_systems():
    """Block-doubling ``(I + L)^{-1}`` stays finite and exact where Euler powers overflow."""
    torch.manual_seed(0)
    n = 64
    raw = torch.randn(4, n, n, dtype=torch.float32) * 1.5
    l_strict = raw.tril(-1)
    eye = torch.eye(n, dtype=torch.float32)
    eye2 = torch.eye(2, dtype=torch.float32)

    got = npu_aclnn._inv_unit_lower_block(l_strict, eye2)
    expected = torch.linalg.solve_triangular(
        eye + l_strict, eye.expand_as(l_strict), upper=False, unitriangular=True
    )
    assert torch.isfinite(got).all()
    rel_err = (got - expected).abs().max() / expected.abs().max()
    assert float(rel_err) < 1e-5


@pytest.mark.parametrize(
    ("batch", "seq_len", "with_init", "out_state", "qk_l2norm"),
    [
        (1, 48, False, False, True),
        (2, 150, False, True, True),
        (2, 128, True, True, False),
    ],
)
def test_exact_block_fp32_matches_reference(
    batch, seq_len, with_init, out_state, qk_l2norm
):
    """``chunk_gated_delta_rule_exact`` reproduces ``chunk_gated_delta_rule_ref`` in FP32."""
    torch.manual_seed(7)
    heads, dim = 4, 16
    query = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16)
    g = -torch.rand(batch, seq_len, heads, dtype=torch.float32) * 0.5
    beta = torch.rand(batch, seq_len, heads, dtype=torch.bfloat16) * 0.5
    init = (
        torch.randn(batch, heads, dim, dim, dtype=torch.float32) if with_init else None
    )

    ref_out, ref_state = chunk_gated_delta_rule_ref(
        query,
        key,
        value,
        g,
        beta,
        initial_state=init,
        output_final_state=out_state,
        use_qk_l2norm_in_kernel=qk_l2norm,
    )
    got_out, got_state = npu_aclnn.chunk_gated_delta_rule_exact(
        query,
        key,
        value,
        g,
        beta,
        initial_state=init,
        output_final_state=out_state,
        use_qk_l2norm_in_kernel=qk_l2norm,
    )
    assert got_out.shape == ref_out.shape
    assert got_out.dtype == ref_out.dtype
    assert torch.allclose(got_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    if out_state:
        assert got_state is not None and ref_state is not None
        assert torch.allclose(got_state, ref_state, atol=1e-4, rtol=1e-4)
    else:
        assert got_state is None


def test_aclnn_wrapper_packs_3d_and_transposes_state(fake_torch_npu):
    """The ACLNN wrapper packs ``[B, T, H, D]`` -> ``[B*T, H, D]`` and transposes state."""
    torch.manual_seed(1)
    batch, seq_len, heads, dim = 2, 70, 4, 16
    query = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16)
    g = -torch.rand(batch, seq_len, heads, dtype=torch.float32) * 0.5
    beta = torch.rand(batch, seq_len, heads, dtype=torch.bfloat16) * 0.5
    init = torch.randn(batch, heads, dim, dim, dtype=torch.bfloat16)

    got_out, got_state = npu_aclnn.chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    q_norm = l2norm(query.float(), dim=-1, eps=1e-6).to(torch.bfloat16)
    k_norm = l2norm(key.float(), dim=-1, eps=1e-6).to(torch.bfloat16)
    ref_out, ref_state = chunk_gated_delta_rule_ref(
        q_norm,
        k_norm,
        value,
        g,
        beta,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    assert got_out.shape == (batch, seq_len, heads, dim)
    assert got_state is not None and got_state.dtype == torch.float32
    assert torch.allclose(got_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    assert ref_state is not None
    assert torch.allclose(got_state, ref_state, atol=2e-2, rtol=2e-2)


def test_aclnn_wrapper_supports_packed_varlen_cu_seqlens(fake_torch_npu):
    """Packed ``cu_seqlens`` converts to ``int32`` ``actual_seq_lengths`` for ACLNN."""
    torch.manual_seed(2)
    lengths = [19, 31]
    total = sum(lengths)
    heads, dim = 4, 16
    query = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    g = -torch.rand(1, total, heads, dtype=torch.float32) * 0.5
    beta = torch.rand(1, total, heads, dtype=torch.bfloat16) * 0.5
    cu = torch.tensor([0, 19, 50], dtype=torch.int32)

    got_out, got_state = npu_aclnn.chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
    )
    assert got_out.shape == (1, total, heads, dim)
    assert got_state is not None and got_state.shape == (2, heads, dim, dim)


def test_aclnn_wrapper_falls_back_for_non_bf16(fake_torch_npu, monkeypatch):
    """FP32 inputs bypass the BF16-only ACLNN op and fall back to exact FP32 GDN."""
    calls: list[object] = []

    def counting_op(*args, **kwargs):
        calls.append(args)
        return fake_npu_chunk_gated_delta_rule(*args, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_chunk_gated_delta_rule=counting_op),
    )
    torch.manual_seed(3)
    query = torch.randn(1, 32, 4, 16, dtype=torch.float32)
    key = torch.randn(1, 32, 4, 16, dtype=torch.float32)
    value = torch.randn(1, 32, 4, 16, dtype=torch.float32)
    g = -torch.rand(1, 32, 4, dtype=torch.float32) * 0.5
    beta = torch.rand(1, 32, 4, dtype=torch.float32) * 0.5

    got, _ = npu_aclnn.chunk_gated_delta_rule(query, key, value, g, beta)
    ref, _ = chunk_gated_delta_rule_ref(query, key, value, g, beta)
    assert calls == []
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Distinct k_dim / v_dim in BF16 should stay on the ACLNN op rather than falling back.
    q_kv = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    k_kv = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    v_kv = torch.randn(1, 16, 4, 32, dtype=torch.bfloat16)
    g_kv = -torch.rand(1, 16, 4, dtype=torch.float32) * 0.5
    b_kv = torch.rand(1, 16, 4, dtype=torch.bfloat16) * 0.5
    got_kv, st_kv = npu_aclnn.chunk_gated_delta_rule(
        q_kv, k_kv, v_kv, g_kv, b_kv, output_final_state=True
    )
    assert len(calls) == 1
    assert got_kv.shape == (1, 16, 4, 32)
    assert st_kv is not None and st_kv.shape == (1, 4, 16, 32)


@pytest.mark.parametrize("chunk_size", [2, 4, 8, 6])
def test_exact_block_fp32_small_and_non_power_of_two_chunk_sizes(chunk_size):
    """Covers the ``n == 2`` base branch (chunk 2/4/8) and non-power-of-two ``solve_triangular`` fallback (chunk 6)."""
    torch.manual_seed(11 + chunk_size)
    query = torch.randn(2, 19, 4, 16, dtype=torch.bfloat16)
    key = torch.randn(2, 19, 4, 16, dtype=torch.bfloat16)
    value = torch.randn(2, 19, 4, 16, dtype=torch.bfloat16)
    g = -torch.rand(2, 19, 4, dtype=torch.float32) * 0.5
    beta = torch.rand(2, 19, 4, dtype=torch.bfloat16) * 0.5

    ref_out, ref_state = chunk_gated_delta_rule_ref(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    got_out, got_state = npu_aclnn.chunk_gated_delta_rule_exact(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.allclose(got_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    assert got_state is not None and ref_state is not None
    assert torch.allclose(got_state, ref_state, atol=1e-4, rtol=1e-4)


def test_aclnn_varlen_fallback_matches_ref_handles_empty_and_rejects_batch_gt_1(
    fake_torch_npu,
):
    """Varlen ``_fallback`` matches per-seq reference, handles empty segments, forwards ``chunk_size``, and rejects B>1."""
    torch.manual_seed(4)
    heads, dim = 4, 16
    # Empty middle segment [0, 11, 11, 25] exercises the end <= start branch on BF16.
    query = torch.randn(1, 25, heads, dim, dtype=torch.bfloat16)
    key = torch.randn(1, 25, heads, dim, dtype=torch.bfloat16)
    value = torch.randn(1, 25, heads, dim, dtype=torch.bfloat16)
    g = -torch.rand(1, 25, heads, dtype=torch.float32) * 0.5
    beta = torch.rand(1, 25, heads, dtype=torch.bfloat16) * 0.5
    cu = torch.tensor([0, 11, 11, 25], dtype=torch.int32)
    init = torch.randn(3, heads, dim, dim, dtype=torch.float32)

    got_out, got_state = npu_aclnn.chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=8,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
    )
    ref0, st0 = chunk_gated_delta_rule_ref(
        query[:, :11],
        key[:, :11],
        value[:, :11],
        g[:, :11],
        beta[:, :11],
        chunk_size=8,
        initial_state=init[0:1],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    ref2, st2 = chunk_gated_delta_rule_ref(
        query[:, 11:25],
        key[:, 11:25],
        value[:, 11:25],
        g[:, 11:25],
        beta[:, 11:25],
        chunk_size=8,
        initial_state=init[2:3],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert st0 is not None and st2 is not None
    expected_out = torch.cat([ref0, ref2], dim=1)
    expected_state = torch.cat([st0, init[1:2], st2], dim=0)
    assert torch.allclose(got_out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    assert got_state is not None
    assert torch.allclose(got_state, expected_state, atol=1e-4, rtol=1e-4)

    # Batch > 1 with cu_seqlens must raise instead of silently slicing over batch.
    q2 = torch.randn(2, 10, heads, dim, dtype=torch.bfloat16)
    k2 = torch.randn(2, 10, heads, dim, dtype=torch.bfloat16)
    v2 = torch.randn(2, 10, heads, dim, dtype=torch.bfloat16)
    g2 = -torch.rand(2, 10, heads, dtype=torch.float32) * 0.5
    b2 = torch.rand(2, 10, heads, dtype=torch.bfloat16) * 0.5
    with pytest.raises(ValueError, match="batch_size == 1"):
        npu_aclnn.chunk_gated_delta_rule(
            q2,
            k2,
            v2,
            g2,
            b2,
            cu_seqlens=torch.tensor([0, 5, 10], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="batch_size == 1"):
        npu_aclnn.chunk_gated_delta_rule(
            q2.float(),
            k2.float(),
            v2.float(),
            g2,
            b2.float(),
            cu_seqlens=torch.tensor([0, 5, 10], dtype=torch.int32),
        )


def test_packed_selection_aclnn_enables_and_block_fp32_disables():
    """``varlen()`` and ``packed_unavailable()`` enable packed forwards for ACLNN and disable them for block-FP32."""
    assert varlen(npu_aclnn.chunk_gated_delta_rule) is True
    assert varlen(npu_aclnn.chunk_gated_delta_rule_exact) is False

    backbone = SimpleNamespace(
        forward_packed=lambda *args, **kwargs: None,
        noncausal=True,
        config={"layer_types": ["linear_attention", "full_attention"]},
    )

    k_block = reference_kernels("npu:0")
    k_block.register(
        Kernel("varlen_attention", lambda *a, **kw: None, "test-va", exact=False)
    )
    k_block.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule_exact,
            "torch-npu-block-fp32",
            exact=False,
        )
    )
    k_block.allow_approximate = True
    assert (
        packed_unavailable(backbone, k_block)
        == "the gated-delta kernel takes no cu_seqlens"
    )

    k_aclnn = reference_kernels("npu:0")
    k_aclnn.register(
        Kernel("varlen_attention", lambda *a, **kw: None, "test-va", exact=False)
    )
    k_aclnn.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule,
            "torch-npu-aclnn",
            exact=False,
        )
    )
    k_aclnn.allow_approximate = True
    assert packed_unavailable(backbone, k_aclnn) is None


@pytest.mark.parametrize("name", ["Ascend910B1", "Ascend910B2"])
def test_ascend910b_stays_on_reference_without_opt_in(
    fake_torch_npu, monkeypatch, name
):
    """Without ``NPU_ACLNN_APPROXIMATE``, neither block-FP32 nor ACLNN registers (quantized/exact safety)."""
    monkeypatch.delenv("NPU_ACLNN_APPROXIMATE", raising=False)
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device(name))
    sources = {k.source for k in kernels.available["chunk_gated_delta_rule"]}
    assert "torch-npu-block-fp32" not in sources
    assert "torch-npu-aclnn" not in sources
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"


@pytest.mark.parametrize("name", ["Ascend910B1", "Ascend910B2"])
def test_ascend910b_registers_approximate_slots_when_opted_in(
    fake_torch_npu, monkeypatch, name
):
    """With ``NPU_ACLNN_APPROXIMATE=1``, exact callers keep ``torch-reference`` and consented callers pick ACLNN."""
    monkeypatch.setenv("NPU_ACLNN_APPROXIMATE", "1")
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device(name))

    assert kernels.preferred_source("chunk_gated_delta_rule") == "torch-npu-aclnn"
    assert kernels.available["chunk_gated_delta_rule"][0].exact is False
    assert (
        kernels.available["chunk_gated_delta_rule"][1].source == "torch-npu-block-fp32"
    )
    assert kernels.available["chunk_gated_delta_rule"][1].exact is False

    # Without approximate consent (e.g. BF16 decision3 or --dtype bfloat16): bit-exact reference runs.
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"

    # With approximate consent (e.g. vela3_d3): native CANN ACLNN runs.
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "torch-npu-aclnn"


def test_ascend910b2_falls_back_to_block_fp32_when_aclnn_absent_or_self_test_fails(
    monkeypatch,
):
    """With ``NPU_ACLNN_APPROXIMATE=1`` and no ACLNN op (or self-test failure), consented callers use block-FP32."""
    monkeypatch.setenv("NPU_ACLNN_APPROXIMATE", "1")
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="2.10.0.test")
    )
    monkeypatch.setattr(npu_aclnn, "_CACHE", {})
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device("Ascend910B2"))
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "torch-npu-block-fp32"

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_chunk_gated_delta_rule=fake_npu_chunk_gated_delta_rule),
    )
    monkeypatch.setattr(npu_aclnn, "_CACHE", {"self_test:0": "ACL launch error"})
    kernels = accelerator.kernels(device("Ascend910B2"))
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "torch-npu-block-fp32"


@pytest.mark.parametrize("name", ["Ascend950DT_9572", "Ascend910_9362", "Ascend910B4"])
def test_other_socs_do_not_register_npu_aclnn(fake_torch_npu, monkeypatch, name):
    """Only recorded ``ascend910b`` SoCs register ``torch-npu-block-fp32`` / ``torch-npu-aclnn``."""
    monkeypatch.setenv("NPU_ACLNN_APPROXIMATE", "1")
    accelerator = NPUAccelerator()
    kernels = accelerator.kernels(device(name))
    sources = {k.source for k in kernels.available["chunk_gated_delta_rule"]}
    assert "torch-npu-block-fp32" not in sources
    assert "torch-npu-aclnn" not in sources


def test_native_engine_generate_disables_approximate_without_overriding_exact_slots(
    monkeypatch,
):
    """``generate()`` disables approximate slots (reverting NPU ACLNN to reference) while keeping exact=True slots intact."""
    kernels = reference_kernels("npu:0")
    kernels.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule_exact,
            "torch-npu-block-fp32",
            exact=False,
        )
    )
    kernels.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule,
            "torch-npu-aclnn",
            exact=False,
        )
    )
    kernels.allow_approximate = True

    class DummyGate:
        def on(self, _adapter):
            return nullcontext()

    backbone = Qwen3_5Backbone.__new__(Qwen3_5Backbone)
    object.__setattr__(backbone, "split", None)

    model = NativeEngineModel.__new__(NativeEngineModel)
    model.kernels = kernels
    model.gate = DummyGate()  # type: ignore[assignment]
    model.lm_head = torch.zeros(4, 4)
    model.device = torch.device("cpu")
    model.backbone = backbone
    model._backbone_lock = threading.Lock()
    model.threads_resolver = None
    model._cpu_threads = torch.get_num_threads()
    model.autocast = nullcontext  # type: ignore[method-assign]

    gen_seen: list[tuple[bool, str]] = []

    def fake_greedy(*_args, **_kwargs):
        gen_seen.append(
            (
                model.kernels.allow_approximate,
                model.kernels.select("chunk_gated_delta_rule").source,
            )
        )
        return [[1, 2]]

    monkeypatch.setattr("vllm_srun.engines.native.engine.greedy", fake_greedy)
    assert model.generate([[1]], max_new_tokens=2, eos_token_id=2, pad_token_id=0) == [
        [1, 2]
    ]
    assert gen_seen == [(False, "torch-reference")]
    assert model.kernels.allow_approximate is True
    assert model.kernels.select("chunk_gated_delta_rule").source == "torch-npu-aclnn"

    # An exact=True slot on another accelerator (e.g. CUDA FLA) is NOT swapped out.
    cuda_kernels = reference_kernels("cuda:0")
    cuda_kernels.register(
        Kernel("chunk_gated_delta_rule", chunk_gated_delta_rule_ref, "fla", exact=True)
    )
    cuda_kernels.allow_approximate = True
    model.kernels = cuda_kernels
    gen_seen.clear()
    assert model.generate([[1]], max_new_tokens=2, eos_token_id=2, pad_token_id=0) == [
        [1, 2]
    ]
    assert gen_seen == [(False, "fla")]
    assert cuda_kernels.allow_approximate is True

    # Also works on minimal stubs that do not attach ``kernels``.
    del model.kernels
    monkeypatch.setattr(
        "vllm_srun.engines.native.engine.greedy", lambda *_a, **_kw: [[3]]
    )
    assert model.generate([[1]], max_new_tokens=1, eos_token_id=2, pad_token_id=0) == [
        [3]
    ]
