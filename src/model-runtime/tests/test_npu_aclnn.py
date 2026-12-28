"""Native CANN ACLNN GDN slot on Ascend 910B2: unit-tested on CPU."""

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
    gated_delta_heads,
    l2norm,
    reference_kernels,
)
from vllm_srun.accel.npu import NPUAccelerator
from vllm_srun.engines.native.engine import NativeEngineModel
from vllm_srun.engines.native.models.packed import (
    Packed,
    packed_gated_delta,
    packed_unavailable,
)
from vllm_srun.engines.native.models.qwen3_5 import GatedDeltaNet, Qwen3_5Backbone
from vllm_srun.engines.native.models.tree import varlen


def _device(name: str) -> SimpleNamespace:
    return SimpleNamespace(label="npu:0", index=0, name=name)


def _inputs(
    b: int,
    t: int,
    *,
    heads: int = 4,
    k_heads: int | None = None,
    k_dim: int = 16,
    v_dim: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    kh = heads if k_heads is None else k_heads
    vd = k_dim if v_dim is None else v_dim
    return (
        torch.randn(b, t, kh, k_dim, dtype=dtype),
        torch.randn(b, t, kh, k_dim, dtype=dtype),
        torch.randn(b, t, heads, vd, dtype=dtype),
        -torch.rand(b, t, heads, dtype=torch.float32) * 0.5,
        torch.rand(b, t, heads, dtype=dtype) * 0.5,
    )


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
    """Stand-in CANN ACLNN op: checks packed 3D contract (with grouped Q/K) and runs per-seq ref."""
    assert q.ndim == k.ndim == v.ndim == 3
    assert {q.dtype, k.dtype, v.dtype, beta.dtype, initial_state.dtype} == {
        torch.bfloat16
    }
    assert g.dtype == torch.float32 and actual_seq_lengths.dtype == torch.int32
    assert v.shape[1] % q.shape[1] == 0 and q.shape[1] == k.shape[1]
    assert initial_state.shape == (
        actual_seq_lengths.numel(),
        v.shape[1],
        v.shape[2],
        k.shape[2],
    )
    assert scale == pytest.approx(k.shape[2] ** -0.5)

    q_exp, k_exp = q, k
    if v.shape[1] > q.shape[1]:
        rep = v.shape[1] // q.shape[1]
        q_exp = q.repeat_interleave(rep, dim=1)
        k_exp = k.repeat_interleave(rep, dim=1)

    outs, states, offset = [], [], 0
    for idx, length in enumerate(actual_seq_lengths.tolist()):
        end = offset + int(length)
        out_i, st_i = chunk_gated_delta_rule_ref(
            q_exp[offset:end].unsqueeze(0),
            k_exp[offset:end].unsqueeze(0),
            v[offset:end].unsqueeze(0),
            g[offset:end].unsqueeze(0),
            beta[offset:end].unsqueeze(0),
            initial_state=initial_state[idx : idx + 1].transpose(-1, -2),
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        assert st_i is not None
        outs.append(out_i.squeeze(0))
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


def test_aclnn_wrapper_packs_3d_varlen_and_transposes_state(fake_torch_npu):
    """Packs ``[B, T, H, D]`` and varlen ``cu_seqlens`` into 3D ACLNN calls with state transpose."""
    inputs = _inputs(2, 70, seed=1)
    q, k, v, g, beta = inputs
    init = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
    got_out, got_state = npu_aclnn.chunk_gated_delta_rule(
        *inputs,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    ref_out, ref_state = chunk_gated_delta_rule_ref(
        l2norm(q.float(), dim=-1, eps=1e-6).to(torch.bfloat16),
        l2norm(k.float(), dim=-1, eps=1e-6).to(torch.bfloat16),
        v,
        g,
        beta,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    assert got_out.shape == (2, 70, 4, 16)
    assert got_state is not None and got_state.dtype == torch.float32
    assert ref_state is not None
    assert torch.allclose(got_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(got_state, ref_state, atol=2e-2, rtol=2e-2)

    cu = torch.tensor([0, 19, 50], dtype=torch.int32)
    out_v, st_v = npu_aclnn.chunk_gated_delta_rule(
        *_inputs(1, 50, seed=2),
        output_final_state=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
    )
    assert out_v.shape == (1, 50, 4, 16)
    assert st_v is not None and st_v.shape == (2, 4, 16, 16)


def test_aclnn_wrapper_fallback_and_asymmetric_dims(fake_torch_npu, monkeypatch):
    """FP32 inputs fall back to reference; distinct ``k_dim``/``v_dim`` in BF16 stay on ACLNN."""
    calls: list[object] = []

    def counting_op(*args, **kwargs):
        calls.append(args)
        return fake_npu_chunk_gated_delta_rule(*args, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_chunk_gated_delta_rule=counting_op),
    )
    fp32 = _inputs(1, 32, dtype=torch.float32, seed=3)
    got, _ = npu_aclnn.chunk_gated_delta_rule(*fp32)
    ref, _ = chunk_gated_delta_rule_ref(*fp32)
    assert calls == [] and torch.equal(got, ref)

    got_kv, st_kv = npu_aclnn.chunk_gated_delta_rule(
        *_inputs(1, 16, k_dim=16, v_dim=32, seed=4), output_final_state=True
    )
    assert len(calls) == 1 and got_kv.shape == (1, 16, 4, 32)
    assert st_kv is not None and st_kv.shape == (1, 4, 16, 32)


def test_aclnn_varlen_fallback_empty_segment_and_batch_gt_1(fake_torch_npu):
    """Empty varlen segments fall back cleanly (forwarding ``chunk_size``); ``B > 1`` raises."""
    inputs = _inputs(1, 25, seed=5)
    cu = torch.tensor([0, 11, 11, 25], dtype=torch.int32)
    init = torch.randn(3, 4, 16, 16, dtype=torch.float32)

    got_out, got_state = npu_aclnn.chunk_gated_delta_rule(
        *inputs,
        chunk_size=8,
        initial_state=init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
    )

    def ref_seg(slc: slice, idx: int):
        return chunk_gated_delta_rule_ref(
            *(x[:, slc] for x in inputs),
            chunk_size=8,
            initial_state=init[idx : idx + 1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    r0, s0 = ref_seg(slice(0, 11), 0)
    r2, s2 = ref_seg(slice(11, 25), 2)
    assert s0 is not None and s2 is not None and got_state is not None
    assert torch.equal(got_out, torch.cat([r0, r2], dim=1))
    assert torch.equal(got_state, torch.cat([s0, init[1:2], s2], dim=0))

    cu_bad = torch.tensor([0, 5, 10], dtype=torch.int32)
    for dtype in (torch.bfloat16, torch.float32):
        with pytest.raises(ValueError, match="batch_size == 1"):
            npu_aclnn.chunk_gated_delta_rule(
                *_inputs(2, 10, dtype=dtype, seed=6), cu_seqlens=cu_bad
            )


def test_packed_selection_enables_for_aclnn_only():
    """``varlen()`` and ``packed_unavailable()`` enable packed forwards for ACLNN, not reference."""
    assert varlen(npu_aclnn.chunk_gated_delta_rule) is True
    assert varlen(chunk_gated_delta_rule_ref) is False
    backbone = SimpleNamespace(
        forward_packed=lambda *a, **kw: None,
        noncausal=True,
        config={"layer_types": ["linear_attention", "full_attention"]},
    )
    kernels = reference_kernels("npu:0")
    kernels.register(
        Kernel("varlen_attention", lambda *a, **kw: None, "test-va", exact=False)
    )
    kernels.allow_approximate = True
    assert (
        packed_unavailable(backbone, kernels)
        == "the gated-delta kernel takes no cu_seqlens"
    )
    kernels.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule,
            "torch-npu-aclnn",
            exact=False,
        )
    )
    assert packed_unavailable(backbone, kernels) is None


@pytest.mark.parametrize(
    ("name", "opt_in", "registered"),
    [
        ("Ascend910B1", False, False),
        ("Ascend910B2", False, False),
        ("Ascend910B1", True, True),
        ("Ascend910B2", True, True),
        ("Ascend950DT_9572", True, False),
        ("Ascend910_9362", True, False),
        ("Ascend910B4", True, False),
    ],
)
def test_soc_and_opt_in_registration_matrix(
    fake_torch_npu, monkeypatch, name, opt_in, registered
):
    """Registers ``torch-npu-aclnn`` (``exact=False``) only on ``ascend910b`` with ``NPU_ACLNN_APPROXIMATE``."""
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    if opt_in:
        monkeypatch.setenv("NPU_ACLNN_APPROXIMATE", "1")
    else:
        monkeypatch.delenv("NPU_ACLNN_APPROXIMATE", raising=False)

    kernels = NPUAccelerator().kernels(_device(name))
    avail = kernels.available["chunk_gated_delta_rule"]
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"
    kernels.allow_approximate = True
    if registered:
        assert [k.source for k in avail] == ["torch-npu-aclnn", "torch-reference"]
        assert avail[0].exact is False
        assert kernels.select("chunk_gated_delta_rule").source == "torch-npu-aclnn"
    else:
        assert "torch-npu-aclnn" not in {k.source for k in avail}
        assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"


def test_stays_on_reference_when_op_absent_or_self_test_fails(monkeypatch):
    """Missing ACLNN op or failed ``self_test`` keeps the slot on ``torch-reference``."""
    monkeypatch.setenv("NPU_ACLNN_APPROXIMATE", "1")
    monkeypatch.delenv("FLA_NPU_APPROXIMATE", raising=False)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="2.10.0.test")
    )
    monkeypatch.setattr(npu_aclnn, "_CACHE", {})

    kernels = NPUAccelerator().kernels(_device("Ascend910B2"))
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"

    inputs = _inputs(1, 16, seed=7)
    assert torch.equal(
        npu_aclnn.chunk_gated_delta_rule(*inputs)[0],
        chunk_gated_delta_rule_ref(*inputs)[0],
    )

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_chunk_gated_delta_rule=fake_npu_chunk_gated_delta_rule),
    )
    monkeypatch.setattr(npu_aclnn, "_CACHE", {"self_test:0": "ACL launch error"})
    kernels = NPUAccelerator().kernels(_device("Ascend910B2"))
    kernels.allow_approximate = True
    assert kernels.select("chunk_gated_delta_rule").source == "torch-reference"


def test_native_engine_generate_disables_approximate_only(monkeypatch):
    """``generate()`` turns off ``allow_approximate`` (reverting ACLNN) without altering ``exact=True`` slots."""
    backbone = Qwen3_5Backbone.__new__(Qwen3_5Backbone)
    object.__setattr__(backbone, "split", None)
    model = NativeEngineModel.__new__(NativeEngineModel)
    model.gate = SimpleNamespace(on=lambda _a: nullcontext())  # type: ignore[assignment]
    model.lm_head = torch.zeros(4, 4)
    model.device = torch.device("cpu")
    model.backbone = backbone
    model._backbone_lock = threading.Lock()
    model.threads_resolver = None
    model._cpu_threads = torch.get_num_threads()
    model.autocast = nullcontext  # type: ignore[method-assign]

    seen: list[tuple[bool, str]] = []

    def fake_greedy(*_a, **_kw):
        if hasattr(model, "kernels"):
            seen.append(
                (
                    model.kernels.allow_approximate,
                    model.kernels.select("chunk_gated_delta_rule").source,
                )
            )
        return [[1, 2]]

    monkeypatch.setattr("vllm_srun.engines.native.engine.greedy", fake_greedy)

    def call() -> list[list[int]]:
        return model.generate([[1]], max_new_tokens=2, eos_token_id=2, pad_token_id=0)

    # NPU approximate slot reverts to reference inside generate(), then restores.
    npu_k = reference_kernels("npu:0")
    npu_k.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule,
            "torch-npu-aclnn",
            exact=False,
        )
    )
    npu_k.allow_approximate = True
    model.kernels = npu_k
    assert call() == [[1, 2]]
    assert seen == [(False, "torch-reference")]
    assert npu_k.allow_approximate is True
    assert npu_k.select("chunk_gated_delta_rule").source == "torch-npu-aclnn"

    # Exact accelerator slot (e.g. CUDA FLA) stays active during generate().
    cuda_k = reference_kernels("cuda:0")
    cuda_k.register(
        Kernel("chunk_gated_delta_rule", chunk_gated_delta_rule_ref, "fla", exact=True)
    )
    cuda_k.allow_approximate = True
    model.kernels = cuda_k
    seen.clear()
    assert call() == [[1, 2]]
    assert seen == [(False, "fla")] and cuda_k.allow_approximate is True

    # Minimal stubs without a kernels attribute still work.
    del model.kernels
    assert call() == [[1, 2]]


def test_grouped_heads_zero_state_cache_and_actual_seq_lengths(
    fake_torch_npu, monkeypatch
):
    """ACLNN receives unexpanded grouped Q/K, reuses cached zero state, and uses ``Packed.actual_seq_lengths``."""
    monkeypatch.setattr(npu_aclnn, "_ZERO_STATE_CACHE", {})
    seen: list[dict[str, object]] = []

    def recording_op(q, k, v, **kwargs):
        seen.append(
            {
                "q_heads": q.shape[1],
                "k_heads": k.shape[1],
                "v_heads": v.shape[1],
                "init_ptr": kwargs["initial_state"].data_ptr(),
                "init_is_inference": kwargs["initial_state"].is_inference(),
                "seq_lengths": kwargs["actual_seq_lengths"],
            }
        )
        return fake_npu_chunk_gated_delta_rule(q, k, v, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_chunk_gated_delta_rule=recording_op),
    )

    q, k, v, g, beta = _inputs(1, 30, heads=4, k_heads=2, seed=11)
    q_aclnn, k_aclnn = gated_delta_heads(npu_aclnn.chunk_gated_delta_rule, q, k, v)
    assert q_aclnn.shape[2] == 2 and k_aclnn.shape[2] == 2
    q_ref, k_ref = gated_delta_heads(chunk_gated_delta_rule_ref, q, k, v)
    assert q_ref.shape[2] == 4 and k_ref.shape[2] == 4

    packed = Packed([11, 19], torch.device("cpu"))
    with torch.inference_mode():
        out1, _ = npu_aclnn.chunk_gated_delta_rule(
            q_aclnn,
            k_aclnn,
            v,
            g=g,
            beta=beta,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=packed.cu_seqlens,
            cu_seqlens_cpu=packed.cu_seqlens_cpu,
            actual_seq_lengths=packed.actual_seq_lengths,
        )
    out2, final_state = npu_aclnn.chunk_gated_delta_rule(
        q_aclnn,
        k_aclnn,
        v,
        g=g,
        beta=beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=packed.cu_seqlens,
        cu_seqlens_cpu=packed.cu_seqlens_cpu,
        actual_seq_lengths=packed.actual_seq_lengths,
    )
    assert torch.equal(out1, out2)
    assert final_state is not None and final_state.shape == (2, 4, 16, 16)
    assert len(seen) == 2
    assert (
        seen[0]["q_heads"] == 2 and seen[0]["k_heads"] == 2 and seen[0]["v_heads"] == 4
    )
    assert seen[0]["init_ptr"] == seen[1]["init_ptr"]
    assert seen[0]["init_is_inference"] is False
    assert seen[0]["seq_lengths"] is packed.actual_seq_lengths
    # Cached zero initial state stays strictly zero even after output_final_state=True.
    assert len(npu_aclnn._ZERO_STATE_CACHE) == 1
    cached_zero = next(iter(npu_aclnn._ZERO_STATE_CACHE.values()))
    assert int(torch.count_nonzero(cached_zero).item()) == 0

    # Mismatched actual_seq_lengths segment count is rejected explicitly.
    with pytest.raises(ValueError, match="actual_seq_lengths length"):
        npu_aclnn.chunk_gated_delta_rule(
            q_aclnn,
            k_aclnn,
            v,
            g=g,
            beta=beta,
            cu_seqlens=packed.cu_seqlens,
            cu_seqlens_cpu=packed.cu_seqlens_cpu,
            actual_seq_lengths=torch.tensor([30], dtype=torch.int32),
        )

    # Fallback on FP32 expands grouped heads cleanly and rejects non-divisible head counts.
    fp32 = _inputs(1, 12, heads=4, k_heads=2, dtype=torch.float32, seed=12)
    got_fb, _ = npu_aclnn.chunk_gated_delta_rule(*fp32, use_qk_l2norm_in_kernel=True)
    ref_fb, _ = chunk_gated_delta_rule_ref(
        fp32[0].repeat_interleave(2, dim=2),
        fp32[1].repeat_interleave(2, dim=2),
        fp32[2],
        fp32[3],
        fp32[4],
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.equal(got_fb, ref_fb)
    bad_fp32 = _inputs(1, 8, heads=4, k_heads=3, dtype=torch.float32, seed=13)
    with pytest.raises(ValueError, match="multiple of query heads"):
        npu_aclnn.chunk_gated_delta_rule(*bad_fp32, use_qk_l2norm_in_kernel=True)


def test_gdn_module_grouped_heads_forward_and_packed(fake_torch_npu, monkeypatch):
    """``GatedDeltaNet.forward`` and ``packed_gated_delta`` pass unexpanded grouped heads to ACLNN."""
    seen_q_heads: list[int] = []

    def recording_op(q, k, v, **kwargs):
        seen_q_heads.append(int(q.shape[1]))
        return fake_npu_chunk_gated_delta_rule(q, k, v, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_chunk_gated_delta_rule=recording_op),
    )
    cfg = {
        "hidden_size": 32,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
    }
    torch.manual_seed(20)
    gdn = GatedDeltaNet(cfg).to(torch.bfloat16)
    with torch.no_grad():
        gdn.A_log.normal_(0.0, 0.2)
        gdn.dt_bias.normal_(0.0, 0.2)

    kernels_aclnn = reference_kernels("cpu")
    kernels_aclnn.register(
        Kernel(
            "chunk_gated_delta_rule",
            npu_aclnn.chunk_gated_delta_rule,
            "torch-npu-aclnn",
            exact=False,
        )
    )
    kernels_aclnn.allow_approximate = True
    kernels_ref = reference_kernels("cpu")

    # Standard padded/unpadded forward.
    x_pad = torch.randn(2, 10, 32, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_aclnn = gdn(x_pad, None, kernels_aclnn)
        y_ref = gdn(x_pad, None, kernels_ref)
    assert seen_q_heads == [2]
    assert torch.allclose(y_aclnn.float(), y_ref.float(), atol=2e-2, rtol=2e-2)

    # Packed varlen forward.
    packed = Packed([7, 9], torch.device("cpu"))
    x_pack = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    with torch.inference_mode():
        p_aclnn = packed_gated_delta(gdn, x_pack, packed, kernels_aclnn)
        p_ref = packed_gated_delta(gdn, x_pack, packed, kernels_ref)
    assert seen_q_heads == [2, 2]
    assert torch.allclose(p_aclnn.float(), p_ref.float(), atol=2e-2, rtol=2e-2)
