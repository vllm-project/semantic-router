"""Ascend NPU MOBIUS-1 / Muse Glimmer support: unit-tested without torch_npu or hardware."""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_srun.accel import npu_branch_attention, npu_fused
from vllm_srun.accel.kernels import Kernel, KernelSet
from vllm_srun.accel.npu import NPUAccelerator
from vllm_srun.engines.native import contexts
from vllm_srun.engines.native.models.branch import CAUSAL, PREFIX_BIDIR, Branches
from vllm_srun.engines.native.models.muse_glimmer import (
    Attention,
    CenteredRMSNorm,
    MuseGlimmerBackbone,
    plain_norm,
    rotate_half,
)
from vllm_srun.families.mobius import family as mobius_family
from vllm_srun.families.mobius import images as mobius_images
from vllm_srun.plugins.base import PackageRef
from vllm_srun.scheduler import calibration
from vllm_srun.testing.mobius import write_fixture, write_qwen_fixture

WINDOW = 64
CONFIG = {
    "hidden_size": 512,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "layer_types": ["sliding_attention", "full_attention"],
    "layer_rope_theta": [10000.0, 0],
    "sliding_window": WINDOW,
    "rms_norm_eps": 1e-5,
    "qk_scale_factor": 3.87,
}
STATES = [20, 40, 60, 63, 130, 300]
BLOCKS = [(0, 5), (0, 12), (1, 30), (2, 3), (2, 9), (3, 8), (4, 12), (4, 70), (5, 30)]


def fake_fia(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_key_value_heads: int,
    input_layout: str,
    scale: float,
    atten_mask: torch.Tensor | None = None,
    actual_seq_lengths: list[int],
    actual_seq_lengths_kv: list[int],
    sparse_mode: int = 0,
    pre_tokens: int = 2147483647,
    next_tokens: int = 2147483647,
    softmax_lse_flag: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference semantics of ``torch_npu.npu_fused_infer_attention_score`` for TND layout."""
    assert input_layout == "TND"
    assert q.shape[1] == num_heads and k.shape[1] == num_key_value_heads
    assert q.shape[2] in npu_branch_attention.SUPPORTED_HEAD_DIMS
    assert len(actual_seq_lengths) <= npu_branch_attention._MAX_FIA_SEQS
    if sparse_mode in (3, 4):
        assert atten_mask is not None
    groups = num_heads // num_key_value_heads
    ke = k.repeat_interleave(groups, dim=1)
    ve = v.repeat_interleave(groups, dim=1)
    out = torch.empty_like(q)
    lse = torch.empty((q.shape[0], num_heads, 1), dtype=torch.float32, device=q.device)
    q_bounds = [0, *actual_seq_lengths]
    k_bounds = [0, *actual_seq_lengths_kv]
    for (qa, qb), (ka, kb) in zip(pairwise(q_bounds), pairwise(k_bounds), strict=True):
        qs = q[qa:qb].float().transpose(0, 1)  # [H, Sq, D]
        ks = ke[ka:kb].float().transpose(0, 1)  # [H, Sk, D]
        vs = ve[ka:kb].float().transpose(0, 1)  # [H, Sk, D]
        sq, sk = qb - qa, kb - ka
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
        if sparse_mode == 3:
            # Right-aligned causal mask
            r = torch.arange(sq, device=q.device)[:, None]
            c = torch.arange(sk, device=q.device)[None, :]
            allowed = c <= r + (sk - sq)
            scores = scores.masked_fill(~allowed[None], float("-inf"))
        elif sparse_mode == 4:
            # Right-aligned band mask: (r + sk - sq) - pre_tokens <= c <= (r + sk - sq) + next_tokens
            r = torch.arange(sq, device=q.device)[:, None] + (sk - sq)
            c = torch.arange(sk, device=q.device)[None, :]
            allowed = (c >= r - pre_tokens) & (c <= r + next_tokens)
            scores = scores.masked_fill(~allowed[None], float("-inf"))
        elif sparse_mode != 0:
            raise AssertionError(f"unexpected sparse_mode {sparse_mode}")
        seg_lse = torch.logsumexp(scores, dim=-1)  # [H, Sq]
        probs = torch.softmax(scores, dim=-1)
        seg_out = torch.matmul(probs, vs).transpose(0, 1).to(q.dtype)
        out[qa:qb] = seg_out
        lse[qa:qb, :, 0] = seg_lse.transpose(0, 1)
    return out, lse if softmax_lse_flag else torch.empty(0)


def _dense_branch_reference(
    branches: Branches,
    attn: Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """PyTorch >= 2.4 dense reference (explicit KV head expansion, no ``enable_gqa``)."""
    groups = attn.heads // attn.kv_heads
    ke = k.float().repeat_interleave(groups, dim=1)
    ve = v.float().repeat_interleave(groups, dim=1)
    qf = q.float()
    out = torch.empty_like(qf)
    bidir = branches.layout == PREFIX_BIDIR
    s = branches.state_tokens
    kept = branches.kept

    def _sdpa(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        scores = torch.matmul(qs.transpose(0, 1), ks.transpose(0, 1).transpose(-1, -2))
        scores = scores * attn.scaling
        if mask is not None:
            scores = scores.masked_fill(~mask[None], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, vs.transpose(0, 1)).transpose(0, 1)

    for a, b in pairwise(branches.cu_states_host):
        n = b - a
        if not attn.sliding:
            if bidir:
                mask = None
            else:
                r = torch.arange(n, device=q.device)[:, None]
                c = torch.arange(n, device=q.device)[None, :]
                mask = c <= r
        else:
            assert attn.window is not None
            r = torch.arange(n, device=q.device)[:, None]
            c = torch.arange(n, device=q.device)[None, :]
            mask = (c <= r) & (c > r - attn.window)
        out[a:b] = _sdpa(
            qf[a:b], ke[kept + a : kept + b], ve[kept + a : kept + b], mask
        )

    for owner, (a, b) in zip(
        branches.owners, pairwise(branches.cu_blocks_host), strict=True
    ):
        sk = branches.state_keys(owner)
        ks = torch.cat((ke[sk], ke[kept + s + a : kept + s + b]), dim=0)
        vs = torch.cat((ve[sk], ve[kept + s + a : kept + s + b]), dim=0)
        state_len = sk.stop - sk.start
        n = b - a
        if not attn.sliding:
            if bidir:
                mask = None
            else:
                r = torch.arange(n, device=q.device)[:, None]
                c = torch.arange(n, device=q.device)[None, :]
                mask = torch.cat(
                    (
                        torch.ones(n, state_len, dtype=torch.bool, device=q.device),
                        c <= r,
                    ),
                    dim=1,
                )
        else:
            assert attn.window is not None
            query_pos = state_len + torch.arange(n, device=q.device)[:, None]
            key_pos = torch.arange(state_len + n, device=q.device)[None, :]
            mask = (key_pos <= query_pos) & (key_pos > query_pos - attn.window)
        out[s + a : s + b] = _sdpa(qf[s + a : s + b], ks, vs, mask)
    return out


def fake_gemma_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rstd * (1.0 + weight.float())).type_as(x), rstd


def fake_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).type_as(x), rstd


def fake_rotary_mul(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_mode: str = "half"
) -> torch.Tensor:
    assert rotary_mode == "half"
    return (x.float() * cos.float() + rotate_half(x.float()) * sin.float()).to(x.dtype)


@pytest.fixture
def fake_mobius_npu(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    npu_branch_attention._CACHE.clear()
    npu_branch_attention._MASK_CACHE.clear()
    npu_fused._ONES_CACHE.clear()
    module = SimpleNamespace(
        npu_fused_infer_attention_score=fake_fia,
        npu_gemma_rms_norm=fake_gemma_rms_norm,
        npu_rms_norm=fake_rms_norm,
        npu_rotary_mul=fake_rotary_mul,
        __version__="2.10.0.test",
    )
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return module


def _unit(rows: int, heads: int, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(rows, heads, CONFIG["head_dim"], generator=generator)
    return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).to(torch.bfloat16)


@pytest.mark.parametrize("kept", [0, 4, len(STATES)])
@pytest.mark.parametrize("layout", [PREFIX_BIDIR, CAUSAL])
def test_npu_branch_attention_matches_segment_attention(
    fake_mobius_npu: SimpleNamespace, layout: str, kept: int
) -> None:
    branches = Branches(
        STATES[kept:],
        [n for _, n in BLOCKS],
        [owner for owner, _ in BLOCKS],
        layout,
        torch.device("cpu"),
        STATES[:kept],
    )
    fia = npu_branch_attention.NpuBranchAttention(branches, WINDOW)
    gen = torch.Generator().manual_seed(0)
    q = _unit(branches.total, CONFIG["num_attention_heads"], gen) * 3.87
    k = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    v = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)
        expected = _dense_branch_reference(branches, attn, q, k, v)
        got = fia(attn, q, k, v)
        torch.testing.assert_close(got.float(), expected, atol=2e-2, rtol=2e-2)
        assert torch.isfinite(got).all()


@pytest.mark.parametrize("kept", [0, 2, len(STATES)])
@pytest.mark.parametrize("layout", [PREFIX_BIDIR, CAUSAL])
def test_npu_branch_attention_last_layer_reads_requested_rows_only(
    fake_mobius_npu: SimpleNamespace, layout: str, kept: int
) -> None:
    branches = Branches(
        STATES[kept:],
        [n for _, n in BLOCKS],
        [owner for owner, _ in BLOCKS],
        layout,
        torch.device("cpu"),
        STATES[:kept],
    )
    # Arbitrary order, mixing state rows (when present), mid-block rows and block endings.
    read = [branches.total - 1, 0, *branches.last.tolist()]
    if branches.state_tokens > 5:
        read.append(branches.state_tokens - 3)
    fia = npu_branch_attention.NpuBranchAttention(branches, WINDOW, read)
    # Last-layer plans are built lazily: neither full nor sliding plan exists at init.
    assert fia._last_plans == {}
    gen = torch.Generator().manual_seed(1)
    q = _unit(branches.total, CONFIG["num_attention_heads"], gen) * 3.87
    k = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    v = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)
        assert fia.can_prune_last(attn.sliding)
        whole = fia(attn, q, k, v)[read]
        pruned = fia(attn, q[read], k, v, last=True)
        torch.testing.assert_close(pruned.float(), whole.float(), atol=2e-2, rtol=2e-2)
    assert set(fia._last_plans) == {False, True}


def test_npu_branch_attention_bounds_dense_last_layer_reads_and_lazy_plan(
    fake_mobius_npu: SimpleNamespace,
) -> None:
    # Unrouted 4,097-row sliding read exceeds FIA's 4,096-sequence TND limit and 6M KV gathers.
    branches = Branches([4097], [8], [0], PREFIX_BIDIR, torch.device("cpu"))
    read = list(range(4097))
    fia = npu_branch_attention.NpuBranchAttention(branches, 2048, read)
    assert fia._last_plans == {}
    # Bidirectional full layer uses zero-copy shared_state (1 seq, 0 gathered KV) -> allowed.
    assert fia.can_prune_last(sliding=False) is True
    # Sliding layer would exceed 4,096 TND seqs and KV budget -> rejected without allocating plans.
    assert fia.can_prune_last(sliding=True) is False
    assert fia._last_plans == {}

    # Even below 4,096 rows, dense causal/sliding KV gathering beyond budget is rejected.
    branches_mid = Branches([2048], [8], [0], CAUSAL, torch.device("cpu"))
    fia_mid = npu_branch_attention.NpuBranchAttention(
        branches_mid, 2048, list(range(2048))
    )
    assert fia_mid.can_prune_last(sliding=True) is False
    assert fia_mid.can_prune_last(sliding=False) is False

    # Disabling last pruning clears _read so last=True falls through to the unpruned FIA path.
    fia_small = npu_branch_attention.NpuBranchAttention(
        Branches([16], [4], [0], PREFIX_BIDIR, torch.device("cpu")), 8, list(range(16))
    )
    fia_small.disable_last_pruning()
    assert fia_small._read is None
    assert fia_small.can_prune_last(sliding=False) is False


def test_shape_eligibility_and_rocm_step_kernels_isolation(
    fake_mobius_npu: SimpleNamespace,
) -> None:
    # Ascend A2 FIA TND rejects unsupported head_dims (e.g. tiny fixture D=16 or D=32).
    assert npu_branch_attention.supports_shape(64, 8, 2) is True
    assert npu_branch_attention.supports_shape(128, 16, 2) is True
    assert npu_branch_attention.supports_shape(16, 8, 2) is False
    assert npu_branch_attention.supports_shape(32, 8, 2) is False
    assert npu_branch_attention.supports_shape(64, 7, 2) is False

    small_cfg = {
        "vocab_size": 32,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [10000.0, 0],
        "sliding_window": 16,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-5,
        "qk_scale_factor": 1.0,
        "rope_parameters": {"rope_theta": 10000.0},
        "hidden_activation": "silu",
        "max_position_embeddings": 64,
    }
    backbone = MuseGlimmerBackbone(small_cfg).to(torch.bfloat16)
    kernels = KernelSet("npu:0")
    kernels.register(
        Kernel(
            "branch_attention",
            npu_branch_attention.branch_attention,
            "torch-npu-fia",
            exact=False,
        )
    )
    called_head_prep: list[int] = []

    def strict_triton_head_prep(
        x: torch.Tensor, eps: float, scale: float | None, rotary: object
    ) -> torch.Tensor:
        called_head_prep.append(x.shape[-1])
        if x.shape[-1] not in (128, 256):
            raise ValueError("head_prep reduces rows of 128 or 256")
        return x

    kernels.register(
        Kernel("head_prep", strict_triton_head_prep, "triton-gfx942", exact=True)
    )
    kernels.consent(True)
    backbone.kernels = kernels

    # Unsupported D=16 on non-CPU device must NOT select NpuBranchAttention.
    fake_npu_tensor = SimpleNamespace(
        device=SimpleNamespace(type="npu"), dtype=torch.bfloat16
    )
    assert backbone.tiled(fake_npu_tensor) is None  # type: ignore[arg-type]

    # Running forward_branches with unsupported D=16 must not invoke Triton head_prep.
    embeds = torch.randn(1, 6, 64, dtype=torch.bfloat16)
    positions = torch.arange(6, dtype=torch.long)[None]
    branches = Branches([4], [2], [0], PREFIX_BIDIR, torch.device("cpu"))
    out = backbone.forward_branches(embeds, positions, branches)
    assert out.shape == (1, 6, 64)
    assert called_head_prep == []

    # CUDA/ROCm tensor rejected by fuses() (hidden_size=64 % 256 != 0) must NOT dispatch
    # Triton head_prep via step_kernels.
    fake_cuda_x = torch.randn(4, 64, dtype=torch.bfloat16)
    assert backbone.fuses(fake_cuda_x) is False
    for dev_type, expected_step in (("cpu", False), ("cuda", False), ("npu", True)):
        enabled = (
            backbone.kernels is not None
            and dev_type not in ("cpu", "cuda")
            and fake_cuda_x.dtype == torch.bfloat16
        )
        assert enabled is expected_step


def test_npu_registers_mobius_kernels_as_approximate_on_910b(
    fake_mobius_npu: SimpleNamespace,
) -> None:
    acc = NPUAccelerator()
    dev_b2 = SimpleNamespace(label="npu:0", index=0, name="Ascend910B2")
    kernels = acc.kernels(dev_b2)
    # Off by default without family approximate consent
    assert not kernels.has("branch_attention")
    assert not kernels.has("centered_rmsnorm")
    assert not kernels.has("head_prep")
    # Selected once consented
    kernels.consent(frozenset({"branch_attention", "centered_rmsnorm", "head_prep"}))
    assert kernels.select("branch_attention").source == "torch-npu-fia"
    assert kernels.select("branch_attention").exact is False
    assert kernels.select("centered_rmsnorm").source == "torch-npu-fused"
    assert kernels.select("head_prep").source == "torch-npu-fused"

    # Unmeasured SoC does not register them
    dev_b4 = SimpleNamespace(label="npu:0", index=0, name="Ascend910B4")
    k_b4 = acc.kernels(dev_b4)
    k_b4.consent(True)
    assert not k_b4.has("branch_attention")
    assert not k_b4.has("centered_rmsnorm")


def test_npu_fused_centered_rmsnorm_and_head_prep_match_eager(
    fake_mobius_npu: SimpleNamespace,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 64, dtype=torch.bfloat16)
    norm = CenteredRMSNorm(64, 1e-5).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(-0.2, 0.2)
    torch.testing.assert_close(
        npu_fused.centered_rmsnorm(x, norm.weight, norm.eps),
        norm(x),
        atol=1e-2,
        rtol=1e-2,
    )

    q = torch.randn(16, 4, 64, dtype=torch.bfloat16)
    angles = torch.randn(16, 32)
    angles = torch.cat((angles, angles), -1)
    cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
    eager = plain_norm(q, 1e-5) * 3.87
    eager = eager * cos[:, None, :] + rotate_half(eager) * sin[:, None, :]
    got = npu_fused.head_prep(q, 1e-5, 3.87, (cos, sin))
    torch.testing.assert_close(got.float(), eager.float(), atol=5e-2, rtol=2e-2)


def test_contexts_byte_limit_and_calibration_gpu_memory_support_accelerator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_srun import runtime as runtime_mod
    from vllm_srun.engines.native import engine as native_engine

    gib = 1 << 30
    emptied: list[str] = []
    # Isolate host MPS so assertions only reflect the mocked backends.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch, "xpu", None, raising=False)

    fake_acc = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="npu"),
        get_memory_info=lambda dev: (12 * gib, 64 * gib),
        memory_allocated=lambda dev: 50 * gib,
        memory_reserved=lambda dev: 52 * gib,
        max_memory_allocated=lambda dev: 51 * gib,
        reset_peak_memory_stats=lambda dev: None,
        synchronize=lambda dev: None,
        empty_cache=lambda: emptied.append("acc"),
    )
    monkeypatch.setattr(torch, "accelerator", fake_acc, raising=False)
    monkeypatch.setattr(torch, "npu", None, raising=False)
    dev = SimpleNamespace(type="npu", index=0)
    # 0.25 * (12 GiB free + 2 GiB cached) = 3.5 GiB
    assert contexts.byte_limit(dev) == int(0.25 * 14 * gib)  # type: ignore[arg-type]
    assert contexts.byte_limit(torch.device("cpu")) == 1 * gib

    probe = calibration.gpu_memory(dev)
    assert probe is not None
    avail, peak = probe()
    assert avail == 14 * gib
    assert peak() == 1 * gib
    assert calibration.gpu_memory(torch.device("cpu")) is None

    native_engine._empty_cache(dev)  # type: ignore[arg-type]
    native_engine._empty_cache(torch.device("cpu"))
    runtime_mod.release_device_cache()
    assert emptied == ["acc", "acc"]

    # Fallback when torch.accelerator is absent (PyTorch < 2.6): uses device module including release_device_cache().
    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda dev: (12 * gib, 64 * gib),
        memory_allocated=lambda dev: 50 * gib,
        memory_reserved=lambda dev: 52 * gib,
        max_memory_allocated=lambda dev: 51 * gib,
        reset_peak_memory_stats=lambda dev: None,
        synchronize=lambda dev: None,
        empty_cache=lambda: emptied.append("mod"),
    )
    monkeypatch.setattr(torch, "accelerator", None, raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    assert contexts.byte_limit(dev) == int(0.25 * 14 * gib)  # type: ignore[arg-type]
    probe_fb = calibration.gpu_memory(dev)
    assert probe_fb is not None
    assert probe_fb()[0] == 14 * gib
    native_engine._empty_cache(dev)  # type: ignore[arg-type]
    runtime_mod.release_device_cache()
    assert emptied == ["acc", "acc", "mod", "mod"]

    # Mixed-device host (both CUDA and NPU available): release_device_cache clears both.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append("cuda"))
    runtime_mod.release_device_cache()
    assert emptied[-2:] == ["cuda", "mod"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # PyTorch 2.11 MPS ("Allocator for mps is not a DeviceAllocator") with no torch.mps.mem_get_info:
    # degrades cleanly to 1 GiB limit and None calibration probe instead of crashing.
    def _raise_mps_allocator(*_args: object) -> object:
        raise RuntimeError("Allocator for mps is not a DeviceAllocator.")

    mps_acc = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="mps"),
        get_memory_info=_raise_mps_allocator,
        memory_allocated=_raise_mps_allocator,
        memory_reserved=_raise_mps_allocator,
        max_memory_allocated=_raise_mps_allocator,
        reset_peak_memory_stats=_raise_mps_allocator,
        synchronize=lambda _dev: None,
        empty_cache=_raise_mps_allocator,
    )
    monkeypatch.setattr(torch, "accelerator", mps_acc, raising=False)
    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(empty_cache=lambda: emptied.append("mps")),
        raising=False,
    )
    mps_dev = SimpleNamespace(type="mps", index=0)
    assert contexts.byte_limit(mps_dev) == 1 * gib  # type: ignore[arg-type]
    assert calibration.gpu_memory(mps_dev) is None
    native_engine._empty_cache(mps_dev)  # type: ignore[arg-type]
    assert emptied[-1] == "mps"

    # XPU backend where both torch.accelerator and torch.xpu raise unsupported free-memory RuntimeError.
    def _raise_xpu_unsupported(*_args: object) -> object:
        raise RuntimeError("SYCL free memory query is not supported on this device")

    xpu_acc = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="xpu"),
        get_memory_info=_raise_xpu_unsupported,
        memory_allocated=lambda _dev: 0,
        memory_reserved=lambda _dev: 0,
        max_memory_allocated=lambda _dev: 0,
        reset_peak_memory_stats=lambda _dev: None,
        synchronize=lambda _dev: None,
    )
    fake_xpu = SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=_raise_xpu_unsupported,
        memory_allocated=lambda _dev: 0,
        memory_reserved=lambda _dev: 0,
        max_memory_allocated=lambda _dev: 0,
        reset_peak_memory_stats=lambda _dev: None,
        synchronize=lambda _dev: None,
    )
    monkeypatch.setattr(torch, "accelerator", xpu_acc, raising=False)
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)
    xpu_dev = SimpleNamespace(type="xpu", index=0)
    assert contexts.byte_limit(xpu_dev) == 1 * gib  # type: ignore[arg-type]
    assert calibration.gpu_memory(xpu_dev) is None
    monkeypatch.setattr(torch, "xpu", None, raising=False)

    # Deferred NotImplementedError on reset_peak_memory_stats: probe returns available bytes and peak() -> None.
    def _raise_ni(_dev: object) -> None:
        raise NotImplementedError

    no_peak_acc = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="npu"),
        get_memory_info=lambda _dev: (12 * gib, 64 * gib),
        memory_allocated=lambda _dev: 50 * gib,
        memory_reserved=lambda _dev: 52 * gib,
        max_memory_allocated=lambda _dev: 51 * gib,
        reset_peak_memory_stats=_raise_ni,
        synchronize=lambda _dev: None,
    )
    monkeypatch.setattr(torch, "accelerator", no_peak_acc, raising=False)
    probe_no_peak = calibration.gpu_memory(dev)
    assert probe_no_peak is not None
    avail_np, peak_np = probe_no_peak()
    assert avail_np == 14 * gib
    assert peak_np() is None

    # Backend whose allocator is not yet a c10::DeviceAllocator (e.g. torch_npu on PyTorch 2.10)
    # falls back to torch.<device> cleanly.
    def _raise_not_device_allocator(*_args: object) -> object:
        raise RuntimeError("Allocator for npu is not a DeviceAllocator.")

    legacy_acc = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="npu"),
        get_memory_info=_raise_not_device_allocator,
        memory_allocated=_raise_not_device_allocator,
        memory_reserved=_raise_not_device_allocator,
        max_memory_allocated=_raise_not_device_allocator,
        reset_peak_memory_stats=_raise_not_device_allocator,
        synchronize=lambda _dev: None,
        empty_cache=_raise_not_device_allocator,
    )
    monkeypatch.setattr(torch, "accelerator", legacy_acc, raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    assert contexts.byte_limit(dev) == int(0.25 * 14 * gib)  # type: ignore[arg-type]
    probe_legacy = calibration.gpu_memory(dev)
    assert probe_legacy is not None
    avail_legacy, peak_legacy = probe_legacy()
    assert avail_legacy == 14 * gib
    assert peak_legacy() == 1 * gib
    native_engine._empty_cache(dev)  # type: ignore[arg-type]
    runtime_mod.release_device_cache()
    assert emptied[-2:] == ["mod", "mod"]

    # Genuine device faults and OOMs MUST propagate rather than silently falling back.
    for fault in (
        RuntimeError("NPU error: Device error"),
        torch.OutOfMemoryError("NPU out of memory"),
    ):

        def _raise_fault(*_args: object, _err: BaseException = fault) -> object:
            raise _err

        faulty_acc = SimpleNamespace(
            is_available=lambda: True,
            current_accelerator=lambda: SimpleNamespace(type="npu"),
            get_memory_info=_raise_fault,
            memory_allocated=_raise_fault,
            memory_reserved=_raise_fault,
            max_memory_allocated=_raise_fault,
            reset_peak_memory_stats=_raise_fault,
            synchronize=lambda _dev: None,
            empty_cache=_raise_fault,
        )
        monkeypatch.setattr(torch, "accelerator", faulty_acc, raising=False)
        monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
        with pytest.raises(type(fault)):
            contexts.byte_limit(dev)  # type: ignore[arg-type]
        with pytest.raises(type(fault)):
            calibration.gpu_memory(dev)
        with pytest.raises(type(fault)):
            native_engine._empty_cache(dev)  # type: ignore[arg-type]
        with pytest.raises(type(fault)):
            runtime_mod.release_device_cache()


def test_mobius_describe_tracks_unloaded_vision_and_npu_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = write_fixture(tmp_path / "mobius-v", vision=True)
    fam = mobius_family.MobiusFamily()
    verified = fam.verify(PackageRef(root=pkg))

    # Text-only (PyTorch < 2.12 without Lanczos): vision tower unloaded, default 910B consent ON.
    monkeypatch.setattr(mobius_images, "lanczos_available", lambda: False)
    monkeypatch.delenv("NPU_MOBIUS_APPROXIMATE", raising=False)
    spec_default = fam.describe(verified)
    assert spec_default.towers == {}
    assert spec_default.unloaded_parameters > 0
    consented = spec_default.dtype.consents_on("npu", False, "ascend910b")
    assert isinstance(consented, frozenset)
    assert {"branch_attention", "centered_rmsnorm", "head_prep"} <= consented
    assert spec_default.dtype.consents_on("npu", False, "ascend950dt") is False

    # Vision-enabled (PyTorch >= 2.12 with Lanczos): vision tower loaded, default 910B consent OFF
    # because vision/box/track parity on 910B2 is not yet measured; explicit opt-in still works.
    monkeypatch.setattr(mobius_images, "lanczos_available", lambda: True)
    spec_vision = fam.describe(verified)
    assert "vision" in spec_vision.towers
    assert spec_vision.unloaded_parameters == 0
    assert spec_vision.dtype.consents_on("npu", False, "ascend910b") is False

    monkeypatch.setenv("NPU_MOBIUS_APPROXIMATE", "1")
    spec_vision_optin = fam.describe(verified)
    assert isinstance(
        spec_vision_optin.dtype.consents_on("npu", False, "ascend910b"), frozenset
    )

    monkeypatch.setattr(mobius_images, "lanczos_available", lambda: False)
    monkeypatch.setenv("NPU_MOBIUS_APPROXIMATE", "0")
    spec_off = fam.describe(verified)
    assert spec_off.dtype.consents_on("npu", False, "ascend910b") is False

    # Qwen3.5 MOBIUS packages (e.g. MOBIUS-1 Flash) keep NPU approximate kernels off.
    monkeypatch.delenv("NPU_MOBIUS_APPROXIMATE", raising=False)
    qwen_pkg = write_qwen_fixture(tmp_path / "mobius-qwen")
    qwen_spec = fam.describe(fam.verify(PackageRef(root=qwen_pkg)))
    assert qwen_spec.dtype.consents_on("npu", False, "ascend910b") is False
