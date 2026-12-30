"""Ascend NPU MOBIUS-1 / Muse Glimmer support: unit-tested without torch_npu or hardware."""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_srun.accel import npu_branch_attention, npu_fused
from vllm_srun.accel.npu import NPUAccelerator
from vllm_srun.engines.native import contexts
from vllm_srun.engines.native.models.branch import CAUSAL, PREFIX_BIDIR, Branches
from vllm_srun.engines.native.models.muse_glimmer import (
    Attention,
    CenteredRMSNorm,
    SegmentAttention,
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
    "hidden_size": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 32,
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
    seg = SegmentAttention(branches)
    fia = npu_branch_attention.NpuBranchAttention(branches, WINDOW)
    gen = torch.Generator().manual_seed(0)
    q = _unit(branches.total, CONFIG["num_attention_heads"], gen) * 3.87
    k = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    v = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)
        expected = seg(attn, q.float(), k.float(), v.float())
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
    gen = torch.Generator().manual_seed(1)
    q = _unit(branches.total, CONFIG["num_attention_heads"], gen) * 3.87
    k = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    v = _unit(branches.kept + branches.total, CONFIG["num_key_value_heads"], gen)
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)
        whole = fia(attn, q, k, v)[read]
        pruned = fia(attn, q[read], k, v, last=True)
        torch.testing.assert_close(pruned.float(), whole.float(), atol=2e-2, rtol=2e-2)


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

    q = torch.randn(16, 4, 32, dtype=torch.bfloat16)
    angles = torch.randn(16, 16)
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
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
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

    # Fallback when torch.accelerator is absent (PyTorch < 2.10): uses device module without hardcoding.
    fake_npu = SimpleNamespace(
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
    assert emptied == ["acc", "acc", "mod"]

    # Backend whose torch.accelerator.get_memory_info raises NotImplementedError and
    # whose torch.<device> lacks mem_get_info degrades cleanly to default limit / None probe.
    def _raise_ni(_dev: object) -> tuple[int, int]:
        raise NotImplementedError

    unsupported_acc = SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: SimpleNamespace(type="xdev"),
        get_memory_info=_raise_ni,
        memory_allocated=lambda _dev: 0,
        memory_reserved=lambda _dev: 0,
        max_memory_allocated=lambda _dev: 0,
        reset_peak_memory_stats=lambda _dev: None,
        synchronize=lambda _dev: None,
    )
    monkeypatch.setattr(torch, "accelerator", unsupported_acc, raising=False)
    monkeypatch.setattr(
        torch,
        "xdev",
        SimpleNamespace(empty_cache=lambda: emptied.append("xdev")),
        raising=False,
    )
    xdev = SimpleNamespace(type="xdev", index=0)
    assert contexts.byte_limit(xdev) == 1 * gib  # type: ignore[arg-type]
    assert calibration.gpu_memory(xdev) is None
    runtime_mod.release_device_cache()
    assert emptied == ["acc", "acc", "mod", "xdev"]

    # Backend whose allocator is not yet a c10::DeviceAllocator (e.g. torch_npu on PyTorch 2.10)
    # raises RuntimeError in torch.accelerator memory/cache hooks and falls back to torch.<device>.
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
    assert emptied == ["acc", "acc", "mod", "xdev", "mod", "mod"]


def test_mobius_describe_tracks_unloaded_vision_and_npu_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = write_fixture(tmp_path / "mobius-v", vision=True)
    fam = mobius_family.MobiusFamily()
    verified = fam.verify(PackageRef(root=pkg))

    monkeypatch.setattr(mobius_images, "lanczos_available", lambda: False)
    monkeypatch.delenv("NPU_MOBIUS_APPROXIMATE", raising=False)
    spec_default = fam.describe(verified)
    assert spec_default.towers == {}
    assert spec_default.unloaded_parameters > 0
    consented = spec_default.dtype.consents_on("npu", False, "ascend910b")
    assert isinstance(consented, frozenset)
    assert {"branch_attention", "centered_rmsnorm", "head_prep"} <= consented
    assert spec_default.dtype.consents_on("npu", False, "ascend950dt") is False

    monkeypatch.setenv("NPU_MOBIUS_APPROXIMATE", "0")
    spec_off = fam.describe(verified)
    assert spec_off.dtype.consents_on("npu", False, "ascend910b") is False

    # Qwen3.5 MOBIUS packages (e.g. MOBIUS-1 Flash) keep NPU approximate kernels off.
    monkeypatch.delenv("NPU_MOBIUS_APPROXIMATE", raising=False)
    qwen_pkg = write_qwen_fixture(tmp_path / "mobius-qwen")
    qwen_spec = fam.describe(fam.verify(PackageRef(root=qwen_pkg)))
    assert qwen_spec.dtype.consents_on("npu", False, "ascend910b") is False
