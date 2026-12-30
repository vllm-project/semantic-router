"""Fused torch_npu ops as NPU kernel-slot candidates.

The CUDA accelerator's precedent: the same fused-op family is bit-exact on one
device and not on another (``triton_gfx942`` is exact on ROCm, approximate on
CUDA), so exactness is a per-op, per-device measurement. On the Ascend 950DT
the fused rotate-half op reproduces the reference's compute-in-FP32-cast-back
rounding at fp32 and bf16 (measured, ``docs/records/npu-fused-ascend950dt.md``),
so it registers as an exact kernel there; other Ascend SoCs run the reference
kernels until measured, and the fused attention, RMSNorm and SwiGLU ops
measured inexact against their eager references and stay unregistered.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from .kernels import rotary_half_ref, sdpa_ref

# The wrappers below, and the torch_npu op each one needs.
WRAPPERS: dict[str, tuple[str, ...]] = {
    # wrapper name -> torch_npu ops it requires
    "rotary_half": ("npu_rotary_mul",),
}

# SoCs the exactness of these wrappers was measured on (the rocm.py precedent:
# exact only where measured). Keyed by the CANN soc_version
# (``accel/npu_soc.py``), the identifier the compiled ops are built for;
# ``soc_name`` is the label/reference key, not a gate.
MEASURED_EXACT = frozenset({"ascend950dt"})

# npu_rotary_mul's documented operating limits (its doc: B*N < 1000 rows*heads,
# D < 896 and even); beyond them the wrapper falls back to the reference.
MAX_ROTARY_ROWS_HEADS = 1000
MAX_ROTARY_HEAD_DIM = 896


# The fused attention candidate: measured inexact against the eager reference (a
# different accumulation order than ``F.scaled_dot_product_attention``'s math
# path), so it is an approximate kernel and never registers as exact. It is also
# the only way past the O(n^2) materialization that the eager path hits at long
# inputs, so a deployment that needs those lengths opts in explicitly.
APPROXIMATE_WRAPPERS: dict[str, tuple[str, ...]] = {
    # wrapper name -> torch_npu ops it requires
    "sdpa": ("npu_fusion_attention",),
}

# SoCs the approximate attention was measured on, keyed by the CANN soc_version
# like ``MEASURED_EXACT``. Empty until the package's ``npu`` golden answers are
# re-recorded on the fused path: the record lists the measured SoCs
# (``docs/records/npu-fused-attention-910b1.md``), and until then no SoC
# registers the slot, so ``FUSED_ATTN_ENV`` alone changes nothing.
MEASURED_APPROXIMATE: frozenset[str] = frozenset()

# SoCs where the Muse Glimmer approximate ops (``centered_rmsnorm``, ``head_prep``)
# were measured (Ascend 910B2, CANN 9.1.0, torch_npu 2.10.0.post7).
MEASURED_MOBIUS_APPROXIMATE = frozenset({"ascend910b"})

# Cached unit weights for weightless RMSNorm (``plain_norm`` / ``head_prep``).
_ONES_CACHE: dict[tuple[str, int | None, torch.dtype, int], torch.Tensor] = {}

# The opt-in beside the measured SoC (the ``npu_fla`` precedent): a record
# change alone does not turn it on for existing deployments.
FUSED_ATTN_ENV = "VLLM_SRUN_FUSED_ATTN"


def soc_name(name: str | None) -> str | None:
    """The family part of a device name, for labels and recorded keys ("Ascend950DT_9572" -> "Ascend950DT").

    Not a kernel gate: two names of one family can need different soc_versions
    (``accel/npu_soc.py``).
    """
    if not name:
        return None
    return name.split("_", 1)[0]


def opted_in() -> bool:
    """Whether the deployment asked for the approximate attention (``FUSED_ATTN_ENV``)."""
    return os.environ.get(FUSED_ATTN_ENV, "").strip().lower() not in ("", "0", "false")


def approximate_wrappers() -> dict[str, Any]:
    """The approximate wrappers whose torch_npu ops this install ships, by name."""
    module = _torch_npu()
    if module is None:
        return {}
    return {
        name: sdpa
        for name, ops in APPROXIMATE_WRAPPERS.items()
        if all(hasattr(module, op) for op in ops)
    }


def sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None,
    *,
    scale: float,
    is_causal: bool,
    enable_gqa: bool,
) -> torch.Tensor:
    """``npu_fusion_attention`` for the mask-free, non-causal shape the readout runs.

    The eager reference materializes ``[heads, queries, keys]``: at 32K that is an
    80 GiB ask and an out-of-memory answer, while this op keeps the scores on chip
    (1.12 GiB, ``docs/records/npu-fused-attention-910b1.md``). Only the shape the
    op was measured on is taken: a causal call or any real mask keeps the
    reference, and so does a missing op.
    """
    if attn_mask is not None and attn_mask.shape[-2] == 1 and bool(attn_mask.all()):
        # A key-broadcast mask that hides nothing is equivalent to no mask, and
        # passing it is exactly what takes the eager op off its fused path.
        attn_mask = None
    if is_causal or attn_mask is not None:
        return sdpa_ref(
            query,
            key,
            value,
            attn_mask,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    module = _torch_npu()
    if module is None:
        return sdpa_ref(
            query,
            key,
            value,
            attn_mask,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    keys, values = key, value
    if enable_gqa and key.shape[1] != query.shape[1]:
        groups = query.shape[1] // key.shape[1]
        keys = key.repeat_interleave(groups, dim=1)
        values = value.repeat_interleave(groups, dim=1)
    out = module.npu_fusion_attention(
        query.contiguous(),
        keys.contiguous(),
        values.contiguous(),
        query.shape[1],
        "BNSD",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        scale=scale,
        keep_prob=1.0,
        pre_tockens=2147483647,
        next_tockens=2147483647,
        inner_precise=1,
        sparse_mode=0,
    )
    return out[0] if isinstance(out, (tuple, list)) else out


def _torch_npu() -> Any:
    """The ``torch_npu`` module once imported, else ``None`` (the npu.py pattern)."""
    try:
        import torch_npu  # noqa: F401  (also registers torch.npu)
    except Exception:
        return None
    import sys

    return sys.modules.get("torch_npu")


def available_wrappers() -> dict[str, Any]:
    """The wrappers whose torch_npu ops this install ships, by wrapper name."""
    module = _torch_npu()
    if module is None:
        return {}
    return {
        name: rotary_half
        for name, ops in WRAPPERS.items()
        if all(hasattr(module, op) for op in ops)
    }


def rotary_half(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fused rotate-half op on FP32 inputs, cast back: the reference's rounding.

    ``npu_rotary_mul``'s half mode computes ``r1 * input + r2 * cat((-x2, x1))``,
    the same algebra as ``kernels.rotary_half_ref``. The reference computes in
    FP32 and casts back, and so does this wrapper -- the op's own BF16 path
    rounds differently (measured on Ascend 950DT: one ulp off), so the FP32
    routing is what makes the slot bit-exact on every dtype.

    Beyond the op's documented limits (B*N < 1000 rows*heads, D < 896 and even)
    the wrapper falls back to the reference, so the slot's exact contract holds
    wherever the shapes land.
    """
    d = query.shape[-1]
    rows_heads = query.shape[0] * query.shape[1]
    if rows_heads >= MAX_ROTARY_ROWS_HEADS or d >= MAX_ROTARY_HEAD_DIM or d % 2:
        return rotary_half_ref(query, key, cos, sin)
    module = _torch_npu()
    cos, sin = cos.float().unsqueeze(1), sin.float().unsqueeze(1)  # [1, 1, S, D]
    dtype = query.dtype
    q = module.npu_rotary_mul(query.float(), cos, sin, rotary_mode="half").to(dtype)
    k = module.npu_rotary_mul(key.float(), cos, sin, rotary_mode="half").to(dtype)
    return q, k


def _ones(device: torch.device, dtype: torch.dtype, dim: int) -> torch.Tensor:
    key = (device.type, device.index, dtype, dim)
    ones = _ONES_CACHE.get(key)
    if ones is None:
        ones = torch.ones((dim,), dtype=dtype, device=device)
        _ONES_CACHE[key] = ones
    return ones


def centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``MuseGlimmerTextCenteredRMSNorm`` via ``torch_npu.npu_gemma_rms_norm`` (approximate).

    Computes ``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` inside CANN's fused
    Gemma RMSNorm kernel in BF16 (4.4x faster than eager on Ascend 910B2,
    ~3e-6 fraction of elements off by 1 BF16 ULP). Falls back to eager on
    non-BF16 inputs or installs without the op.
    """
    module = _torch_npu()
    if (
        module is None
        or not hasattr(module, "npu_gemma_rms_norm")
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (out * (1.0 + weight.float())).type_as(x)
    out = module.npu_gemma_rms_norm(x, weight, eps)
    result: torch.Tensor = out[0] if isinstance(out, (tuple, list)) else out
    return result


def head_prep(
    x: torch.Tensor,
    eps: float,
    scale: float | None,
    rotary: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """Muse Glimmer Q/K preparation (``plain_norm``, optional scale, optional RoPE) on Ascend NPU.

    Uses ``torch_npu.npu_rms_norm`` with unit weights (bit-exact against
    ``plain_norm`` on Ascend 910B2) and ``torch_npu.npu_rotary_mul`` in half
    mode (approximate: computes rotary products in FP32 vs eager BF16).
    """
    module = _torch_npu()
    if (
        module is None
        or not hasattr(module, "npu_rms_norm")
        or x.dtype != torch.bfloat16
    ):
        xf = x.float()
        out = (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)).type_as(x)
    else:
        res = module.npu_rms_norm(x, _ones(x.device, x.dtype, x.shape[-1]), eps)
        out = res[0] if isinstance(res, (tuple, list)) else res
    if scale is not None:
        out = out * scale
    if rotary is not None:
        cos, sin = rotary
        d = out.shape[-1]
        if (
            module is not None
            and hasattr(module, "npu_rotary_mul")
            and out.ndim == 3
            and out.shape[1] < MAX_ROTARY_ROWS_HEADS
            and d < MAX_ROTARY_HEAD_DIM
            and d % 2 == 0
        ):
            out = module.npu_rotary_mul(
                out.unsqueeze(0),
                cos[None, :, None, :],
                sin[None, :, None, :],
                rotary_mode="half",
            )[0]
        else:
            half = d // 2
            rotated = torch.cat((-out[..., half:], out[..., :half]), dim=-1)
            out = out * cos[:, None, :] + rotated * sin[:, None, :]
    return out


def mobius_approximate_wrappers() -> dict[str, Any]:
    """The Muse Glimmer approximate wrappers whose torch_npu ops this install ships."""
    module = _torch_npu()
    if module is None:
        return {}
    out: dict[str, Any] = {}
    if hasattr(module, "npu_gemma_rms_norm"):
        out["centered_rmsnorm"] = centered_rmsnorm
    if hasattr(module, "npu_rms_norm"):
        out["head_prep"] = head_prep
    return out
