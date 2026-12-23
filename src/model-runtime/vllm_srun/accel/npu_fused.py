"""Fused torch_npu ops as NPU kernel-slot candidates.

The CUDA accelerator's precedent: the same fused-op family is bit-exact on one
device and not on another (``triton_gfx942`` is exact on ROCm, approximate on
CUDA), so exactness is a per-op, per-device measurement. On the Ascend 950DT
the fused rotate-half op reproduces the reference's compute-in-FP32-cast-back
rounding at fp32 and bf16 (measured, ``docs/records/npu-fused-ascend950dt.md``),
so it registers as an exact kernel there. The fused RMSNorm op rounds its
output once where the reference normalizes in FP32 and casts after, so its slot
registers approximate only, on the SoCs measured for it, behind an explicit
opt-in (the fla-npu chunk's precedent, ``accel/npu_fla.py``).

Other Ascend SoCs run the reference kernels until measured, and a torch_npu
without the op keeps the reference in every slot.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from .kernels import rms_norm_ref, rotary_half_ref, sdpa_ref

# The wrappers below, and the torch_npu op each one needs.
WRAPPERS: dict[str, tuple[str, ...]] = {
    # wrapper name -> torch_npu ops it requires
    "rotary_half": ("npu_rotary_mul",),
    "rms_norm": ("npu_rms_norm",),
    "rms_norm_weighted": ("npu_rms_norm",),
    "add_rms_norm": ("npu_add_rms_norm_cast",),
    "swiglu": ("npu_swiglu",),
}

# SoCs the exactness of these wrappers was measured on (the rocm.py precedent:
# exact only where measured). Keyed by the CANN soc_version
# (``accel/npu_soc.py``), the identifier the compiled ops are built for;
# ``soc_name`` is the label/reference key, not a gate.
MEASURED_EXACT = frozenset({"ascend950dt"})

# The slots that measured approximate against their eager references, and the
# SoCs they were measured on. They register only behind ``NPU_FUSED_APPROXIMATE``
# on top of the family's ``DtypePolicy.approximate_kernels`` consent, because
# they change answers (the engine-argument rule of the model runtime's
# AGENTS.md).
APPROXIMATE_SLOTS = frozenset(
    {"rms_norm", "rms_norm_weighted", "add_rms_norm", "swiglu"}
)
MEASURED_APPROXIMATE_SLOTS = frozenset({"ascend910_93"})
_OPT_IN = "NPU_FUSED_APPROXIMATE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# npu_rms_norm reads a row in aligned blocks; widths off the multiple fall back.
RMS_NORM_ALIGN = 16
# npu_rotary_mul's documented operating limits (its doc: B*N < 1000 rows*heads,
# D < 896 and even); beyond them the wrapper falls back to the reference.
MAX_ROTARY_ROWS_HEADS = 1000
MAX_ROTARY_HEAD_DIM = 896

_ONES: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}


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


def _wrappers() -> dict[str, Any]:
    return {
        "rotary_half": rotary_half,
        "rms_norm": rms_norm,
        "rms_norm_weighted": rms_norm_weighted,
        "add_rms_norm": add_rms_norm,
        "swiglu": swiglu,
    }


def available_wrappers() -> dict[str, Any]:
    """The wrappers whose torch_npu ops this install ships, by wrapper name."""
    module = _torch_npu()
    if module is None:
        return {}
    wrappers = _wrappers()
    return {
        name: wrappers[name]
        for name, ops in WRAPPERS.items()
        if all(hasattr(module, op) for op in ops)
    }


def fused_approximate_opted_in() -> bool:
    """Whether the measured-approximate fused slots are explicitly opted in (off by default)."""
    return os.environ.get(_OPT_IN, "").strip().lower() in _TRUTHY


def approximate(soc: str | None) -> dict[str, Any]:
    """The fused wrappers to register approximate on ``soc``: measured there and opted in."""
    if (
        soc is None
        or soc not in MEASURED_APPROXIMATE_SLOTS
        or not fused_approximate_opted_in()
    ):
        return {}
    return {
        name: fn
        for name, fn in available_wrappers().items()
        if name in APPROXIMATE_SLOTS
    }


def _ones_gamma(x: torch.Tensor) -> torch.Tensor:
    """A cached all-ones gamma of ``x``'s row width: the slot normalizes, the module scales."""
    key = (str(x.device), x.dtype, x.shape[-1])
    gamma = _ONES.get(key)
    if gamma is None:
        gamma = _ONES[key] = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
    return gamma


def _usable(module: Any, x: torch.Tensor) -> bool:
    """Whether the fused RMSNorm op can run on ``x`` here (device, dtype, row width)."""
    return (
        module is not None
        and x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] % RMS_NORM_ALIGN == 0
    )


def _fused_rms_norm(module: Any, x: torch.Tensor, eps: float) -> torch.Tensor:
    """The op call alone: the normalized value in ``x``'s dtype (its second output is the rstd)."""
    return module.npu_rms_norm(x, _ones_gamma(x), eps)[0]


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """The fused RMSNorm op: ``x * rsqrt(mean(x ** 2) + eps)`` in ``x``'s dtype.

    The slot's contract (``kernels.rms_norm_ref``) is the normalized value; the
    modules multiply their weight afterwards, so the gamma passed is ones.
    ``npu_rms_norm`` rounds once to ``x``'s dtype where the reference keeps FP32
    until the module's cast, so the slot registers approximate, not exact.
    Off the NPU, on other dtypes, or off the op's row alignment the reference runs.
    A strided view (a slice of a packed projection, such as q's half of the
    query/gate split) is made contiguous once, cheaper than the reference chain.
    """
    module = _torch_npu()
    if not _usable(module, x):
        return rms_norm_ref(x, eps)
    if not x.is_contiguous():
        x = x.contiguous()
    return _fused_rms_norm(module, x, eps)


def _usable_gamma(module: Any, x: torch.Tensor, gamma: torch.Tensor | None) -> bool:
    """Whether ``gamma`` can be passed with ``x`` to the fused RMSNorm op."""
    return (
        _usable(module, x)
        and gamma is not None
        and gamma.device == x.device
        and gamma.numel() == x.shape[-1]
    )


def _gamma_for(gamma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``gamma`` in ``x``'s dtype, contiguous: the op requires matching dtypes."""
    gamma = gamma.reshape(-1)
    if gamma.dtype != x.dtype:
        gamma = gamma.to(x.dtype)
    if not gamma.is_contiguous():
        gamma = gamma.contiguous()
    return gamma


def rms_norm_weighted(
    x: torch.Tensor, gamma: torch.Tensor, eps: float
) -> torch.Tensor | None:
    """The fused RMSNorm op with the module's weight folded into its gamma.

    Returns ``None`` when the op cannot run on this input, so the module keeps
    its original ``normalize`` then weight-multiply path (bit-exact reference).
    The op rounds once to ``x``'s dtype after applying gamma, where the reference
    keeps FP32 until the module's cast, so the slot registers approximate.
    """
    module = _torch_npu()
    if not _usable_gamma(module, x, gamma):
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    return module.npu_rms_norm(x, _gamma_for(gamma, x), eps)[0]


def add_rms_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Residual add plus RMSNorm (and gamma) in one op: ``(residual + x, normed)``.

    ``npu_add_rms_norm_cast`` returns ``(y1_fp32, y2_bf16, rstd, sum)``; this
    wrapper returns ``(sum, y2)``. ``None`` when the op cannot run on these
    inputs (shape/dtype/device mismatch), so the caller adds and normalizes the
    original way.
    """
    module = _torch_npu()
    if (
        not _usable_gamma(module, residual, gamma)
        or x.shape != residual.shape
        or x.dtype != residual.dtype
        or x.device != residual.device
    ):
        return None
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    _y1, y2, _rstd, summed = module.npu_add_rms_norm_cast(
        residual, x, _gamma_for(gamma, residual), eps
    )
    return summed, y2


def swiglu(x: torch.Tensor) -> torch.Tensor | None:
    """The fused SwiGLU op over a packed ``[..., 2*I]`` tensor: ``swish(A) * B``.

    ``None`` when the op cannot run on this input (device/dtype/alignment), so
    the module keeps its eager ``silu(gate) * up`` path.
    """
    module = _torch_npu()
    if not _usable(module, x) or x.shape[-1] % 2:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    return module.npu_swiglu(x, dim=-1)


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
