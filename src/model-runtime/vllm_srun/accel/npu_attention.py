"""The NPU's fused infer-attention op for the branched attention's segments.

``torch_npu.npu_fused_infer_attention_score`` (CANN ``FusedInferAttentionScore``)
on packed ``[T, H, D]`` (TND) inputs is the vendor kernel vLLM-Ascend's prefill
runs. Measured on Ascend910_9362 against the per-segment
``F.scaled_dot_product_attention`` path (``FlashAttentionScore``): 162.3 /
147.9 / 139.0 TFLOPS vs 108.7 / 92.7 / 85.1 at 16k / 32k / 64k (1.47-1.63x),
max |diff| 2e-3..4e-3 on BF16.

The record covers Ascend910_9362 (soc_version ``ascend910_93``) only, and the op
is approximate (a different accumulation than the SDPA path), so it stays off
by default: ``attention`` takes it only on that measured SoC and behind the
explicit ``VLLM_SRUN_FUSED_ATTN`` opt-in.

The op's fast path is the TND layout: the same op in BNSD runs at the SDPA
path's speed. TND also matches the branch layout already -- queries, keys and
values arrive as ``[T, H, D]`` contiguous and the output comes back in that
layout, so no transpose is needed around the call.

A causal segment uses ``sparse_mode=3`` (right-down causal: the diagonal is
aligned at the bottom-right, matching ``reference_attention``'s block contract)
with the op's compressed 2048x2048 causal mask; a non-causal segment uses
``sparse_mode=0`` without a mask. ``attention`` returns ``None`` off the NPU,
outside bf16/fp16, beyond the op's 256 head dim, without the op, or unless the
measured ``ascend910_93`` SoC and the ``VLLM_SRUN_FUSED_ATTN`` opt-in both
apply; the caller keeps ``F.scaled_dot_product_attention``.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from . import npu_soc

# The SoC the op was measured on, keyed by CANN soc_version: Ascend910_9362 is
# ascend910_93 (accel/npu_soc.py). The op is approximate (2e-3..4e-3 BF16 diff),
# so it never becomes a default kernel: attention needs this measured set and
# the deployment's opt-in.
MEASURED = frozenset({"ascend910_93"})
OPT_IN_ENV = "VLLM_SRUN_FUSED_ATTN"

# The compressed causal mask side the op takes with sparse_mode=3: beyond it
# the kernel applies the compressed pattern to the full sequence.
MASK_SIDE = 2048
# The measured CANN builds top out at head dim 256.
MAX_HEAD_DIM = 256
_INT_MAX = 2147483647

_MASKS: dict[torch.device, torch.Tensor] = {}


def _torch_npu() -> Any:
    """The ``torch_npu`` module once imported, else ``None`` (the npu_fused.py pattern)."""
    try:
        import torch_npu  # noqa: F401  (also registers torch.npu)
    except Exception:
        return None
    import sys

    return sys.modules.get("torch_npu")


def _op() -> Any:
    """The fused infer-attention op this install ships, else ``None``."""
    module = _torch_npu()
    if module is None:
        return None
    return getattr(module, "npu_fused_infer_attention_score", None)


def measured(soc: str | None) -> bool:
    """Whether the infer-attention op was measured on ``soc`` (the gate's whitelist)."""
    return soc in MEASURED


def opted_in() -> bool:
    """Whether the deployment asked for the approximate attention (``OPT_IN_ENV``)."""
    return os.environ.get(OPT_IN_ENV, "").strip().lower() not in ("", "0", "false")


def _device_soc(device: torch.device) -> str | None:
    """The CANN soc_version of ``device``, or ``None`` when unknown or unrecorded."""
    npu = getattr(torch, "npu", None)
    if npu is None:
        return None
    try:
        index = getattr(device, "index", None)
        if index is None:
            index = npu.current_device()
        properties = npu.get_device_properties(index)
    except Exception:
        return None
    return npu_soc.of(getattr(properties, "name", None))


def causal_mask(device: torch.device) -> torch.Tensor:
    """The 2048x2048 upper-triangular bool causal mask (True = masked), cached per device."""
    mask = _MASKS.get(device)
    if mask is None:
        mask = torch.triu(
            torch.ones((MASK_SIDE, MASK_SIDE), dtype=torch.bool, device=device),
            diagonal=1,
        )
        _MASKS[device] = mask
    return mask


def _fused_infer_attention(
    op: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    """One segment (``[T, H, D]`` inputs) through the op's TND layout."""
    query = query if query.is_contiguous() else query.contiguous()
    key = key if key.is_contiguous() else key.contiguous()
    value = value if value.is_contiguous() else value.contiguous()
    kwargs: dict[str, Any] = {
        "query": query,
        "key": key,
        "value": value,
        "input_layout": "TND",
        "actual_seq_lengths": [query.shape[0]],
        "actual_seq_lengths_kv": [key.shape[0]],
        "num_heads": query.shape[1],
        "num_key_value_heads": key.shape[1],
        "scale": scale,
    }
    if causal:
        kwargs.update(
            atten_mask=causal_mask(query.device),
            sparse_mode=3,
            pre_tokens=_INT_MAX,
            next_tokens=0,
        )
    else:
        kwargs.update(sparse_mode=0)
    output: torch.Tensor = op(**kwargs)[0]
    return output


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
    scale: float,
) -> torch.Tensor | None:
    """One segment through the fused infer-attention op, or ``None`` to keep SDPA.

    The op is approximate, so it is taken only on the measured SoC and with the
    deployment's ``VLLM_SRUN_FUSED_ATTN`` opt-in.
    """
    if query.device.type != "npu":
        return None
    if query.dtype not in (torch.bfloat16, torch.float16):
        return None
    if query.shape[-1] > MAX_HEAD_DIM:
        return None
    if not opted_in() or not measured(_device_soc(query.device)):
        return None
    op = _op()
    if op is None:
        return None
    return _fused_infer_attention(op, query, key, value, causal=causal, scale=scale)
