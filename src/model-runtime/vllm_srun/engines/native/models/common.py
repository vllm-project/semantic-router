"""Building blocks shared by the native Qwen backbones.

Each block reproduces the operation order of the Transformers 5.17 modules
the released packages were scored with, so the CPU path is bit-identical to
them. Parameter names match the Transformers checkpoints.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from ....accel.kernels import KernelSet, rms_norm_ref
from ..quantized import project
from .branch import Branches, StaticBranches, branch_attention, is_branches
from .packed import Packed, is_packed, packed_attention
from .tree import Tree, is_tree, tree_attention

PADDING_MASK_RANK = 2
# Transformers passes enable_gqa to SDPA only up to this head size.
SDPA_GQA_MAX_HEAD_DIM = 256


class AllKeys:
    """A noncausal mask of unpadded rows: every query attends to every key, so SDPA runs with no mask."""


ALL_KEYS = AllKeys()


class RMSNorm(nn.Module):
    """``weight * normalize(x)`` (Qwen3)."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.normalize: Callable[[torch.Tensor, float], torch.Tensor | None] = (
            rms_norm_ref
        )
        self.normalize_weighted: (
            Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor | None] | None
        ) = None
        self.add_normalize: (
            Callable[
                [torch.Tensor, torch.Tensor, torch.Tensor, float],
                tuple[torch.Tensor, torch.Tensor] | None,
            ]
            | None
        ) = None
        self.gate_swiglu: Callable[[torch.Tensor], torch.Tensor | None] | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.normalize_weighted is not None:
            gamma = self.weight.to(hidden_states.dtype)
            out = self.normalize_weighted(hidden_states, gamma, self.variance_epsilon)
            if out is not None:
                return out
        input_dtype = hidden_states.dtype
        normalized = self.normalize(hidden_states, self.variance_epsilon)
        if normalized is None:
            normalized = rms_norm_ref(hidden_states, self.variance_epsilon)
        return self.weight * normalized.to(input_dtype)


class ZeroCenteredRMSNorm(nn.Module):
    """``normalize(x) * (1 + weight)`` computed in FP32 (Qwen3.5)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        self.normalize: Callable[[torch.Tensor, float], torch.Tensor | None] = (
            rms_norm_ref
        )
        self.normalize_weighted: (
            Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor | None] | None
        ) = None
        self.add_normalize: (
            Callable[
                [torch.Tensor, torch.Tensor, torch.Tensor, float],
                tuple[torch.Tensor, torch.Tensor] | None,
            ]
            | None
        ) = None
        self.gate_swiglu: Callable[[torch.Tensor], torch.Tensor | None] | None = None

    def _gamma(self, dtype: torch.dtype) -> torch.Tensor:
        return (1.0 + self.weight.float()).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_weighted is not None:
            out = self.normalize_weighted(x, self._gamma(x.dtype), self.eps)
            if out is not None:
                return out
        output = self.normalize(x, self.eps)
        if output is None:
            output = rms_norm_ref(x, self.eps)
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def add(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``residual + x`` and its norm: fused when the accelerator binds ``add_normalize``."""
        if self.add_normalize is not None:
            fused = self.add_normalize(residual, x, self._gamma(x.dtype), self.eps)
            if fused is not None:
                return fused
        summed = residual + x
        return summed, self.forward(summed)


class GatedRMSNorm(nn.Module):
    """Normalize, scale, then gate with SiLU(gate) (Qwen3.5 gated delta output)."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.normalize: Callable[[torch.Tensor, float], torch.Tensor | None] = (
            rms_norm_ref
        )
        self.normalize_weighted: (
            Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor | None] | None
        ) = None
        self.add_normalize: (
            Callable[
                [torch.Tensor, torch.Tensor, torch.Tensor, float],
                tuple[torch.Tensor, torch.Tensor] | None,
            ]
            | None
        ) = None
        self.gate_swiglu: Callable[[torch.Tensor], torch.Tensor | None] | None = None

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        weighted = None
        if self.normalize_weighted is not None:
            gamma = self.weight.to(hidden_states.dtype)
            weighted = self.normalize_weighted(
                hidden_states, gamma, self.variance_epsilon
            )
        if weighted is not None:
            if (
                self.gate_swiglu is not None
                and gate.dtype == weighted.dtype
                and gate.shape == weighted.shape
            ):
                fused = self.gate_swiglu(torch.cat([gate, weighted], dim=-1))
                if fused is not None:
                    return fused
            hidden_states = weighted
        else:
            normalized = self.normalize(hidden_states, self.variance_epsilon)
            if normalized is None:
                normalized = rms_norm_ref(hidden_states, self.variance_epsilon)
            hidden_states = self.weight * normalized.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


RMS_NORMS = (RMSNorm, ZeroCenteredRMSNorm, GatedRMSNorm)


class GatedMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.gate_up_proj: nn.Linear | None = None
        self.swiglu: Callable[[torch.Tensor], torch.Tensor | None] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is not None and self.swiglu is not None:
            packed = self.gate_up_proj(x)
            activated = self.swiglu(packed)
            if activated is None:
                gate, up = packed.split(packed.shape[-1] // 2, dim=-1)
                activated = F.silu(gate) * up
        else:
            gate, up = project(x, self.gate_proj, self.up_proj)
            activated = F.silu(gate) * up
        out: torch.Tensor = self.down_proj(activated)
        return out


def fuse_swiglu(
    mlp: GatedMLP, swiglu: Callable[[torch.Tensor], torch.Tensor | None]
) -> bool:
    """Pack ``gate_proj`` and ``up_proj`` into one linear and bind the fused SwiGLU op.

    Only plain BF16/FP16 ``nn.Linear`` pairs are merged: a quantized layer or a
    LoRA-wrapped ``GatedLinear`` keeps its own path. The original projections stay
    in place (state_dict and adapters keep their names); the merged weight is a
    load-time copy. Returns whether the module was fused.
    """
    if mlp.gate_up_proj is not None:
        return False
    gate, up = mlp.gate_proj, mlp.up_proj
    if type(gate) is not nn.Linear or type(up) is not nn.Linear:
        return False
    if gate.bias is not None or up.bias is not None:
        return False
    if gate.weight.dtype not in (torch.bfloat16, torch.float16):
        return False
    if (
        gate.weight.dtype != up.weight.dtype
        or gate.weight.device != up.weight.device
        or gate.in_features != up.in_features
    ):
        return False
    merged = nn.Linear(
        gate.in_features,
        gate.out_features + up.out_features,
        bias=False,
        device=gate.weight.device,
        dtype=gate.weight.dtype,
    )
    with torch.no_grad():
        merged.weight.copy_(torch.cat([gate.weight, up.weight], dim=0))
    mlp.gate_up_proj = merged
    mlp.swiglu = swiglu
    # The merged weight holds the same parameters as the two originals; drop them
    # so the loaded parameter count (and memory) stays the base package's.
    del mlp.gate_proj
    del mlp.up_proj
    return True


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full rotary embedding over the head dimension (Qwen3)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def apply_partial_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary embedding over the first ``cos.shape[-1]`` channels (Qwen3.5)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def causal_mask(
    attention_mask: torch.Tensor | None, length: int
) -> torch.Tensor | None:
    """The SDPA mask: None when no row is padded (then SDPA runs ``is_causal``), else causal AND padding.

    Rows are right-padded, so a padded batch always needs the explicit boolean mask.
    """
    if attention_mask is None:
        return None
    padding = attention_mask.to(dtype=torch.bool)
    if padding.sum() == padding.numel():
        return None
    device = padding.device
    batch = torch.arange(padding.shape[0], device=device)[:, None, None, None]
    q_index = torch.arange(length, device=device)[None, None, :, None]
    kv_index = torch.arange(length, device=device)[None, None, None, :]
    mask = q_index.new_ones((), dtype=torch.bool)
    mask = mask & (kv_index <= q_index)
    mask = mask & padding[batch, kv_index]
    return mask.expand(padding.shape[0], -1, length, length)


def recurrent_mask(
    attention_mask: torch.Tensor | None, length: int
) -> torch.Tensor | None:
    """The 2D padding mask the gated-delta layers multiply into their inputs, or None when unpadded."""
    if (
        attention_mask is None
        or attention_mask.ndim != PADDING_MASK_RANK
        or length == 1
    ):
        return None
    if torch.all(attention_mask == 1):
        return None
    return attention_mask[:, -length:].contiguous()


def attention(
    kernels: KernelSet,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | Tree | Branches | StaticBranches | Packed | AllKeys | None,
    *,
    groups: int,
    scaling: float,
) -> torch.Tensor:
    """SDPA as Transformers dispatches it: GQA in-kernel only without a mask; returns [B, T, H, D].

    No mask is causal; ``ALL_KEYS`` runs SDPA without a mask and not causal.

    A shared-context ``Tree`` as the mask runs the tree attention instead, and
    state-once ``Branches`` the branched attention, a ``Packed`` layout one
    variable-length attention over its rows.
    """
    if is_tree(mask):
        return tree_attention(query, key, value, mask, groups=groups, scaling=scaling)
    if is_branches(mask):
        return branch_attention(
            query,
            key,
            value,
            mask,
            groups=groups,
            scaling=scaling,
            allow_approximate=kernels.allows("sdpa"),
        )
    if is_packed(mask):
        return packed_attention(
            kernels, query, key, value, mask, groups=groups, scaling=scaling
        )
    causal = mask is None
    if mask is ALL_KEYS:
        mask = None
    enable_gqa = False
    if groups > 1:
        if mask is None and key.shape[-1] == value.shape[-1] <= SDPA_GQA_MAX_HEAD_DIM:
            enable_gqa = True
        else:
            key = repeat_kv(key, groups)
            value = repeat_kv(value, groups)
    is_causal = causal and query.shape[2] > 1
    output: torch.Tensor = kernels("sdpa")(
        query,
        key,
        value,
        mask,
        scale=scaling,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )
    return output.transpose(1, 2).contiguous()
