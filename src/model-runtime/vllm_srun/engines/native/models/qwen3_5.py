"""Qwen3.5 hybrid text backbone: Gated DeltaNet layers interleaved with gated full attention.

Decision-2.0 Eos, Sol, Nox and Lux are full checkpoints of this backbone;
Vega-27B is a LoRA over the Qwen3.8-27B text model with the same layout.
Decision 3.0 configs set ``attention_mode: noncausal_full_attention``: the
full-attention layers then see the whole (left-padded) prompt while the Gated
DeltaNet layers stay causal, and image prompts take the multimodal rotary
positions of ``rope_index``. A state-once config (``attention_mode``
``prefix_bidir``, ``prefix_causal`` or ``causal`` with a state block per
row) never lets a state token see a question: its requests run branched
(``forward_branches``, ``branch.py``), and ``forward_rows`` runs each row alone
under the same mask. A config with ``recurrence`` runs blocks of layers more
than once (``recurrence.py``), in both.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable
from typing import Any, TypeVar, cast

import torch
import torch.nn.functional as F
from torch import nn

from ....accel.kernels import (
    KernelSet,
    causal_conv1d_update_ref,
    recurrent_gated_delta_rule_ref,
)
from ....recurrence import Recurrence
from ....scheduler import yielding
from ....split import Split
from ..encoder import is_stream_capturing
from ..quantized import project
from .branch import (
    LAYOUTS,
    Branches,
    StaticBranches,
    branch_gated_delta,
    is_branches,
    is_static,
    question_attention,
    question_gated_delta,
    state_once_mask,
)
from .common import (
    ALL_KEYS,
    AllKeys,
    GatedMLP,
    GatedRMSNorm,
    ZeroCenteredRMSNorm,
    apply_partial_rotary,
    attention,
    causal_mask,
    recurrent_mask,
)
from .forest import Forest, ForestShape, forest_attention, forest_gated_delta
from .packed import Packed, is_packed, packed_gated_delta
from .recurrence import Memory, Record, damped
from .segments import Keeper, Kept, Level, Pass, StaticKeeper, Store
from .tree import Tree, is_tree, tree_gated_delta

MODEL_TYPE = "qwen3_5_text"

_V = TypeVar("_V")


class GatedDeltaNet(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        hidden = config["hidden_size"]
        self.num_v_heads = config["linear_num_value_heads"]
        self.num_k_heads = config["linear_num_key_heads"]
        self.head_k_dim = config["linear_key_head_dim"]
        self.head_v_dim = config["linear_value_head_dim"]
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config["linear_conv_kernel_dim"]
        self.activation = config.get("hidden_act", "silu")
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = GatedRMSNorm(self.head_v_dim, config["rms_norm_eps"])
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)
        self.in_proj_qkv = nn.Linear(
            hidden, self.key_dim * 2 + self.value_dim, bias=False
        )
        self.in_proj_z = nn.Linear(hidden, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden, self.num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | Tree | Branches | StaticBranches | Packed | None,
        kernels: KernelSet,
    ) -> torch.Tensor:
        if is_tree(mask):
            return tree_gated_delta(self, hidden_states, mask, kernels)
        if is_branches(mask):
            return branch_gated_delta(self, hidden_states, mask, kernels)
        if is_packed(mask):
            return packed_gated_delta(self, hidden_states, mask, kernels)
        if mask is not None:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * mask[:, :, None]).to(dtype)
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(
            batch_size, seq_len, -1, self.head_v_dim
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        mixed_qkv = kernels("causal_conv1d")(
            mixed_qkv,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            activation=self.activation,
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        core, _ = kernels("chunk_gated_delta_rule")(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        core = core.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core = self.norm(core, z)
        core = core.reshape(batch_size, seq_len, -1)
        out: torch.Tensor = self.out_proj(core)
        return out

    def forward_cached(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None,
        kernels: KernelSet,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """``forward`` plus the conv and recurrent state a later token continues from.

        ``past`` is that state. A first call (``past`` None) runs the chunked rule and keeps the
        last ``conv_kernel_size`` pre-convolution frames, left-padded with zeros when the prompt
        is shorter. A later call is one token: ``causal_conv1d_update`` and the recurrent rule.
        """
        if mask is not None:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * mask[:, :, None]).to(dtype)
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(
            batch_size, seq_len, -1, self.head_v_dim
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        if past is None:
            conv_state = conv_cache(mixed_qkv, self.conv_kernel_size)
            mixed_qkv = kernels("causal_conv1d")(
                mixed_qkv,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
            )
        else:
            mixed_qkv, conv_state = causal_conv1d_update_ref(
                mixed_qkv,
                past[0],
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        if past is None:
            core, recurrent = kernels("chunk_gated_delta_rule")(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core, recurrent = recurrent_gated_delta_rule_ref(
                query,
                key,
                value,
                g,
                beta,
                initial_state=past[1],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        if recurrent is None:
            raise RuntimeError("a cached gated-delta step produced no recurrent state")
        core = core.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core = self.norm(core, z)
        core = core.reshape(batch_size, seq_len, -1)
        out: torch.Tensor = self.out_proj(core)
        return out, (conv_state, recurrent)


def conv_cache(mixed_qkv: torch.Tensor, kernel: int) -> torch.Tensor:
    """The last ``kernel`` frames before the convolution, left-padded with zeros if shorter."""
    if mixed_qkv.shape[-1] >= kernel:
        return mixed_qkv[:, :, -kernel:].contiguous()
    return F.pad(mixed_qkv, (kernel - mixed_qkv.shape[-1], 0))


class GatedAttention(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        hidden = config["hidden_size"]
        self.head_dim = (
            config.get("head_dim") or hidden // config["num_attention_heads"]
        )
        self.groups = config["num_attention_heads"] // config["num_key_value_heads"]
        self.scaling = self.head_dim**-0.5
        bias = bool(config.get("attention_bias", False))
        self.q_proj = nn.Linear(
            hidden, config["num_attention_heads"] * self.head_dim * 2, bias=bias
        )
        self.k_proj = nn.Linear(
            hidden, config["num_key_value_heads"] * self.head_dim, bias=bias
        )
        self.v_proj = nn.Linear(
            hidden, config["num_key_value_heads"] * self.head_dim, bias=bias
        )
        self.o_proj = nn.Linear(
            config["num_attention_heads"] * self.head_dim, hidden, bias=bias
        )
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, config["rms_norm_eps"])
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, config["rms_norm_eps"])

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | Tree | Branches | StaticBranches | Packed | AllKeys | None,
        kernels: KernelSet,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        qp, kp, vp = project(hidden_states, self.q_proj, self.k_proj, self.v_proj)
        query, gate = torch.chunk(
            qp.view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key = self.k_norm(kp.view(hidden_shape)).transpose(1, 2)
        value = vp.view(hidden_shape).transpose(1, 2)
        cos, sin = rotary
        query, key = apply_partial_rotary(query, key, cos, sin)
        output = attention(
            kernels, query, key, value, mask, groups=self.groups, scaling=self.scaling
        )
        output = output.reshape(*input_shape, -1).contiguous()
        output = output * torch.sigmoid(gate)
        out: torch.Tensor = self.o_proj(output)
        return out

    def forward_questions(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        branches: Branches | StaticBranches,
        memory: Memory,
    ) -> torch.Tensor:
        """``forward`` over a branched layout's block rows alone, their states' keys and values from ``memory``."""
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        qp, kp, vp = project(hidden_states, self.q_proj, self.k_proj, self.v_proj)
        query, gate = torch.chunk(qp.view(*input_shape, -1, self.head_dim * 2), 2, -1)
        query = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key = self.k_norm(kp.view(hidden_shape)).transpose(1, 2)
        value = vp.view(hidden_shape).transpose(1, 2)
        query, key = apply_partial_rotary(query, key, *rotary)
        output = question_attention(
            query,
            key,
            value,
            branches,
            memory,
            groups=self.groups,
            scaling=self.scaling,
        )
        output = output.reshape(*input_shape, -1).contiguous()
        output = output * torch.sigmoid(gate.reshape(*input_shape, -1))
        out: torch.Tensor = self.o_proj(output)
        return out

    def forward_cached(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | None,
        kernels: KernelSet,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """``forward``, keeping the keys and values (already rotary-applied) a later token attends to.

        ``past`` is those cached keys and values. A later call concatenates the new ones after them
        and runs SDPA with no mask: one query is not causal.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = rotary
        query, key = apply_partial_rotary(query, key, cos, sin)
        if past is not None:
            key = torch.cat([past[0], key], dim=2)
            value = torch.cat([past[1], value], dim=2)
        output = attention(
            kernels, query, key, value, mask, groups=self.groups, scaling=self.scaling
        )
        output = output.reshape(*input_shape, -1).contiguous()
        output = output * torch.sigmoid(gate)
        out: torch.Tensor = self.o_proj(output)
        return out, (key, value)


class Qwen3_5Layer(nn.Module):
    def __init__(self, config: dict[str, Any], kind: str):
        super().__init__()
        self.kind = kind
        if kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        elif kind == "full_attention":
            self.self_attn = GatedAttention(config)
        else:
            raise ValueError(f"unsupported Qwen3.5 layer type {kind!r}")
        self.mlp = GatedMLP(config["hidden_size"], config["intermediate_size"])
        self.input_layernorm = ZeroCenteredRMSNorm(
            config["hidden_size"], config["rms_norm_eps"]
        )
        self.post_attention_layernorm = ZeroCenteredRMSNorm(
            config["hidden_size"], config["rms_norm_eps"]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        full_mask: (
            torch.Tensor | Tree | Branches | StaticBranches | Packed | AllKeys | None
        ),
        linear_mask: torch.Tensor | Tree | Branches | StaticBranches | Packed | None,
        kernels: KernelSet,
    ) -> torch.Tensor:
        residual = hidden_states
        rows = getattr(full_mask, "readout", None)
        hidden_states = self.input_layernorm(hidden_states)
        if self.kind == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, linear_mask, kernels)
        else:
            hidden_states = self.self_attn(hidden_states, rotary, full_mask, kernels)
        if rows is not None:
            # Only these rows of a last layer are read (``StaticBranches.reading``).
            residual, hidden_states = residual[:, rows], hidden_states[:, rows]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        out: torch.Tensor = residual + self.mlp(hidden_states)
        return out

    def forward_questions(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        branches: Branches | StaticBranches,
        memory: Memory,
        kernels: KernelSet,
    ) -> torch.Tensor:
        """The layer over a branched layout's block rows alone (``[1, Tq, hidden]``, their ``rotary`` tables): each
        block reads what ``memory`` kept of its state in this layer (``recurrence.py``).
        """
        normed = self.input_layernorm(hidden_states)
        if self.kind == "linear_attention":
            mixed = question_gated_delta(
                self.linear_attn, normed, branches, memory, kernels
            )
        else:
            mixed = self.self_attn.forward_questions(normed, rotary, branches, memory)
        hidden_states = hidden_states + mixed
        out: torch.Tensor = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return out

    def forward_cached(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        full_mask: torch.Tensor | None,
        linear_mask: torch.Tensor | None,
        kernels: KernelSet,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """The layer plus the state (conv and recurrent, or keys and values) the next token needs."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.kind == "linear_attention":
            hidden_states, state = self.linear_attn.forward_cached(
                hidden_states, linear_mask, kernels, past
            )
        else:
            hidden_states, state = self.self_attn.forward_cached(
                hidden_states, rotary, full_mask, kernels, past
            )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states, state

    def forward_forest(
        self,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        rotary: tuple[
            tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
        ],
        forest: Forest,
        kernels: KernelSet,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer over prefix rows and blocks (``forest.py``); ``rotary`` holds both tables."""
        normed_prefix = self.input_layernorm(prefix)
        normed_blocks = self.input_layernorm(blocks)
        if self.kind == "linear_attention":
            mixed = forest_gated_delta(
                self.linear_attn, normed_prefix, normed_blocks, forest, kernels
            )
        else:
            mixed = forest_attention(
                self.self_attn, normed_prefix, normed_blocks, *rotary, forest
            )
        prefix, blocks = prefix + mixed[0], blocks + mixed[1]
        prefix = prefix + self.mlp(self.post_attention_layernorm(prefix))
        blocks = blocks + self.mlp(self.post_attention_layernorm(blocks))
        return prefix, blocks


# Cap the initial text RoPE table so typical and graph-captured lengths fit in
# one ~1 MiB allocation without pre-allocating a full 256K context table;
# longer requests double the table on demand.
_TEXT_CACHE_INIT_CAP = 4096


class Qwen3_5Rotary(nn.Module):
    """Interleaved multimodal RoPE; text positions are equal across its three sections."""

    inv_freq: torch.Tensor

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        rope = config["rope_parameters"]
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"unsupported Qwen3.5 rope type {rope.get('rope_type')!r}")
        base = rope["rope_theta"]
        partial = rope.get("partial_rotary_factor", 1.0)
        head_dim = (
            config.get("head_dim")
            or config["hidden_size"] // config["num_attention_heads"]
        )
        dim = int(head_dim * partial)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = rope.get("mrope_section", [11, 11, 10])
        max_pos = config.get("max_position_embeddings")
        self._init_text_cap = (
            min(max_pos, _TEXT_CACHE_INIT_CAP)
            if isinstance(max_pos, int) and max_pos > 0
            else _TEXT_CACHE_INIT_CAP
        )
        self._text_caches: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        # Keep replaced tables alive for the module's lifetime so captured device
        # graphs replaying an earlier table address never read freed storage.
        self._retired_text_caches: list[tuple[torch.Tensor, torch.Tensor]] = []

    @torch.no_grad()
    def _text_table(
        self, min_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached ``[max_len, rot_dim]`` cos/sin table for standard text positions ``0..max_len-1``."""
        key = (device, dtype)
        cached = self._text_caches.get(key)
        if cached is not None and cached[0].shape[0] >= min_len:
            return cached
        cap = max(min_len, self._init_text_cap)
        if cached is not None:
            cap = max(cap, cached[0].shape[0] * 2)
        pos = torch.arange(cap, device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, enabled=False):
            inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
            if device.type == "cpu":
                # CPU sin/cos can round differently with a different inner stride.
                # Keep positions contiguous as in the three-plane forward below.
                freqs = torch.outer(inv_freq, pos)
                half_cos, half_sin = freqs.cos().T, freqs.sin().T
                cos = torch.cat((half_cos, half_cos), dim=-1).to(dtype=dtype)
                sin = torch.cat((half_sin, half_sin), dim=-1).to(dtype=dtype)
            else:
                freqs = torch.outer(pos, inv_freq)
                cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).to(dtype=dtype)
                sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).to(dtype=dtype)
        cos = cos.contiguous()
        sin = sin.contiguous()
        if not is_stream_capturing(device):
            if cached is not None:
                self._retired_text_caches.append(cached)
            self._text_caches[key] = (cos, sin)
        return cos, sin

    @torch.no_grad()
    def forward_range(
        self, x: torch.Tensor, batch: int, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary tables for uniform text positions ``0..length-1`` across ``batch`` rows."""
        cos_tab, sin_tab = self._text_table(length, x.device, x.dtype)
        return (
            cos_tab[:length][None].expand(batch, -1, -1),
            sin_tab[:length][None].expand(batch, -1, -1),
        )

    @torch.no_grad()
    def forward_positions(
        self, x: torch.Tensor, positions: torch.Tensor, max_length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary tables for text ``positions`` (``[B, L]``) in ``[0, max_length)``."""
        cos_tab, sin_tab = self._text_table(max_length, x.device, x.dtype)
        return cos_tab[positions], sin_tab[positions]

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(2, 3)
            cos = freqs.cos() * 1.0
            sin = freqs.sin() * 1.0
        sin = self._recompose(sin)
        cos = self._recompose(cos)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def _recompose(self, freq: torch.Tensor) -> torch.Tensor:
        freqs_thw = freq[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            index = slice(offset, length, 3)
            freqs_thw[..., index] = freq[dim, ..., index]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


NONCAUSAL = "noncausal_full_attention"


def rope_index(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    grids: list[tuple[int, int, int]],
    image_token_id: int,
    merge: int,
    video_grids: list[tuple[int, int, int]] | None = None,
    video_token_id: int | None = None,
) -> torch.Tensor:
    """``Qwen3_5Model.get_rope_index`` for image and video prompts: rotary positions ``[3, B, L]``, 0 on padding.

    Over each row's real tokens, text runs count on from the position reached and
    each image's tokens take (t, row, column) positions offset by it; the image
    then advances the position by its longer merged side. A video is split into
    its frame pairs, each an image of one temporal patch (timestamps separate
    them). Images and videos are consumed in row order.
    """
    positions = torch.zeros(
        3, *input_ids.shape, dtype=input_ids.dtype, device=input_ids.device
    )
    types = (input_ids == image_token_id).to(torch.int32)
    pending = {1: iter(grids)}
    if video_token_id is not None:
        types[input_ids == video_token_id] = 2
        pending[2] = iter(
            [(1, h, w) for t, h, w in video_grids or [] for _ in range(t)]
        )
    device = input_ids.device
    for row in range(input_ids.shape[0]):
        keep = attention_mask[row].bool()
        kinds = types[row][keep].tolist()
        parts = []
        current = 0
        for kind, group in itertools.groupby(enumerate(kinds), lambda item: item[1]):
            members = list(group)
            span = members[-1][0] + 1 - members[0][0]
            if kind == 0:
                parts.append(
                    torch.arange(span, device=device).view(1, -1).expand(3, -1)
                    + current
                )
                current += span
                continue
            t, h, w = next(pending[kind])
            grid_t, grid_h, grid_w = t, h // merge, w // merge
            temporal = torch.arange(grid_t, device=device) * 1
            rows = torch.arange(grid_h, device=device) + current
            cols = torch.arange(grid_w, device=device) + current
            t_grid, h_grid, w_grid = torch.meshgrid(temporal, rows, cols, indexing="ij")
            vision = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
            vision[0] += current
            parts.append(vision)
            current += max(h, w) // merge
        positions[:, row, keep] = (
            torch.cat(parts, dim=1).reshape(3, -1).to(positions.device)
        )
    return positions


def noncausal_masks(
    attention_mask: torch.Tensor,
    padded: bool | None = None,
    unmasked_above: int | None = None,
) -> tuple[torch.Tensor | AllKeys, torch.Tensor | None]:
    """The full-attention padding mask ``[B, 1, 1, L]`` and the gated-delta padding mask.

    ``padded`` (host-known) skips reading the mask back; None derives it from the mask.
    Unpadded rows of more than ``unmasked_above`` tokens each attend to every key
    (``ALL_KEYS``): SDPA then takes flash attention with GQA in-kernel, not the
    memory-efficient kernel the key mask forces, which is not bit-identical.
    """
    if (
        padded is False
        and unmasked_above is not None
        and attention_mask.shape[1] > unmasked_above
    ):
        return ALL_KEYS, None
    full = attention_mask.bool()[:, None, None, :]
    if padded is None:
        return full, recurrent_mask(attention_mask, attention_mask.shape[1])
    return full, attention_mask if padded and attention_mask.shape[1] > 1 else None


def pauses(last: int) -> Callable[[int, torch.Tensor], None]:
    """What a branched forward calls after each layer but the ``last``: where it may yield (``scheduler.yielding``).

    A forward that may yield waits for the layer before the one just launched, so the host stays one layer ahead;
    the hook settles the last one before other work runs.
    """
    pausing = yielding.active()
    launched: torch.cuda.Event | None = None

    def pause(index: int, hidden: torch.Tensor) -> None:
        nonlocal launched
        if not pausing or index == last:
            return
        if hidden.device.type == "cuda":
            if launched is not None:
                launched.synchronize()
            launched = torch.cuda.Event()  # type: ignore[no-untyped-call]  # torch leaves Event's constructor unannotated
            launched.record()
        yielding.between_layers(launched.synchronize if launched else None)

    return pause


def to_device(value: Any, source: torch.device, target: torch.device) -> Any:
    """``value`` with what it holds on ``source`` on ``target``: tensors, tuples of them and the layer masks.

    A mask layout (``Packed``, ``Tree``, ``Forest``) is copied with its device
    tensors, cached tensors and device moved; what it keeps on the host stays.
    """
    if isinstance(value, torch.Tensor):
        return value.to(target) if value.device == source else value
    if isinstance(value, tuple):
        return tuple(to_device(item, source, target) for item in value)
    if isinstance(value, AllKeys) or not hasattr(value, "__dict__"):
        return value
    moved = copy.copy(value)
    for name, item in vars(value).items():
        if isinstance(item, dict):
            entries = {
                key: to_device(entry, source, target) for key, entry in item.items()
            }
            object.__setattr__(moved, name, entries)
        elif isinstance(item, torch.device) and item == source:
            object.__setattr__(moved, name, target)
        elif isinstance(item, torch.Tensor | tuple):
            object.__setattr__(moved, name, to_device(item, source, target))
    return moved


class Qwen3_5Backbone(nn.Module):
    model_type = MODEL_TYPE

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        kinds = config["layer_types"]
        if len(kinds) != config["num_hidden_layers"]:
            raise ValueError("layer_types must name every layer")
        self.layout = config.get("attention_mode", "causal")
        if self.layout not in (NONCAUSAL, *LAYOUTS):
            raise ValueError(f"unsupported Qwen3.5 attention mode {self.layout!r}")
        self.noncausal = self.layout == NONCAUSAL
        # No state token attends to a question: a request's state runs once (``forward_branches``).
        self.state_once = self.layout in LAYOUTS
        self.recurrence = Recurrence.read(config.get("recurrence"), len(kinds))
        self.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.layers = nn.ModuleList([Qwen3_5Layer(config, kind) for kind in kinds])
        self.norm = ZeroCenteredRMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.rotary_emb = Qwen3_5Rotary(config)
        self.kernels: KernelSet | None = None
        self.split: Split | None = None

    def _runs_once(self, what: str) -> None:
        if self.recurrence is not None:
            raise ValueError(f"{what} runs no recurrent depth")

    def split_across(self, split: Split) -> None:
        """Each layer on its device of ``split``: the embeddings and rotary tables on the towers' device, the
        final norm on the last layer's."""
        self._runs_once("a split model")
        if len(split.layers) != len(self.layers):
            raise ValueError(
                f"the split places {len(split.layers)} layers; the backbone has {len(self.layers)}"
            )
        if list(split.layers) != sorted(split.layers):
            raise ValueError("a split runs its layers in order across its devices")
        home = split.devices[split.towers]
        self.embed_tokens.to(home)
        self.rotary_emb.to(home)
        for layer, stage in zip(self.layers, split.layers, strict=True):
            layer.to(split.devices[stage])
        self.norm.to(split.devices[split.layers[-1]])
        self.split = split

    def _stage(self, index: int, values: _V) -> _V:
        """``values`` on layer ``index``'s device where a split starts a stage there."""
        split = self.split
        if split is None:
            return values
        previous = split.layers[index - 1] if index else split.towers
        return self._move(
            values, split.devices[previous], split.devices[split.layers[index]]
        )

    def _home(self, values: _V) -> _V:
        """The final norm's ``values`` back on the towers' device, where the heads read them."""
        split = self.split
        if split is None:
            return values
        return self._move(
            values, split.devices[split.layers[-1]], split.devices[split.towers]
        )

    @staticmethod
    def _move(values: _V, source: torch.device, target: torch.device) -> _V:
        """``values`` on ``target``, made current: Triton kernels launch on the current device."""
        if target == source:
            return values
        if target.type == "cuda":
            torch.cuda.set_device(target)
        return cast(_V, to_device(values, source, target))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        masks: dict[str, torch.Tensor | AllKeys | None] | None = None,
    ) -> torch.Tensor:
        """``masks`` (``{"full", "linear"}``, built from host-known padding) replaces the masks derived
        from ``attention_mask``, which read the mask back to the host."""
        hidden_states = self.embed_tokens(input_ids)
        batch, length = hidden_states.shape[:2]
        if masks is not None:
            full_mask = masks["full"]
            linear_mask = cast(torch.Tensor | None, masks["linear"])
        elif self.noncausal:
            assert (
                attention_mask is not None
            ), "noncausal attention needs the padding mask"
            full_mask, linear_mask = noncausal_masks(attention_mask)
        else:
            full_mask = causal_mask(attention_mask, length)
            linear_mask = recurrent_mask(attention_mask, length)
        rotary = self.rotary_emb.forward_range(hidden_states, batch, length)
        return self._forward_with_rotary(hidden_states, rotary, full_mask, linear_mask)

    def _forward_with_rotary(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        full_mask: torch.Tensor | Tree | Packed | AllKeys | None,
        linear_mask: torch.Tensor | Tree | Packed | None,
        questions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.kernels is not None, "bind kernels before running the backbone"
        if self.recurrence is not None:

            def run(index: int, x: torch.Tensor) -> torch.Tensor:
                out: torch.Tensor = self.layers[index](
                    x, rotary, full_mask, linear_mask, self.kernels
                )
                return out

            looped: torch.Tensor = self.norm(
                self._recurrent_rows(hidden_states, run, questions)
            )
            return looped
        for index, layer in enumerate(self.layers):
            hidden_states, rotary, full_mask, linear_mask = self._stage(
                index, (hidden_states, rotary, full_mask, linear_mask)
            )
            hidden_states = layer(
                hidden_states, rotary, full_mask, linear_mask, self.kernels
            )
        normed: torch.Tensor = self.norm(hidden_states)
        return self._home(normed)

    def forward_embeds(
        self,
        hidden_states: torch.Tensor,
        rope_positions: torch.Tensor,
        full_mask: torch.Tensor | Tree | Packed | AllKeys | None,
        linear_mask: torch.Tensor | Tree | Packed | None,
        questions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Every layer and the final norm over input embeddings, with rotary positions ``[3, B, L]``.

        ``questions`` (``[B, L, 1]``, True on the question blocks' tokens) is
        what a question-only recurrence needs to know of the rows.
        """
        assert self.kernels is not None, "bind kernels before running the backbone"
        rotary = self.rotary_emb(hidden_states, rope_positions)
        return self._forward_with_rotary(
            hidden_states, rotary, full_mask, linear_mask, questions
        )

    def _recurrent_rows(
        self,
        x: torch.Tensor,
        run: Callable[[int, torch.Tensor], torch.Tensor],
        questions: torch.Tensor | None,
    ) -> torch.Tensor:
        """The layers over whole rows with their recurrence, each pass over every row.

        A question-only pass gives each layer the state rows it was given in
        the state's one pass and keeps the question rows of its output. That
        is the definition ``forward_branches`` reaches without state rows.
        """
        recurrence = self.recurrence
        assert recurrence is not None
        if recurrence.questions_only and questions is None:
            raise ValueError("a question-only recurrence needs each row's state block")
        for start, stop, looped in recurrence.stages(len(self.layers)):
            if not looped:
                for index in range(start, stop):
                    x = run(index, x)
                continue
            once = x
            given: list[torch.Tensor] = []
            for number, step in enumerate(recurrence.steps):
                y = x
                for index in range(start, stop):
                    if recurrence.questions_only:
                        assert questions is not None
                        if number:
                            y = torch.where(questions, y, given[index - start])
                        else:
                            given.append(y)
                    y = run(index, y)
                if not recurrence.questions_only:
                    x = damped(x, y, step)
                    continue
                assert questions is not None
                once = once if number else y
                x = torch.where(questions, damped(x, y, step), once)
        return x

    def embed(
        self,
        input_ids: torch.Tensor,
        images: tuple[torch.Tensor, int] | None = None,
        videos: tuple[torch.Tensor, int] | None = None,
        where: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Token embeddings with image (then video) features in place of their placeholder tokens.

        ``where`` (the shape of ``input_ids``) limits the placeholders to the
        positions it marks; elsewhere a placeholder ID is an ordinary token.
        """
        embeds: torch.Tensor = self.embed_tokens(input_ids)
        for media in (images, videos):
            if media is None:
                continue
            features, token_id = media
            place = input_ids == token_id
            if where is not None:
                place = place & where
            embeds = embeds.masked_scatter(
                place.unsqueeze(-1), features.to(embeds.device, embeds.dtype)
            )
        return embeds

    def forward_images(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        features: torch.Tensor,
        image_token_id: int,
        positions: torch.Tensor,
        padded: bool,
        videos: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """A noncausal image prompt: image (then video) features in place of their placeholder tokens, rotary
        ``positions`` (``rope_index``)."""
        embeds = self.embed(input_ids, (features, image_token_id), videos)
        full_mask, linear_mask = noncausal_masks(attention_mask, padded)
        return self.forward_embeds(embeds, positions, full_mask, linear_mask)

    def forward_rows(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        states: list[int],
        positions: torch.Tensor,
        padded: bool,
    ) -> torch.Tensor:
        """Left-padded rows, each alone under the state-once layout: row ``b``'s first ``states[b]`` tokens are
        its state block. ``positions`` ``[3, B, L]`` count from each row's first token; ``padded`` (host-known)
        says whether any row is padded."""
        if not self.state_once:
            raise ValueError(f"attention mode {self.layout!r} has no state blocks")
        full_mask = state_once_mask(attention_mask, states, self.layout)
        linear_mask = attention_mask if padded and attention_mask.shape[1] > 1 else None
        questions = None
        if self.recurrence is not None and self.recurrence.questions_only:
            length = attention_mask.shape[1]
            counts = torch.tensor(states, device=attention_mask.device)
            begin = length - attention_mask.sum(1) + counts
            questions = (
                torch.arange(length, device=attention_mask.device) >= begin[:, None]
            )
            questions = questions[..., None]
        return self.forward_embeds(embeds, positions, full_mask, linear_mask, questions)

    def forward_branches(
        self,
        embeds: torch.Tensor,
        positions: torch.Tensor,
        branches: Branches | StaticBranches,
        rows: torch.Tensor | None = None,
        keeper: Keeper | StaticKeeper | None = None,
    ) -> torch.Tensor:
        """A packed ``Branches`` row (``[1, T, hidden]`` embeddings, ``[3, T]`` positions) through every layer;
        with ``rows``, the final norm of those rows only (``[1, len(rows), hidden]``). ``keeper`` takes what its
        states leave in every layer and pass, for ``forward_level``; no row is computed otherwise for it.
        """
        if not self.state_once:
            raise ValueError(f"attention mode {self.layout!r} cannot branch")
        assert self.kernels is not None, "bind kernels before running the backbone"
        rotary = self.rotary_emb(embeds, positions[:, None])
        hidden_states = embeds
        last = len(self.layers) - 1
        recurrence = self.recurrence
        # The last layer of a static layout computes only the rows read, unless a loop needs them all.
        reads = rows is not None and is_static(branches) and branches.trims_last
        if recurrence is not None and recurrence.blocks[-1][1] > last:
            reads = False
        pause = pauses(last)

        def run(
            index: int,
            hidden: torch.Tensor,
            mask: Branches | StaticBranches,
            number: int = 0,
        ) -> torch.Tensor:
            if index == last and reads:
                assert rows is not None and is_static(mask)
                mask = mask.reading(rows)
            if keeper is not None:
                mask = cast(Any, mask).keeping(keeper.at(index, number))
            if is_static(mask):
                mask = mask.behind((index, number))
            out: torch.Tensor = self.layers[index](
                hidden, rotary, mask, mask, self.kernels
            )
            pause(index, out)
            return out

        stages = (
            [(0, last + 1, False)]
            if recurrence is None
            else recurrence.stages(last + 1)
        )
        for start, stop, looped in stages:
            if not looped:
                for index in range(start, stop):
                    hidden_states, rotary, branches, rows = self._stage(
                        index, (hidden_states, rotary, branches, rows)
                    )
                    hidden_states = run(index, hidden_states, branches)
                continue
            assert recurrence is not None
            if recurrence.questions_only:
                hidden_states = self._question_passes(
                    hidden_states, rotary, branches, (start, stop), run, pause
                )
                continue
            for number, step in enumerate(recurrence.steps):
                y = hidden_states
                for index in range(start, stop):
                    y = run(index, y, branches, number)
                hidden_states = damped(hidden_states, y, step)
        if rows is not None and not reads:
            hidden_states = hidden_states[:, rows]
        normed: torch.Tensor = self.norm(hidden_states)
        return self._home(normed)

    def _question_passes(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        branches: Branches | StaticBranches,
        block: tuple[int, int],
        run: Callable[..., torch.Tensor],
        pause: Callable[[int, torch.Tensor], None],
    ) -> torch.Tensor:
        """A looped block whose states run once: the first pass over the whole packed row, each layer keeping what
        its states leave their questions, then every later pass over the block rows alone.
        """
        assert self.recurrence is not None and self.kernels is not None
        split = branches.state_tokens
        first, *later = self.recurrence.steps
        memories = [Memory() for _ in range(*block)]
        y = hidden_states
        for index, memory in zip(range(*block), memories, strict=True):
            y = run(index, y, branches.remembering(memory))
        states = y[:, :split]
        questions = damped(hidden_states[:, split:], y[:, split:], first)
        tables = (rotary[0][:, split:], rotary[1][:, split:])
        with branches.question_pass():
            for step in later:
                y = questions
                for index, memory in zip(range(*block), memories, strict=True):
                    layer = cast(Qwen3_5Layer, self.layers[index])
                    y = layer.forward_questions(
                        y, tables, branches, memory, self.kernels
                    )
                    pause(index, y)
                questions = damped(questions, y, step)
        return torch.cat([states, questions], dim=1)

    def forward_level(
        self,
        embeds: torch.Tensor,
        positions: torch.Tensor,
        level: Level,
        kept: Kept,
        rows: torch.Tensor,
    ) -> tuple[torch.Tensor, Kept]:
        """One level of segments (``segments.py``) through every layer, behind what ``kept`` holds: the final norm
        of ``rows`` (``[len(rows), hidden]``), and ``kept`` with the level's segments that have children.

        A looped block runs a segment as it runs its parent: with ``all``, each pass reads what the parent left in
        the same pass; with ``questions``, a root makes the one plain pass of a state, and every pass of a later
        segment reads what the parent left in its first.
        """
        if not self.state_once or self.split is not None:
            raise ValueError("only a state-once model on one device runs segments")
        assert self.kernels is not None, "bind kernels before running the backbone"
        rotary = self.rotary_emb(embeds, positions[:, None])
        last = len(self.layers) - 1
        recurrence = self.recurrence
        first_only = recurrence is not None and recurrence.questions_only
        plain = recurrence is None or (first_only and level.parents is None)
        pause = pauses(last)
        kernels = self.kernels
        if kernels is None:
            raise RuntimeError("the backbone has no kernels yet")
        stores: dict[Pass, Store] = {}

        def run(index: int, hidden: torch.Tensor, number: int = 0) -> torch.Tensor:
            source = (index, 0 if first_only else number)
            store = kept.stores.get(source, Store())
            record = Record() if level.continued and source not in stores else None
            layer = cast(Qwen3_5Layer, self.layers[index])
            out = layer.forward_questions(
                hidden,
                rotary,
                level.recording(record),
                level.memory_of(store),
                kernels,
            )
            if record is not None:
                stores[source] = store.extended(level.left(record))
            pause(index, out)
            return out

        x = embeds
        stages = (
            [(0, last + 1, False)]
            if plain or recurrence is None
            else recurrence.stages(last + 1)
        )
        for start, stop, looped in stages:
            if not looped or recurrence is None:
                for index in range(start, stop):
                    x = run(index, x)
                continue
            for number, step in enumerate(recurrence.steps):
                y = x
                for index in range(start, stop):
                    y = run(index, y, number)
                x = damped(x, y, step)
        normed: torch.Tensor = self.norm(x[0, rows])
        if not level.continued:
            return normed, kept
        after = [*kept.after, *(level.after[i] for i in level.continued)]
        return normed, Kept(
            stores, [*kept.rows, *level.new_rows], after, level.new_total
        )

    def forward_packed(self, input_ids: torch.Tensor, packed: Packed) -> torch.Tensor:
        """Packed text rows (``[1, T]`` ids, ``packed.py``) through every layer; ``[1, T, hidden]``."""
        embeds = self.embed_tokens(input_ids)
        rotary = self.rotary_emb.forward_positions(
            embeds, packed.positions[None], packed.max_length
        )
        return self._forward_with_rotary(embeds, rotary, packed, packed)

    def forward_images_packed(
        self,
        input_ids: torch.Tensor,
        packed: Packed,
        features: torch.Tensor,
        image_token_id: int,
        positions: torch.Tensor,
        videos: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """``forward_images`` over packed rows: ``[1, T]`` ids, rotary ``positions`` ``[3, 1, T]`` (each row's ``rope_index``)."""
        embeds = self.embed_tokens(input_ids)
        embeds = embeds.masked_scatter(
            (input_ids == image_token_id).unsqueeze(-1),
            features.to(embeds.device, embeds.dtype),
        )
        if videos is not None:
            video_features, video_token_id = videos
            embeds = embeds.masked_scatter(
                (input_ids == video_token_id).unsqueeze(-1),
                video_features.to(embeds.device, embeds.dtype),
            )
        return self.forward_embeds(embeds, positions, packed, packed)

    def forward_forest(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        block_ids: torch.Tensor,
        block_mask: torch.Tensor,
        owner: torch.Tensor,
        shape: ForestShape,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-padded prefix rows ``[B, Lp]`` and right-padded blocks ``[N, Lb]`` through every layer.

        Block ``i`` continues from prefix row ``owner[i]``; ``shape`` holds the
        same layout as host values, so the forward reads nothing back. Returns
        the final-normed states of both, ``[B, Lp, hidden]`` and ``[N, Lb, hidden]``.
        """
        assert self.kernels is not None, "bind kernels before running the backbone"
        self._runs_once("a forest forward")
        width = prefix_ids.shape[1]
        block_width = block_ids.shape[1]
        device = prefix_ids.device
        prefix_positions = (prefix_mask.cumsum(1) - 1).clamp(min=0)
        block_positions = (
            prefix_mask.sum(1)[owner][:, None]
            + torch.arange(block_width, device=device)[None]
        )
        prefix = self.embed_tokens(prefix_ids)
        blocks = self.embed_tokens(block_ids)
        rotary = (
            self.rotary_emb.forward_positions(prefix, prefix_positions, width),
            self.rotary_emb.forward_positions(
                blocks, block_positions, width + block_width
            ),
        )
        forest = Forest(prefix_mask, block_mask, owner, shape)
        for index, layer in enumerate(self.layers):
            prefix, blocks, rotary, forest = self._stage(
                index, (prefix, blocks, rotary, forest)
            )
            prefix, blocks = cast(Qwen3_5Layer, layer).forward_forest(
                prefix, blocks, rotary, forest, self.kernels
            )
        return self._home((self.norm(prefix), self.norm(blocks)))

    def forward_tree(self, input_ids: torch.Tensor, tree: Tree) -> torch.Tensor:
        """The packed shared-context row ([1, L] ids) through every layer; [1, L, hidden]."""
        self._runs_once("a tree forward")
        assert self.kernels is not None, "bind kernels before running the backbone"
        hidden_states = self.embed_tokens(input_ids)
        max_len = tree.prefix + max(tree.lengths, default=0)
        rotary = self.rotary_emb.forward_positions(
            hidden_states, tree.positions, max_len
        )
        for index, layer in enumerate(self.layers):
            hidden_states, rotary, tree = self._stage(
                index, (hidden_states, rotary, tree)
            )
            hidden_states = layer(hidden_states, rotary, tree, tree, self.kernels)
        normed: torch.Tensor = self.norm(hidden_states)
        return self._home(normed)
