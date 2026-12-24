"""The Muse Glimmer 1.5 text backbone (``muse_glimmer_text``), MOBIUS-1's core.

The arithmetic is Transformers' ``MuseGlimmerTextModel`` at its published
precision: the embedding lookup normed without a weight (``pow(mean + eps,
-0.5)``, FP32), then per layer a centred RMSNorm (``1 + weight``) before and
after the attention and the MLP; queries and keys normed without a weight,
queries scaled by ``qk_scale_factor``; RoPE at the config's ``rope_theta`` on
the layers whose ``layer_rope_theta`` is not 0 (the sliding ones), none on the
others; the attention output gated by ``sigmoid(gate_proj(x))``; a SiLU MLP;
and the final RMSNorm scaled by its weight. Norms and the rotary tables
compute in FP32 and return in the activations' dtype.

Attention follows the config's ``attention_mode`` (``branch.py``'s layouts):
full-attention layers let a state attend within itself both ways
(``prefix_bidir``) or causally (``causal``), and a question block attend to its
state and, both ways or causally, to itself; sliding layers are causal within
their window of positions everywhere. ``forward_branches`` runs a batch of
states and the blocks branched from them in one packed row: projections, norms
and MLPs over the row, attention per state and per block, each over exactly the
keys its mask allows (states over ``sliding_window`` in query chunks of the
window, so no score matrix is larger than a chunk's band). On a GPU at half
precision the attention of every state, and of every block, runs in a few
variable-length flash calls instead (``PackedAttention``), and where the
device registers the exact fused kernels a BF16 row runs its norms, residual
adds, output gate and SiLU product in them, the eager ops' bits.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .branch import CAUSAL, PREFIX_BIDIR, Branches, StaticBranches

LAYOUTS = (CAUSAL, PREFIX_BIDIR)
# The exact fused kernels a BF16 layer runs its element-wise ops in, where the device registers them.
FUSED = ("add_rmsnorm", "silu_mul", "sigmoid_gate")
# PyTorch's variable-length flash attention, where it takes a sliding window.
FLASH = getattr(torch.ops.aten, "_flash_attention_forward", None)
WINDOWED = FLASH is not None and "window_size_left" in str(
    getattr(FLASH, "default", FLASH)._schema
)


def flash(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    causal: bool,
    scale: float,
    left: int | None = None,
    right: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed ``[T, heads, d]`` queries over keys with fewer heads, segment by segment: the output and its
    log-sum-exp ``[heads, T]``.

    A causal mask is aligned at the end of each key segment; a window
    (``left`` / ``right`` keys, -1 unbounded) at its end or its start, as
    the build's kernel has it (``windows_align_at_end``).
    """
    assert FLASH is not None
    out, lse, *_ = FLASH(
        q, k, v, cu_q, cu_k, max_q, max_k, 0.0, causal, False, scale=scale,
        window_size_left=left, window_size_right=right,
    )  # fmt: skip
    return out, lse


@cache
def windows_align_at_end(device: torch.device) -> bool:
    """Whether the flash kernel aligns a window at the end of the keys, read from one query over two keys.

    CUDA's does. ROCm's aligned it at the start before pytorch/pytorch#204115.
    """
    q = torch.zeros(1, 1, 128, device=device, dtype=torch.bfloat16)
    k = q.expand(2, 1, 128).contiguous()
    v = k.clone()
    v[1] = 1
    cu_q = _device([0, 1], device, torch.int32)
    cu_k = _device([0, 2], device, torch.int32)
    seen = float(flash(q, k, v, cu_q, cu_k, 1, 2, False, 1.0, 0, 0)[0][0, 0, 0])
    if seen not in (0.0, 1.0):
        raise RuntimeError(
            f"the flash kernel's window of one key read {seen}, not one key"
        )
    return seen == 1.0


def _device(
    values: Sequence[int], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return torch.tensor(list(values), dtype=dtype).to(device)


def _cumulative(lengths: Sequence[int]) -> list[int]:
    out = [0]
    for length in lengths:
        out.append(out[-1] + length)
    return out


class PackedAttention:
    """A branched forward's attention as variable-length flash calls: its indices, built once for every layer.

    Full-attention layers run every state in one call and every block in
    one call over its state's keys and its own (``Branches.block_keys``):
    one softmax per segment, as its own call takes, rounded as the kernel's
    tiles for the call's longest segment round it. Sliding
    layers run every state in one causal call (windowed when a state
    outgrows the window), and a block whose state and itself fit the window
    in one causal call over the same keys. Any other block reads the last
    ``reach`` = min(state tokens, window - 1) keys of its state, then its
    own: its query at offset ``i`` reads exactly the keys
    ``i - (window - 1 - reach)`` to ``i + reach``, counted from the start of
    the keys; from their end that is the query's own key and the
    ``window - 1`` before it (``band``). Blocks of one ``reach`` share a call
    (every state at least the window long shares one).
    """

    def __init__(self, branches: Branches, window: int | None) -> None:
        device = branches.device
        self.split = branches.state_tokens
        self.cu_states = branches.cu_states
        self.max_state = branches.max_state
        self.cu_blocks = branches.cu_blocks
        self.cu_keys = branches.cu_keys
        self.max_block = branches.max_block
        self.max_keys = branches.max_keys
        self.block_keys = branches.block_keys
        starts = branches.cu_states_host
        sizes = branches.states
        self.window = window
        self.state_groups: list[tuple[torch.Tensor | None, torch.Tensor, int, bool]] = (
            []
        )
        # Sliding blocks by the state keys they reach (-1: the window never binds, a causal call).
        self.banded: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]
        ] = []
        if window is None:
            return
        # States: those within the window run unwindowed (the same call as a full layer's causal state).
        long = [i for i, size in enumerate(sizes) if size > window]
        if not long:
            self.state_groups = [(None, self.cu_states, self.max_state, False)]
        else:
            for members, windowed in (
                ([i for i, size in enumerate(sizes) if size <= window], False),
                (long, True),
            ):
                if not members:
                    continue
                state_rows = [
                    t for i in members for t in range(starts[i], starts[i + 1])
                ]
                self.state_groups.append((
                    _device(state_rows, device, torch.long),
                    _device(_cumulative([sizes[i] for i in members]), device, torch.int32),
                    max(sizes[i] for i in members),
                    windowed,
                ))  # fmt: skip
        groups: dict[int, tuple[list[int], list[int], list[int], list[int]]] = {}
        base = self.split
        for owner, start, stop in zip(
            branches.owners,
            branches.cu_blocks_host[:-1],
            branches.cu_blocks_host[1:],
            strict=True,
        ):
            state = range(starts[owner], starts[owner + 1])
            rows = range(base + start, base + stop)
            reach = (
                -1 if len(state) + len(rows) <= window else min(len(state), window - 1)
            )
            keys = state if reach < 0 else state[len(state) - reach :]
            group = groups.setdefault(reach, ([], [], [], []))
            group[0].extend(rows)
            group[1].extend([*keys, *rows])
            group[2].append(len(rows))
            group[3].append(len(keys) + len(rows))
        for reach, (rows_, keys_, queries, lengths) in groups.items():
            self.banded.append((
                _device(rows_, device, torch.long),
                _device(keys_, device, torch.long),
                _device(_cumulative(queries), device, torch.int32),
                _device(_cumulative(lengths), device, torch.int32),
                max(queries),
                max(lengths),
                reach,
            ))  # fmt: skip

    def band(self, reach: int, device: torch.device) -> tuple[int, int]:
        """The kernel's ``left`` / ``right`` for blocks that read ``reach`` keys of their state."""
        assert self.window is not None
        if windows_align_at_end(device):
            return self.window - 1, 0
        return self.window - 1 - reach, reach

    def full(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bidirectional: bool,
        scale: float,
    ) -> torch.Tensor:
        """A full-attention layer: the states both ways or causally, each block over its state's keys and its own."""
        s = self.split
        causal = not bidirectional
        out = torch.empty_like(q)
        out[:s] = flash(
            q[:s], k[:s], v[:s], self.cu_states, self.cu_states,
            self.max_state, self.max_state, causal, scale,
        )[0]  # fmt: skip
        keys = self.block_keys
        out[s:] = flash(
            q[s:], k[keys], v[keys], self.cu_blocks, self.cu_keys,
            self.max_block, self.max_keys, causal, scale,
        )[0]  # fmt: skip
        return out

    def sliding(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """A sliding layer: every query causal within its window of positions."""
        assert self.window is not None
        out = torch.empty_like(q)
        s = self.split
        for rows, cu, longest, windowed in self.state_groups:
            window = (self.window - 1, 0) if windowed else (None, None)
            if rows is None:
                out[:s] = flash(
                    q[:s], k[:s], v[:s], cu, cu, longest, longest, True, scale, *window
                )[0]
            else:
                out[rows] = flash(
                    q[rows],
                    k[rows],
                    v[rows],
                    cu,
                    cu,
                    longest,
                    longest,
                    True,
                    scale,
                    *window,
                )[0]
        for rows, keys, cu_q, cu_k, max_q, max_k, reach in self.banded:
            if reach < 0:
                out[rows] = flash(
                    q[rows], k[keys], v[keys], cu_q, cu_k, max_q, max_k, True, scale
                )[0]
            else:
                out[rows] = flash(
                    q[rows], k[keys], v[keys], cu_q, cu_k, max_q, max_k, False, scale,
                    *self.band(reach, q.device),
                )[0]  # fmt: skip
        return out


def plain_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``MuseGlimmerRMSNorm`` without a weight: ``x * (mean(x^2) + eps)^-0.5`` in FP32."""
    xf = x.float()
    return (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)).type_as(x)


class CenteredRMSNorm(nn.Module):
    """``MuseGlimmerTextCenteredRMSNorm``: ``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` in FP32."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)

    def plus_one(self) -> torch.Tensor:
        """``1 + weight`` in FP32, as ``forward`` computes it: the fused kernels' weight, made once loaded."""
        cached = self.__dict__.get("_plus_one")
        if cached is None or cached.device != self.weight.device:
            cached = (1.0 + self.weight.float()).contiguous()
            self.__dict__["_plus_one"] = cached
        return cached


class ScaledRMSNorm(nn.Module):
    """``MuseGlimmerRMSNorm`` with its weight (the final norm): the plain norm times ``weight``, in FP32."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return (out * self.weight.float()).type_as(x)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Attention(nn.Module):
    def __init__(self, config: dict[str, Any], index: int) -> None:
        super().__init__()
        hidden = int(config["hidden_size"])
        self.heads = int(config["num_attention_heads"])
        self.kv_heads = int(config["num_key_value_heads"])
        self.head_dim = int(config.get("head_dim") or hidden // self.heads)
        self.sliding = config["layer_types"][index] == "sliding_attention"
        self.window = int(config["sliding_window"]) if self.sliding else None
        self.rope = bool(config["layer_rope_theta"][index])
        self.eps = float(config["rms_norm_eps"])
        self.qk_scale = float(config["qk_scale_factor"])
        self.scaling = self.head_dim**-0.5
        bias = bool(config.get("attention_bias", False))
        width = self.heads * self.head_dim
        self.q_proj = nn.Linear(hidden, width, bias=bias)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(width, hidden, bias=bias)
        self.gate_proj = nn.Linear(hidden, width, bias=False)

    def project(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Queries ``[T, heads, d]`` and keys / values ``[T, kv heads, d]`` of the packed row ``x``."""
        tokens = x.shape[0]
        q = self.q_proj(x).view(tokens, self.heads, self.head_dim)
        k = self.k_proj(x).view(tokens, self.kv_heads, self.head_dim)
        v = self.v_proj(x).view(tokens, self.kv_heads, self.head_dim)
        q = plain_norm(q, self.eps) * self.qk_scale
        k = plain_norm(k, self.eps)
        if self.rope:
            c, s = cos[:, None, :], sin[:, None, :]
            q = (q * c) + (rotate_half(q) * s)
            k = (k * c) + (rotate_half(k) * s)
        return q, k, v

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """SDPA of ``q [n, heads, d]`` over ``k`` / ``v [m, kv heads, d]`` -> ``[n, heads, d]``."""
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            attn_mask=None if mask is None else mask[None, None],
            is_causal=causal,
            scale=self.scaling,
            enable_gqa=self.kv_heads != self.heads,
        )
        return out[0].transpose(0, 1)

    def state(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bidirectional: bool
    ) -> torch.Tensor:
        """One state's attention within itself: both ways, causal, or causal within the window."""
        n = q.shape[0]
        if not self.sliding:
            return self.attend(q, k, v, causal=not bidirectional)
        assert self.window is not None
        if n <= self.window:
            return self.attend(q, k, v, causal=True)
        out = torch.empty_like(q)
        positions = torch.arange(n, device=q.device)
        for start in range(0, n, self.window):
            stop = min(n, start + self.window)
            first = max(0, start - self.window + 1)
            rows, cols = positions[start:stop, None], positions[None, first:stop]
            mask = (cols <= rows) & (cols > rows - self.window)
            out[start:stop] = self.attend(
                q[start:stop], k[first:stop], v[first:stop], mask
            )
        return out

    def block(
        self,
        q: torch.Tensor,
        k_state: torch.Tensor,
        v_state: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bidirectional: bool,
    ) -> torch.Tensor:
        """A question block's attention: its state's keys, then its own, as the block's mask allows."""
        n, s = q.shape[0], k_state.shape[0]
        if not self.sliding:
            keys, values = torch.cat((k_state, k)), torch.cat((v_state, v))
            if bidirectional:
                return self.attend(q, keys, values)
            rows = torch.arange(n, device=q.device)[:, None]
            own = torch.arange(n, device=q.device)[None, :] <= rows
            mask = torch.cat(
                (torch.ones(n, s, dtype=torch.bool, device=q.device), own), 1
            )
            return self.attend(q, keys, values, mask)
        assert self.window is not None
        first = max(0, s - self.window + 1)
        keys = torch.cat((k_state[first:], k))
        values = torch.cat((v_state[first:], v))
        query = s + torch.arange(n, device=q.device)[:, None]
        state_pos = torch.arange(first, s, device=q.device)[None, :]
        own_pos = s + torch.arange(n, device=q.device)[None, :]
        mask = torch.cat(
            (
                state_pos > query - self.window,
                (own_pos <= query) & (own_pos > query - self.window),
            ),
            1,
        )
        return self.attend(q, keys, values, mask)

    def output(self, x: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        gated = attended.reshape(x.shape[0], -1) * torch.sigmoid(self.gate_proj(x))
        out: torch.Tensor = self.o_proj(gated)
        return out


class MLP(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        hidden, inner = int(config["hidden_size"]), int(config["intermediate_size"])
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)
        if config.get("hidden_activation", "silu") != "silu":
            raise ValueError("Muse Glimmer's MLP is SiLU-gated")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return out


class Layer(nn.Module):
    def __init__(self, config: dict[str, Any], index: int) -> None:
        super().__init__()
        hidden, eps = int(config["hidden_size"]), float(config["rms_norm_eps"])
        post = float(config.get("post_norm_eps", eps))
        self.self_attn = Attention(config, index)
        self.mlp = MLP(config)
        self.input_layernorm = CenteredRMSNorm(hidden, eps)
        self.post_attention_layernorm = CenteredRMSNorm(hidden, post)
        self.pre_feedforward_layernorm = CenteredRMSNorm(hidden, eps)
        self.post_feedforward_layernorm = CenteredRMSNorm(hidden, post)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        states: Sequence[tuple[int, int]],
        blocks: Sequence[tuple[int, int, int]],
        bidirectional: bool,
        packed: PackedAttention | None = None,
        fused: Any = None,
    ) -> torch.Tensor:
        """One layer over a packed row: each state reads itself, each block its state and itself.

        ``fused`` (a ``KernelSet`` with the exact fused kernels) runs the
        norms, residual adds, output gate and SiLU product in them, the same
        bits as the eager ops.
        """
        attn = self.self_attn
        if fused is not None:
            norm = self.input_layernorm
            _, normed = fused("add_rmsnorm")(x, None, norm.plus_one(), norm.eps)
        else:
            normed = self.input_layernorm(x)
        q, k, v = attn.project(normed, cos, sin)
        if packed is not None:
            attended = (
                packed.sliding(q, k, v, attn.scaling)
                if attn.sliding
                else packed.full(q, k, v, bidirectional, attn.scaling)
            )
        else:
            attended = torch.empty_like(q)
            for a, b in states:
                attended[a:b] = attn.state(q[a:b], k[a:b], v[a:b], bidirectional)
            for owner, c, d in blocks:
                a, b = states[owner]
                attended[c:d] = attn.block(
                    q[c:d], k[a:b], v[a:b], k[c:d], v[c:d], bidirectional
                )
        if fused is not None:
            return self._fused_rest(x, normed, attended, fused)
        x = x + self.post_attention_layernorm(attn.output(normed, attended))
        out: torch.Tensor = x + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(x))
        )
        return out

    def _fused_rest(
        self, x: torch.Tensor, normed: torch.Tensor, attended: torch.Tensor, fused: Any
    ) -> torch.Tensor:
        """The eager path from the output gate on, in the fused kernels: each sandwich norm, then the residual
        add with the next norm of the sum in one kernel."""
        attn, mlp = self.self_attn, self.mlp
        add_rmsnorm = fused("add_rmsnorm")
        shape = (1, x.shape[0], attn.heads, attn.head_dim)
        gated = fused("sigmoid_gate")(
            attended.contiguous().view(shape), attn.gate_proj(normed).view(shape)
        )
        norm = self.post_attention_layernorm
        _, post = add_rmsnorm(
            attn.o_proj(gated.view(x.shape[0], -1)), None, norm.plus_one(), norm.eps
        )
        norm = self.pre_feedforward_layernorm
        x, h = add_rmsnorm(x, post, norm.plus_one(), norm.eps)
        act = fused("silu_mul")(mlp.gate_proj(h), mlp.up_proj(h))
        norm = self.post_feedforward_layernorm
        _, post = add_rmsnorm(mlp.down_proj(act), None, norm.plus_one(), norm.eps)
        out: torch.Tensor = x + post
        return out


class MuseGlimmerBackbone(nn.Module):
    """The text model of a ``muse_glimmer`` checkpoint (``model.language_model.*``), state-once when its config's
    ``attention_mode`` names a layout."""

    model_type = "muse_glimmer_text"
    # Branched forwards run the dynamic layout (``Branches``); the static bucket layouts are Qwen3.5's.
    static_layouts = False
    # One position axis: image tokens take the next positions in order (no multimodal RoPE).
    mrope = False

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.kernels: Any = None
        self.layout = str(config.get("attention_mode", CAUSAL))
        if self.layout not in LAYOUTS:
            raise ValueError(
                f"muse_glimmer_text runs the layouts {LAYOUTS}, not {self.layout!r}"
            )
        self.state_once = True
        self.window = (
            int(config["sliding_window"])
            if "sliding_attention" in config["layer_types"]
            else None
        )
        hidden = int(config["hidden_size"])
        self.eps = float(config["rms_norm_eps"])
        self.head_dim = int(
            config.get("head_dim") or hidden // int(config["num_attention_heads"])
        )
        self.embed_tokens = nn.Embedding(int(config["vocab_size"]), hidden)
        self.layers = nn.ModuleList(
            Layer(config, i) for i in range(int(config["num_hidden_layers"]))
        )
        self.norm = ScaledRMSNorm(hidden, self.eps)
        if len(config["layer_types"]) != len(self.layers):
            raise ValueError("layer_types must name every layer")
        self.register_buffer(
            "inv_freq", torch.empty(self.head_dim // 2), persistent=False
        )

    def fuses(self, x: torch.Tensor) -> bool:
        """Whether a BF16 row runs its norms, residual adds, gate and SiLU product in the device's exact fused
        kernels (``accel/triton_gfx942.py``; rows a multiple of 256 wide)."""
        kernels = self.kernels
        return bool(
            kernels is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and int(self.config["hidden_size"]) % 256 == 0
            and all(kernels.has(name) for name in FUSED)
        )

    def computed_buffers(self) -> None:
        """The RoPE inverse frequencies, in FP32 on the CPU, as Transformers computes them."""
        theta = float(self.config["rope_parameters"]["rope_theta"])
        exponents = (
            torch.arange(0, self.head_dim, 2, dtype=torch.float, device="cpu")
            / self.head_dim
        )
        self.inv_freq = 1.0 / (theta**exponents)

    def embed(
        self,
        input_ids: torch.Tensor,
        images: tuple[torch.Tensor, int] | None = None,
        videos: tuple[torch.Tensor, int] | None = None,
        where: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Token embeddings, normed (``MuseGlimmerTextNormedEmbedding``), image features at their placeholders."""
        if videos is not None:
            raise ValueError("Muse Glimmer reads video frames as images")
        embeds = plain_norm(F.embedding(input_ids, self.embed_tokens.weight), self.eps)
        if images is not None:
            features, token = images
            spots = input_ids == token
            if where is not None:
                spots = spots & where
            if int(spots.sum()) != features.shape[0]:
                raise ValueError(
                    f"{int(spots.sum())} image tokens for {features.shape[0]} image features"
                )
            embeds = embeds.masked_scatter(
                spots[..., None].expand_as(embeds), features.to(embeds.dtype)
            )
        return embeds

    def rotary(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin ``[T, d]`` of 1-D positions, computed in FP32 and returned in ``dtype``."""
        freqs = positions.float()[:, None] * self.inv_freq.float()[None, :].to(
            positions.device
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward_branches(
        self,
        embeds: torch.Tensor,
        positions: torch.Tensor,
        branches: Branches | StaticBranches,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Final-norm hidden states ``[1, T, hidden]`` of a packed row of states then blocks (``Branches``)."""
        if not isinstance(branches, Branches):
            raise ValueError("muse_glimmer_text branches in the dynamic layout only")
        x = embeds[0]
        flat = positions.reshape(-1, positions.shape[-1])[0]
        cos, sin = self.rotary(flat, x.dtype)
        bidirectional = self.layout == PREFIX_BIDIR
        states = list(pairwise(branches.cu_states_host))
        base = branches.state_tokens
        blocks = [
            (owner, base + start, base + stop)
            for owner, start, stop in zip(
                branches.owners,
                branches.cu_blocks_host[:-1],
                branches.cu_blocks_host[1:],
                strict=True,
            )
        ]
        packed = (
            PackedAttention(branches, self.window)
            if WINDOWED and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
            else None
        )
        fused = self.kernels if self.fuses(x) else None
        # Each layer runs through its module call: the scheduler stops a forward past its deadline there.
        for layer in self.layers:
            x = layer(x, cos, sin, states, blocks, bidirectional, packed, fused)
        out: torch.Tensor = self.norm(x)[None]
        return out

    def forward_rows(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        states: list[int],
        positions: torch.Tensor,
        padded: bool,
    ) -> torch.Tensor:
        """Each row alone (its first ``states[r]`` tokens its state, the rest one block), right-padded rows."""
        out = torch.zeros_like(embeds)
        lengths: Sequence[int] = attention_mask.sum(1).tolist()
        for row, (count, state) in enumerate(zip(lengths, states, strict=True)):
            length = int(count)
            layout = Branches(
                [state], [length - state], [0], self.layout, embeds.device
            )
            place = torch.arange(length, device=embeds.device)
            out[row, :length] = self.forward_branches(
                embeds[row : row + 1, :length], place[None], layout
            )[0]
        return out
