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
keys its mask allows. A state may also be a ``Context``: an earlier forward
kept its keys and values, so blocks branch from it without its rows.

Three classes run the attention, by device. ``SegmentAttention`` calls PyTorch
once per state and per block (states over ``sliding_window`` in query chunks of
the window, so no score matrix is larger than a chunk's band). On a GPU at half
precision ``PackedAttention`` runs them in a few variable-length flash calls.
Where the device registers the ``branch_attention`` kernel, ``TiledAttention``
runs a layer in one launch that reads every state's keys in place, and the last
layer computes only the rows that are read. Where it registers the exact fused
kernels, a BF16 row runs its norms, rotary embedding, residual adds, output
gate and SiLU product in them, the eager ops' bits. The ``norm_add_rmsnorm``
kernel then runs all that lies between two blocks at once, so a layer hands the
next one its input normed (``Row``), as FP8 codes where every projection is FP8.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from .. import quantized
from .branch import CAUSAL, PREFIX_BIDIR, Branches, Context, StaticBranches
from .branch_lora import BranchLinear
from .branch_tiles import BranchTiles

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
    (every state at least the window long shares one). The keys are the kept
    states', then the row's (``Branches.kept``).
    """

    def __init__(self, branches: Branches, window: int | None) -> None:
        device = branches.device
        self.bidirectional = branches.layout == PREFIX_BIDIR
        self.kept = branches.kept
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
        if not sizes:
            pass
        elif not long:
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
            state = branches.state_keys(owner)
            rows = range(base + start, base + stop)
            reach = (
                -1 if len(state) + len(rows) <= window else min(len(state), window - 1)
            )
            keys = state if reach < 0 else state[len(state) - reach :]
            group = groups.setdefault(reach, ([], [], [], []))
            group[0].extend(rows)
            group[1].extend([*keys, *(self.kept + row for row in rows)])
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

    def __call__(
        self, attn: Attention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        run = self.sliding if attn.sliding else self.full
        return run(q, k, v, attn.scaling)

    def band(self, reach: int, device: torch.device) -> tuple[int, int]:
        """The kernel's ``left`` / ``right`` for blocks that read ``reach`` keys of their state."""
        assert self.window is not None
        if windows_align_at_end(device):
            return self.window - 1, 0
        return self.window - 1 - reach, reach

    def full(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """A full-attention layer: the states both ways or causally, each block over its state's keys and its own."""
        s, first = self.split, self.kept
        causal = not self.bidirectional
        out = torch.empty_like(q)
        if s:
            out[:s] = flash(
                q[:s], k[first:first + s], v[first:first + s], self.cu_states,
                self.cu_states, self.max_state, self.max_state, causal, scale,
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
        own_k, own_v = k[self.kept :], v[self.kept :]
        for rows, cu, longest, windowed in self.state_groups:
            window = (self.window - 1, 0) if windowed else (None, None)
            if rows is None:
                out[:s] = flash(
                    q[:s], own_k[:s], own_v[:s], cu, cu, longest, longest, True, scale,
                    *window,
                )[0]  # fmt: skip
            else:
                out[rows] = flash(
                    q[rows],
                    own_k[rows],
                    own_v[rows],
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


class SegmentAttention:
    """Each state and each block through its own call of PyTorch's attention (the CPU, and FP32)."""

    def __init__(self, branches: Branches) -> None:
        self.bidirectional = branches.layout == PREFIX_BIDIR
        self.states = list(pairwise(branches.cu_states_host))
        self.kept = branches.kept
        base = branches.state_tokens
        self.blocks = [
            (branches.state_keys(owner), base + start, base + stop)
            for owner, start, stop in zip(
                branches.owners,
                branches.cu_blocks_host[:-1],
                branches.cu_blocks_host[1:],
                strict=True,
            )
        ]

    def __call__(
        self, attn: Attention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        own_k, own_v = k[self.kept :], v[self.kept :]
        for a, b in self.states:
            out[a:b] = attn.state(q[a:b], own_k[a:b], own_v[a:b], self.bidirectional)
        for state, c, d in self.blocks:
            keys = slice(state.start, state.stop)
            out[c:d] = attn.block(
                q[c:d], k[keys], v[keys], own_k[c:d], own_v[c:d], self.bidirectional
            )
        return out


class TiledAttention:
    """Every state and block of a layer in one launch of the ``branch_attention`` kernel.

    ``read``: the rows the last layer computes; it then takes their queries
    only (``last``), over the keys of every row.
    """

    def __init__(
        self,
        kernel: Callable[..., torch.Tensor],
        branches: Branches,
        window: int | None,
        read: Sequence[int] | None = None,
    ) -> None:
        self.kernel = kernel
        self.window = window
        self.tiles = BranchTiles(branches, window, kernel.queries, read)  # type: ignore[attr-defined]

    def __call__(
        self,
        attn: Attention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        last: bool = False,
    ) -> torch.Tensor:
        tiles = self.tiles
        if attn.sliding:
            work = tiles.last_sliding if last else tiles.sliding
            return self.kernel(q, k, v, work, attn.scaling, self.window)
        return self.kernel(
            q, k, v, tiles.last_full if last else tiles.full, attn.scaling
        )


@dataclass
class Row:
    """The packed row between two layers: its residual stream, and that stream normed for the next layer where the
    last kernel of the layer before already did (with ``scale``, as FP8 codes and each row's scale).
    """

    x: torch.Tensor
    normed: torch.Tensor | None = None
    scale: torch.Tensor | None = None


@dataclass
class Step:
    """What a layer needs besides its row.

    ``fused`` is a ``KernelSet`` with the exact fused kernels. ``sandwich``
    says the ``norm_add_rmsnorm`` kernel runs between the blocks, and
    ``following`` is then the next layer's input norm. ``codes`` is the FP8
    format its projections read, when all of them are FP8. ``contexts`` holds
    this layer's keys and values of the states kept from earlier forwards, and
    ``keep`` the rows whose keys and values to write for later ones. With
    ``read`` (the last layer, under ``TiledAttention``) every row gives its key
    and value, and only those rows run the rest.
    """

    cos: torch.Tensor
    sin: torch.Tensor
    attention: SegmentAttention | PackedAttention | TiledAttention
    fused: Any = None
    sandwich: bool = False
    following: CenteredRMSNorm | None = None
    codes: torch.dtype | None = None
    contexts: Sequence[tuple[torch.Tensor, torch.Tensor]] = ()
    keep: Sequence[tuple[slice, torch.Tensor, torch.Tensor]] = ()
    read: torch.Tensor | None = None


def bare(projection: nn.Module) -> nn.Module:
    """A projection without its branch adapters."""
    return projection.base if isinstance(projection, BranchLinear) else projection


def products(
    codes: tuple[torch.Tensor, Any], dtype: torch.dtype, *projections: nn.Module
) -> list[torch.Tensor]:
    """Each FP8 projection's product of rows already quantized: their codes and scales (no adapter routed)."""
    return [
        cast(quantized.Float8Linear, bare(p)).product(*codes, dtype)
        for p in projections
    ]


def project(x: torch.Tensor, *projections: nn.Module) -> list[torch.Tensor]:
    """``[projection(x) for projection in projections]``, an FP8 or NVFP4 input quantized once for all of them.

    A projection that branch adapters wrap adapts the product of its base.
    """
    bases = [bare(p) for p in projections]
    return [
        p.adapt(x, product) if isinstance(p, BranchLinear) else product
        for p, product in zip(projections, quantized.project(x, *bases), strict=True)
    ]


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


@dataclass(frozen=True)
class SDPAHeadTiles:
    """Limit simultaneous score elements for queries sharing one KV head."""

    max_scores: int
    # Short rectangular GQA calls can change kernels with fewer heads.
    # Only enabled by a TP worker, never by the native reference.
    block_copies: int = 1

    def __post_init__(self) -> None:
        if self.max_scores <= 0 or self.block_copies not in (1, 2, 4):
            raise ValueError("expected a positive SDPA score budget")

    def width(self, heads: int, area: int) -> int:
        # Keep at least one complete head. Never partition a softmax row.
        while heads > 1 and heads * area > self.max_scores:
            heads = (heads + 1) // 2
        return heads

    def peak_scores(self, heads: int, area: int) -> int:
        # A smaller, untiled call may use more heads than the largest call.
        # One head can also exceed the target all by itself.
        return min(heads * area, max(self.max_scores, area))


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
        self.head_tiles: SDPAHeadTiles | None = None
        bias = bool(config.get("attention_bias", False))
        width = self.heads * self.head_dim
        self.q_proj = nn.Linear(hidden, width, bias=bias)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(width, hidden, bias=bias)
        self.gate_proj = nn.Linear(hidden, width, bias=False)

    def project(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        dtype: torch.dtype,
        step: Step,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Queries ``[T, heads, d]``, keys and values ``[T, kv heads, d]`` and the output gate's logits ``[T, heads *
        d]`` of the normed row ``x`` (FP8 codes with their ``scale``), in ``dtype``; with ``step.read``, the queries
        and the gate of those rows only."""

        def run(rows: torch.Tensor | None, *projections: nn.Module) -> Any:
            at = x if rows is None else x[rows]
            if scale is None:
                return project(at, *projections)
            return products(
                (at, scale if rows is None else scale[rows]), dtype, *projections
            )

        read, fused, cos, sin = step.read, step.fused, step.cos, step.sin
        if read is None:
            q, k, v, gate = run(
                None, self.q_proj, self.k_proj, self.v_proj, self.gate_proj
            )
        else:
            k, v = run(None, self.k_proj, self.v_proj)
            q, gate = run(read, self.q_proj, self.gate_proj)
        q = q.view(-1, self.heads, self.head_dim)
        k = k.view(-1, self.kv_heads, self.head_dim)
        v = v.view(-1, self.kv_heads, self.head_dim)
        tables = (cos, sin) if self.rope else None
        own = tables if read is None or tables is None else (cos[read], sin[read])
        return (
            self.prepared(q, own, self.qk_scale, fused),
            self.prepared(k, tables, None, fused),
            v,
            gate,
        )

    def prepared(
        self,
        x: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor] | None,
        scale: float | None,
        fused: Any,
    ) -> torch.Tensor:
        """Projected heads as attention takes them: normed, scaled (queries) and rotated (layers with RoPE)."""
        if fused is not None and fused.has("head_prep"):
            out: torch.Tensor = fused("head_prep")(x, self.eps, scale, rotary)
            return out
        x = plain_norm(x, self.eps)
        if scale is not None:
            x = x * scale
        if rotary is not None:
            c, s = (table[:, None, :] for table in rotary)
            x = (x * c) + (rotate_half(x) * s)
        return x

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """SDPA of ``q [n, heads, d]`` over ``k`` / ``v [m, kv heads, d]`` -> ``[n, heads, d]``."""
        if self.head_tiles is not None:
            copies = self.head_tiles.block_copies
            if (
                copies > 1
                and mask is None
                and not causal
                and q.shape[0] < k.shape[0]
                and copies * self.heads * q.shape[0] * k.shape[0]
                <= self.head_tiles.max_scores
            ):
                # Independent copies retain the unsharded launch geometry.
                # Each query sees exactly one copy of its own KV head.
                return self._sdpa(
                    q.repeat(1, copies, 1),
                    k.repeat(1, copies, 1),
                    v.repeat(1, copies, 1),
                    mask,
                    causal,
                )[:, : self.heads]
            width = self.head_tiles.width(self.heads, q.shape[0] * k.shape[0])
            if width < self.heads:
                # Each head sees exactly the same keys, positions and mask as
                # before. Assemble in head order without retaining past tiles.
                out = torch.empty_like(q)
                for start in range(0, self.heads, width):
                    end = start + width
                    tile = q[:, start:end].contiguous()
                    out[:, start:end] = self._sdpa(tile, k, v, mask, causal)
                return out
        return self._sdpa(q, k, v, mask, causal)

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        causal: bool,
    ) -> torch.Tensor:
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            attn_mask=None if mask is None else mask[None, None],
            is_causal=causal,
            scale=self.scaling,
            enable_gqa=self.kv_heads != q.shape[1],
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

    def output(self, gate: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.o_proj(
            attended.reshape(gate.shape[0], -1) * torch.sigmoid(gate)
        )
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
        gate, up = project(x, self.gate_proj, self.up_proj)
        out: torch.Tensor = self.down_proj(F.silu(gate) * up)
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

    def forward(self, row: Row, step: Step) -> Row:
        """One layer over a packed row: each state reads itself, each block its state and itself.

        The fused path runs the eager ops' bits but where ``step.sandwich``
        sums a norm's row in another order.
        """
        attn, x, normed, fused = self.self_attn, row.x, row.normed, step.fused
        if normed is None:
            norm = self.input_layernorm
            if fused is not None:
                _, normed = fused("add_rmsnorm")(x, None, norm.plus_one(), norm.eps)
            else:
                normed = norm(x)
        q, k, v, gate = attn.project(normed, row.scale, x.dtype, step)
        for rows, keys, values in step.keep:
            keys.copy_(k[rows])
            values.copy_(v[rows])
        if step.contexts:
            k = torch.cat((*(keys for keys, _ in step.contexts), k))
            v = torch.cat((*(values for _, values in step.contexts), v))
        if step.read is None:
            attended = step.attention(attn, q, k, v)
        else:
            assert isinstance(step.attention, TiledAttention)
            attended = step.attention(attn, q, k, v, last=True)
            x = x[step.read]
        if fused is not None:
            return self._fused_rest(x, gate, attended, step)
        x = x + self.post_attention_layernorm(attn.output(gate, attended))
        return Row(
            x
            + self.post_feedforward_layernorm(
                self.mlp(self.pre_feedforward_layernorm(x))
            )
        )

    def _fused_rest(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        attended: torch.Tensor,
        step: Step,
    ) -> Row:
        """The eager path from the output gate on, in the fused kernels."""
        attn, mlp, fused, codes = self.self_attn, self.mlp, step.fused, step.codes
        tokens = x.shape[0]
        if codes is not None:
            gated = fused("sigmoid_gate_codes")(attended.view(tokens, -1), gate, codes)
            (out,) = products(gated, x.dtype, attn.o_proj)
        else:
            shape = (1, tokens, attn.heads, attn.head_dim)
            product = fused("sigmoid_gate")(
                attended.contiguous().view(shape), gate.view(shape)
            )
            out = attn.o_proj(product.view(tokens, -1))
        x, h, scale = self._between(
            x, out, self.post_attention_layernorm, self.pre_feedforward_layernorm, step
        )
        if codes is not None:
            wide = products((h, scale), x.dtype, mlp.gate_proj, mlp.up_proj)
            (out,) = products(
                fused("silu_mul_codes")(*wide, codes), x.dtype, mlp.down_proj
            )
        else:
            out = mlp.down_proj(
                fused("silu_mul")(*project(h, mlp.gate_proj, mlp.up_proj))
            )
        norm = self.post_feedforward_layernorm
        if step.sandwich and step.following is not None:
            return Row(*self._between(x, out, norm, step.following, step))
        _, post = fused("add_rmsnorm")(out, None, norm.plus_one(), norm.eps)
        return Row(x + post)

    def _between(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        post: CenteredRMSNorm,
        norm: CenteredRMSNorm,
        step: Step,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """A block's output normed and added to the stream, and the sum normed for the next block (``Row``)."""
        weights = post.plus_one(), post.eps, norm.plus_one(), norm.eps
        if step.sandwich:
            row: tuple[torch.Tensor, torch.Tensor, Any] = step.fused(
                "norm_add_rmsnorm"
            )(out, x, *weights, step.codes)
            return row
        add_rmsnorm = step.fused("add_rmsnorm")
        _, added = add_rmsnorm(out, None, *weights[:2])
        hidden, normed = add_rmsnorm(x, added, *weights[2:])
        return hidden, normed, None


class MuseGlimmerBackbone(nn.Module):
    """The text model of a ``muse_glimmer`` checkpoint (``model.language_model.*``), state-once when its config's
    ``attention_mode`` names a layout."""

    model_type = "muse_glimmer_text"
    # Branched forwards run the dynamic layout (``Branches``); the static bucket layouts are Qwen3.5's.
    static_layouts = False
    # One position axis: image tokens take the next positions in order (no multimodal RoPE).
    mrope = False
    # ``forward_branches`` continues states an earlier forward kept, and returns only the rows asked for.
    keeps_contexts = True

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

    def new_context(self, tokens: int, start: int, dtype: torch.dtype) -> Context:
        """Room for a state's keys and values in every layer."""
        attn = cast(Layer, self.layers[0]).self_attn
        shape = (2, len(self.layers), tokens, attn.kv_heads, attn.head_dim)
        held = torch.empty(shape, dtype=dtype, device=self.embed_tokens.weight.device)
        return Context(held[0], held[1], start)

    def tiled(self, x: torch.Tensor) -> Callable[..., torch.Tensor] | None:
        """The one-launch attention kernel where the device registers it and this model's scores fit it."""
        kernels = self.kernels
        name = "branch_attention"
        if (
            kernels is None
            or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16)
            or not kernels.has(name)
        ):
            return None
        kernel: Callable[..., torch.Tensor] = kernels(name)
        # A normed query times a normed key, scaled: at most qk_scale * d / sqrt(d).
        largest = float(self.config["qk_scale_factor"]) * self.head_dim**0.5
        return kernel if kernel.fits(largest) else None  # type: ignore[attr-defined]

    def _codes(self) -> torch.dtype | None:
        """The FP8 format every projection of every layer multiplies, or None when one of them is not FP8."""
        if "_fp8" not in self.__dict__:
            layers = [
                bare(projection)
                for layer in cast("list[Layer]", self.layers)
                for block in (layer.self_attn, layer.mlp)
                for projection in block.children()
            ]
            fp8 = [p for p in layers if isinstance(p, quantized.Float8Linear)]
            self.__dict__["_fp8"] = (
                fp8[0].weight.dtype if len(fp8) == len(layers) else None
            )
        codes: torch.dtype | None = self.__dict__["_fp8"]
        return codes

    def _routed(self) -> bool:
        """Whether this forward routes a branch adapter, whose rows are the packed row's.

        Every layer an adapter wraps shares one route; which layers those are is the adapters' choice.
        """
        if "_route" not in self.__dict__:
            wrapped = (m for m in self.modules() if isinstance(m, BranchLinear))
            self.__dict__["_route"] = next((m.route for m in wrapped), None)
        route = self.__dict__["_route"]
        return route is not None and bool(route.rows or route.forks)

    def forward_branches(
        self,
        embeds: torch.Tensor,
        positions: torch.Tensor,
        branches: Branches | StaticBranches,
        rows: torch.Tensor | None = None,
        contexts: Sequence[Context] = (),
        keep: Sequence[Context | None] = (),
        *,
        allow_packed: bool = True,
    ) -> torch.Tensor:
        """Final-norm hidden states ``[1, T, hidden]`` of a packed row of states then blocks (``Branches``).

        ``rows`` (a host tensor) returns only those rows' (``[1, len(rows),
        hidden]``), and the last layer computes no other where the attention
        runs in tiles.
        ``contexts`` are the layout's kept states; ``keep`` holds, per state of
        the row, the ``Context`` to write it to for later forwards, or None.
        """
        if not isinstance(branches, Branches):
            raise ValueError("muse_glimmer_text branches in the dynamic layout only")
        if [context.tokens for context in contexts] != branches.contexts:
            raise ValueError("the layout continues other contexts")
        x = embeds[0]
        flat = positions.reshape(-1, positions.shape[-1])[0]
        cos, sin = self.rotary(flat, x.dtype)
        kernel = self.tiled(x)
        attention: SegmentAttention | PackedAttention | TiledAttention
        read = None if rows is None else rows.to(x.device)
        routed = self._routed()
        pruned = None if kernel is None or routed else read
        if kernel is not None:
            queries = None if rows is None or pruned is None else rows.tolist()
            attention = TiledAttention(kernel, branches, self.window, queries)
        elif (
            allow_packed
            and WINDOWED
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            attention = PackedAttention(branches, self.window)
        else:
            attention = SegmentAttention(branches)
        fused = self.kernels if self.fuses(x) else None
        sandwich = fused is not None and fused.has("norm_add_rmsnorm")
        # An adapter reads its projection's input itself, so a routed forward keeps the rows in BF16.
        codes = self._codes() if sandwich and not routed else None
        written = [
            (slice(a, b), context)
            for (a, b), context in zip(
                pairwise(branches.cu_states_host), keep, strict=False
            )
            if context is not None
        ]
        row = Row(x)
        last = len(self.layers) - 1
        norms = [layer.input_layernorm for layer in cast("list[Layer]", self.layers)]
        # Each layer runs through its module call: the scheduler stops a forward past its deadline there.
        for index, layer in enumerate(self.layers):
            row = layer(
                row,
                Step(
                    cos,
                    sin,
                    attention,
                    fused,
                    sandwich,
                    norms[index + 1] if index < last else None,
                    codes,
                    [(c.keys[index], c.values[index]) for c in contexts],
                    [(at, c.keys[index], c.values[index]) for at, c in written],
                    pruned if index == last else None,
                ),
            )
        x = row.x
        if read is not None and pruned is None:
            x = x[read]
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
