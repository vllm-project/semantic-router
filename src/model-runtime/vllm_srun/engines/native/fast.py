"""The exact GPU fast path of the native engine: fused decoder layers, lean LoRA and HIP graphs.

Every piece reproduces the eager backbone under BF16 autocast bit for bit (the
parity records compare the result with the released packages' runtime on the
four scored panels), so it runs at the published precision by default:

- **Fused layers.** The element-wise ops of each Qwen3.5 / Qwen3 decoder layer
  run as the accelerator's fused kernels (``FUSED_SLOTS``; ROCm gfx942 Triton),
  which round exactly like the ops they replace. GEMMs, attention and the
  gated-delta kernel are the eager path's. A layer call whose fused kernels
  fail (for example a compiler error on an unusual shape) runs the layer's
  eager forward instead, and the shape is remembered. A Qwen3.5 layer's
  forest forward (``models/forest.py``) fuses the same steps except the
  gated-delta preparation, whose convolution there is ``F.conv1d``.
- **Lean LoRA.** An unmerged LoRA layer with a power-of-two scaling multiplies
  its factors in BF16 (the values autocast uses) with the scaling folded into B
  (exact for a power of two): 5 kernels instead of 9, the same products.
- **Graphs.** The backbone forward of each exact padded shape (rows, padded
  length, whether any row is padded) is captured once as a HIP / CUDA graph on
  the shape's second use and replayed afterwards, with the masks built from the
  host-known row lengths as the eager path builds them (a noncausal backbone's
  as ``noncausal_masks`` builds them, ``NoncausalMasks``). Shapes above
  ``MAX_GRAPH_TOKENS`` padded tokens run eagerly: they are GPU-bound (on
  Eos-0.8B a graph saves 6% at 2,800 tokens and nothing from 11,000), and
  concurrent traffic forms many distinct large shapes whose captures would cost
  several forwards each. Once graph count or captured bytes reaches three
  quarters of its limit, an ordinary new shape must be observed
  ``HOT_CAPTURE_AFTER`` times before capture, so early sparse traffic does not
  immediately consume the remaining capacity. Shapes configured to capture on
  first use keep that contract under pressure.
  Graphs are captured until there are ``MAX_GRAPHS`` of
  them or the captures have taken ``MAX_GRAPH_BYTES`` of device memory or half
  of what was free at the first, whichever is less, or one ran out of memory; after that, new shapes run eagerly. A runner whose callers copy
  an output out before the next forward keeps the inputs and outputs of all its graphs in the same memory
  (``SharedBuffers``). A model
  with gated adapters (``models/gated_lora.py``) keys its graphs by each adapter's row count too. Captured graphs are never destroyed while serving: on ROCm,
  evicting large graphs from the shared memory pool, between large eager
  batches of Index traffic, led to GPU memory access faults. On CUDA the same
  runner also replays Vela 2.0's forest forward (``models/forest.py``) per
  exact forest shape; ROCm keeps forests eager, because an eager forward while
  a forest graph of eight or more Vela-4B layers is alive faults there. A
  split backbone (``vllm_srun.split``) runs one runner per stage
  (``StageGraphs``), each capturing on its own device and within its budget.
"""

from __future__ import annotations

import itertools
import math
import types
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from contextlib import nullcontext
from dataclasses import fields, is_dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

import torch
from torch import nn

from ...accel.kernels import KernelSet
from .models import Backbone
from .models.branch import (
    Branches,
    StaticBranches,
    branch_rule,
    delta_kernel,
    is_branches,
    is_static,
    question_attention,
    question_gated_delta,
    question_inputs,
    question_rule,
)
from .models.common import AllKeys, attention
from .models.forest import Forest, forest_attention, forest_gated_delta
from .models.gated_lora import Gate
from .models.lora import LoRALinear
from .models.packed import Packed, is_packed, packed_rule
from .models.qwen3_5 import noncausal_masks
from .models.recurrence import Memory
from .models.tree import Tree, is_tree, suffix_rule
from .quantized import project

if TYPE_CHECKING:
    from .models.qwen3 import Qwen3Backbone, Qwen3Layer
    from .models.qwen3_5 import (
        GatedAttention,
        GatedDeltaNet,
        Qwen3_5Backbone,
        Qwen3_5Layer,
    )

_Out = TypeVar("_Out")

FUSED_SLOTS: dict[str | None, tuple[str, ...]] = {
    "qwen3": ("add_rmsnorm", "residual_add", "silu_mul", "attn_prep"),
    "qwen3_5_text": (
        "add_rmsnorm",
        "residual_add",
        "silu_mul",
        "attn_prep",
        "gdn_prep",
        "gated_rmsnorm",
        "sigmoid_gate",
    ),
}
MAX_GRAPH_TOKENS = 4096
MAX_GRAPHS = 512
MAX_GRAPH_CANDIDATES = 1 << 16
MAX_GRAPH_BYTES = 4 << 30
# A capture runs its forward in memory the pool may not hold yet: with less than this free, or than an eighth of a
# small device, it is left out.
CAPTURE_ROOM = 2 << 30
CAPTURE_AFTER = 2
# After three quarters of capacity, require four times the reuse evidence.
GRAPH_PRESSURE_DIVISOR = 4
HOT_CAPTURE_AFTER = CAPTURE_AFTER * GRAPH_PRESSURE_DIVISOR
MASK_ALIGN = 16


# ---------------------------------------------------------------------------
# Fused decoder layers
# ---------------------------------------------------------------------------

# Head widths the fused gfx942 kernels are written for.
DENSE_HEAD_DIM = 128
HYBRID_HEAD_DIM = 256
GATED_DELTA_HEAD_DIM = 128


class FusedLayer(Protocol):
    """What ``install_fused`` sets on a decoder layer, besides its ``forward``.

    ``_fused`` holds the prepared weights, ``_fused_forward`` the fused forward
    and ``_fused_failed`` the shapes whose fused call failed; a Qwen3.5 layer's
    ``forward_forest`` and ``forward_questions`` are replaced too.
    """

    _fused: dict[str, Any]
    _fused_forward: Callable[..., torch.Tensor]
    _fused_failed: set[tuple[object, ...]]
    forward_forest: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    forward_questions: Callable[..., torch.Tensor]


def fused_unavailable(backbone: nn.Module, kernels: KernelSet) -> str | None:
    """Why the fused layers cannot run this backbone with these kernels; None when they can."""
    config = cast(Backbone, backbone).config
    model_type = getattr(backbone, "model_type", None)
    slots = FUSED_SLOTS.get(model_type)
    if slots is None:
        return f"no fused layers for {model_type!r}"
    missing = [name for name in slots if not kernels.has(name)]
    if missing:
        return f"kernels missing: {missing}"
    head = (
        config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    )
    checks = {
        "hidden size a multiple of 256": config["hidden_size"] % 256 == 0,
        "SiLU MLP": config.get("hidden_act", "silu") == "silu",
        "no attention bias": not config.get("attention_bias", False),
    }
    if model_type == "qwen3":
        checks["128-wide attention heads"] = head == DENSE_HEAD_DIM
    else:
        checks["256-wide attention heads"] = head == HYBRID_HEAD_DIM
        checks["128-wide gated-delta heads"] = (
            config["linear_key_head_dim"] == GATED_DELTA_HEAD_DIM
            and config["linear_value_head_dim"] == GATED_DELTA_HEAD_DIM
        )
    if model_type == "qwen3":
        checks["an FP32 stream (BF16 Qwen3 norms round differently)"] = (
            cast("Qwen3Backbone", backbone).norm.weight.dtype == torch.float32
        )
    failed = [name for name, ok in checks.items() if not ok]
    return "needs " + ", ".join(failed) if failed else None


def install_fused(backbone: nn.Module) -> int:
    """Run every Qwen3.5 / Qwen3 decoder layer through its fused forward; returns how many layers run fused."""
    count = 0
    for layer in cast(nn.ModuleList, backbone.layers):
        fused = cast(FusedLayer, layer)
        if type(layer).__name__ == "Qwen3_5Layer":
            fused._fused = _prepare_qwen3_5(cast("Qwen3_5Layer", layer))
            fused._fused_forward = types.MethodType(_qwen3_5_forward, layer)
            _install_fused_forest(cast("Qwen3_5Layer", layer))
            _install_fused_questions(cast("Qwen3_5Layer", layer))
        elif type(layer).__name__ == "Qwen3Layer":
            fused._fused = _prepare_qwen3(cast("Qwen3Layer", layer))
            fused._fused_forward = types.MethodType(_qwen3_forward, layer)
        else:
            continue
        fused._fused_failed = set()
        eager = layer.forward

        def forward(
            self: FusedLayer,
            hidden_states: torch.Tensor,
            *args: Any,
            _eager: Callable[..., torch.Tensor] = eager,
        ) -> torch.Tensor:
            return run_fused(self, _eager, hidden_states, *args)

        layer.forward = types.MethodType(forward, layer)
        count += 1
    return count


def _install_fused_forest(layer: Qwen3_5Layer) -> None:
    """Run the layer's forest forward fused where it applies, eagerly otherwise (as ``run_fused``)."""
    eager = layer.forward_forest
    fused: Callable[..., tuple[torch.Tensor, torch.Tensor]] = types.MethodType(
        _qwen3_5_forest, layer
    )

    def forward_forest(
        self: FusedLayer, prefix: torch.Tensor, blocks: torch.Tensor, *args: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = ("forest", tuple(prefix.shape), tuple(blocks.shape))
        if key in self._fused_failed or not fused_applies(prefix):
            return eager(prefix, blocks, *args)
        try:
            return fused(prefix, blocks, *args)
        except torch.OutOfMemoryError:  # as ``run_fused``
            raise
        except RuntimeError:
            self._fused_failed.add(key)
            return eager(prefix, blocks, *args)

    cast(FusedLayer, layer).forward_forest = types.MethodType(forward_forest, layer)


def _install_fused_questions(layer: Qwen3_5Layer) -> None:
    """Run the layer's question passes (``recurrence.py``) fused where it applies, eagerly otherwise (as ``run_fused``)."""
    eager = layer.forward_questions
    fused: Callable[..., torch.Tensor] = types.MethodType(_qwen3_5_questions, layer)

    def forward_questions(
        self: FusedLayer, hidden_states: torch.Tensor, *args: Any
    ) -> torch.Tensor:
        key = ("questions", tuple(hidden_states.shape))
        if key in self._fused_failed or not fused_applies(hidden_states):
            return eager(hidden_states, *args)
        try:
            return fused(hidden_states, *args)
        except torch.OutOfMemoryError:  # as ``run_fused``
            raise
        except RuntimeError:
            if torch.cuda.is_current_stream_capturing():
                raise
            self._fused_failed.add(key)
            return eager(hidden_states, *args)

    cast(FusedLayer, layer).forward_questions = types.MethodType(
        forward_questions, layer
    )


def _prepare_qwen3_5(layer: Qwen3_5Layer) -> dict[str, Any]:
    with torch.no_grad():
        p: dict[str, Any] = {
            "eps": layer.input_layernorm.eps,
            "w1_in": (1.0 + layer.input_layernorm.weight.float()).contiguous(),
            "w1_post": (
                1.0 + layer.post_attention_layernorm.weight.float()
            ).contiguous(),
        }
        if layer.kind == "linear_attention":
            m = layer.linear_attn
            if m.conv1d.bias is not None:
                raise ValueError("the fused gated-delta prep has no convolution bias")
            p.update(
                conv_w=m.conv1d.weight.squeeze(1).float().contiguous(),
                A_log=m.A_log.float().contiguous(),
                dt_bias=m.dt_bias.float().contiguous(),
            )
        else:
            attn = layer.self_attn
            p.update(
                qw1=(1.0 + attn.q_norm.weight.float()).contiguous(),
                kw1=(1.0 + attn.k_norm.weight.float()).contiguous(),
            )
    return p


def _prepare_qwen3(layer: Qwen3Layer) -> dict[str, Any]:
    m = layer.self_attn
    with torch.no_grad():
        return {
            "eps": layer.input_layernorm.variance_epsilon,
            "w_in": layer.input_layernorm.weight.float().contiguous(),
            "w_post": layer.post_attention_layernorm.weight.float().contiguous(),
            "qw": m.q_norm.weight.float().contiguous(),
            "kw": m.k_norm.weight.float().contiguous(),
        }


def fused_applies(hidden_states: torch.Tensor) -> bool:
    """The fused kernels reproduce the eager layer under BF16 autocast on an FP32 or BF16 stream.

    A BF16 stream without autocast (a backbone held in BF16 and run eagerly, as
    Decision 3.0's released runtime runs it) rounds the same way: every op the
    kernels replace already reads and writes BF16 there.
    """
    if not hidden_states.is_cuda:
        return False
    if not torch.is_autocast_enabled("cuda"):
        return hidden_states.dtype == torch.bfloat16
    return (
        hidden_states.dtype in (torch.float32, torch.bfloat16)
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


def run_fused(
    layer: FusedLayer,
    eager: Callable[..., torch.Tensor],
    hidden_states: torch.Tensor,
    *args: Any,
) -> torch.Tensor:
    """The layer's fused forward, or its eager forward where the fused one does not apply or failed."""
    key = tuple(hidden_states.shape)
    if key in layer._fused_failed or not fused_applies(hidden_states):
        return eager(hidden_states, *args)
    try:
        return layer._fused_forward(hidden_states, *args)
    except torch.OutOfMemoryError:
        # The device is full; the kernels are not at fault, and the shape may run again once there is room.
        raise
    except RuntimeError:
        if torch.cuda.is_current_stream_capturing():
            raise
        layer._fused_failed.add(key)
        return eager(hidden_states, *args)


def _residual(
    kernels: KernelSet, hidden: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    """The MLP residual ``hidden + delta`` through the fused add where it applies."""
    if (
        delta.shape == hidden.shape
        and delta.dtype in (torch.bfloat16, torch.float32)
        and delta.is_contiguous()
        and hidden.is_contiguous()
    ):
        out: torch.Tensor = kernels("residual_add")(hidden, delta)
        return out
    return hidden + delta


def _qwen3_5_forward(
    layer: Qwen3_5Layer,
    hidden_states: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    full_mask: torch.Tensor | Tree | Branches | StaticBranches | AllKeys | None,
    linear_mask: torch.Tensor | Tree | Branches | StaticBranches | None,
    kernels: KernelSet,
) -> torch.Tensor:
    p = cast(FusedLayer, layer)._fused
    hidden_states = hidden_states.contiguous()
    # A last layer whose output only these rows are read (``StaticBranches.reading``).
    rows = getattr(full_mask, "readout", None)
    _, normed = kernels("add_rmsnorm")(hidden_states, None, p["w1_in"], p["eps"])
    if layer.kind == "linear_attention":
        delta = _gated_delta(layer.linear_attn, p, normed, linear_mask, kernels, rows)
    else:
        delta = _gated_attention(
            layer.self_attn, p, normed, rotary, full_mask, kernels, rows
        )
    if rows is not None:
        hidden_states = hidden_states[:, rows].contiguous()
    hidden, normed = kernels("add_rmsnorm")(
        hidden_states, delta.contiguous(), p["w1_post"], p["eps"]
    )
    mlp = layer.mlp
    act = kernels("silu_mul")(*project(normed, mlp.gate_proj, mlp.up_proj))
    return _residual(kernels, hidden, mlp.down_proj(act))


def _qwen3_5_questions(
    layer: Qwen3_5Layer,
    hidden_states: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    branches: Branches | StaticBranches,
    memory: Memory,
    kernels: KernelSet,
) -> torch.Tensor:
    """``Qwen3_5Layer.forward_questions`` with the kernels ``_qwen3_5_forward`` runs."""
    p = cast(FusedLayer, layer)._fused
    hidden_states = hidden_states.contiguous()
    _, normed = kernels("add_rmsnorm")(hidden_states, None, p["w1_in"], p["eps"])
    if layer.kind == "linear_attention":
        delta = _question_gated_delta(
            layer.linear_attn, p, normed, branches, memory, kernels
        )
    else:
        delta = _gated_attention(
            layer.self_attn, p, normed, rotary, branches, kernels, memory=memory
        )
    hidden, normed = kernels("add_rmsnorm")(
        hidden_states, delta.contiguous(), p["w1_post"], p["eps"]
    )
    mlp = layer.mlp
    act = kernels("silu_mul")(*project(normed, mlp.gate_proj, mlp.up_proj))
    return _residual(kernels, hidden, mlp.down_proj(act))


def _qwen3_5_forest(
    layer: Qwen3_5Layer,
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    rotary: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    forest: Forest,
    kernels: KernelSet,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``Qwen3_5Layer.forward_forest`` with fused norms, residuals, MLP gates, attention prep and gates."""
    p = cast(FusedLayer, layer)._fused
    prefix, blocks = prefix.contiguous(), blocks.contiguous()
    normed_prefix, normed_blocks = [
        kernels("add_rmsnorm")(x, None, p["w1_in"], p["eps"])[1]
        for x in (prefix, blocks)
    ]
    if layer.kind == "linear_attention":
        m = layer.linear_attn
        mixed = forest_gated_delta(
            m,
            normed_prefix,
            normed_blocks,
            forest,
            kernels,
            norm=lambda core, z: kernels("gated_rmsnorm")(
                core.contiguous(),
                z.contiguous(),
                m.norm.weight,
                m.norm.variance_epsilon,
            ),
        )
    else:
        mixed = forest_attention(
            layer.self_attn,
            normed_prefix,
            normed_blocks,
            *rotary,
            forest,
            project=lambda m, h, table: _forest_projection(m, p, h, table, kernels),
            gate=lambda m, out, gate: m.o_proj(
                kernels("sigmoid_gate")(out.transpose(1, 2), gate)
            ),
        )
    out = []
    for stream, delta in zip((prefix, blocks), mixed, strict=True):
        hidden, normed_post = kernels("add_rmsnorm")(
            stream, delta.contiguous(), p["w1_post"], p["eps"]
        )
        mlp = layer.mlp
        act = kernels("silu_mul")(*project(normed_post, mlp.gate_proj, mlp.up_proj))
        out.append(_residual(kernels, hidden, mlp.down_proj(act)))
    return out[0], out[1]


def _forest_projection(
    m: GatedAttention,
    p: dict[str, Any],
    h: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    kernels: KernelSet,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``forest.project_attention`` through ``attn_prep``; the gate stays a view of the q projection."""
    rows, length, _ = h.shape
    hd = m.head_dim
    qp, kp, vp = project(h, m.q_proj, m.k_proj, m.v_proj)
    cos, sin = (t.contiguous() for t in rotary)
    heads = qp.shape[-1] // (2 * hd)
    kv_heads = kp.shape[-1] // hd
    q, k = kernels("attn_prep")(
        qp, kp, p["qw1"], p["kw1"], cos, sin, heads, kv_heads, hd, m.q_norm.eps
    )
    v = vp.view(rows, length, kv_heads, hd).transpose(1, 2)
    return q, k, v, qp.view(rows, length, heads, 2 * hd)[..., hd:]


def _tree_gated_delta(
    m: GatedDeltaNet,
    p: dict[str, Any],
    normed: torch.Tensor,
    tree: Tree,
    kernels: KernelSet,
) -> torch.Tensor:
    """``tree.tree_gated_delta`` with the fused kernels: the prefix from a zero state, every suffix from the
    prefix-end state with its convolution window starting in the prefix (rows ``[prefix tail | suffix]``,
    whose first outputs are dropped)."""
    _, length, _ = normed.shape
    pre, n, window = tree.prefix, len(tree.lengths), m.conv_kernel_size
    mixed, z, b, a = project(
        normed, m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a
    )
    args = (p["conv_w"], p["A_log"], p["dt_bias"], m.num_k_heads, m.head_k_dim)

    def rows(x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [x[:, pre - (window - 1) : pre].expand(n, -1, -1), tree.rows(x[0, pre:])],
            dim=1,
        )

    def packed(x: torch.Tensor) -> torch.Tensor:
        return tree.packed(x[:, window - 1 :])[None]

    prep = kernels("gdn_prep")
    hq, hk, hv, hg, hbeta = prep(
        mixed[:, :pre].contiguous(),
        b[:, :pre].contiguous(),
        a[:, :pre].contiguous(),
        *args,
    )
    sq, sk, sv, sg, sbeta = (
        packed(x) for x in prep(rows(mixed), rows(b), rows(a), *args)
    )
    repeat = m.num_v_heads // m.num_k_heads
    if repeat > 1:
        hq, hk, sq, sk = (x.repeat_interleave(repeat, dim=2) for x in (hq, hk, sq, sk))
    rule = kernels("chunk_gated_delta_rule")
    out_prefix, state = rule(
        hq, hk, hv, g=hg, beta=hbeta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )  # fmt: skip
    start = state.expand(n, *state.shape[1:]).contiguous()
    out_suffix = suffix_rule(rule, tree, sq, sk, sv, sg, sbeta, start)
    core = torch.cat([out_prefix, out_suffix], dim=1)
    out = kernels("gated_rmsnorm")(
        core.reshape(-1, m.head_v_dim).contiguous(),
        z.reshape(-1, m.head_v_dim).contiguous(),
        m.norm.weight,
        m.norm.variance_epsilon,
    )
    projected: torch.Tensor = m.out_proj(out.reshape(1, length, -1))
    return projected


def _branch_gated_delta(
    m: GatedDeltaNet,
    p: dict[str, Any],
    normed: torch.Tensor,
    branches: Branches | StaticBranches,
    kernels: KernelSet,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``branch.branch_gated_delta`` with the fused kernels: the gated-delta preparation reads the gapped rows
    (every block after its state's last inputs) and keeps the packed ones; with ``rows``, the gated norm and
    output projection of those rows only."""
    _, length, _ = normed.shape
    window = m.conv_kernel_size
    mixed, z, b, a = project(
        normed, m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a
    )
    if branches.memory is not None:
        branches.memory.leads = branches.block_leads(mixed, window)
    if branches.keeper is not None:
        branches.keeper.inputs(mixed, window)
    prep = kernels("gdn_prep")
    args = (p["conv_w"], p["A_log"], p["dt_bias"], m.num_k_heads, m.head_k_dim)
    segments = getattr(prep, "segments", None)
    if segments is not None and is_static(branches):
        # The prep's segmented form reads each block's first taps in its state: no gap layout copies.
        q, k, v, g, beta = segments(
            mixed.contiguous(),
            b.contiguous(),
            a.contiguous(),
            *args,
            branches.regions(window),
            None if branches.past is None else branches.past.leads,
        )
    else:
        q, k, v, g, beta = (
            branches.ungapped(x, window)
            for x in prep(
                branches.gapped(mixed, window).contiguous(),
                branches.gapped(b, window).contiguous(),
                branches.gapped(a, window).contiguous(),
                *args,
            )
        )
    repeat = m.num_v_heads // m.num_k_heads
    if repeat > 1:
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
    core = branch_rule(delta_kernel(kernels, branches), branches, q, k, v, g, beta)
    if rows is not None:
        core, z, length = core[:, rows], z[:, rows], len(rows)
    out = kernels("gated_rmsnorm")(
        core.reshape(-1, m.head_v_dim).contiguous(),
        z.reshape(-1, m.head_v_dim).contiguous(),
        m.norm.weight,
        m.norm.variance_epsilon,
    )
    projected: torch.Tensor = m.out_proj(out.reshape(1, length, -1))
    return projected


def _question_gated_delta(
    m: GatedDeltaNet,
    p: dict[str, Any],
    normed: torch.Tensor,
    branches: Branches | StaticBranches,
    memory: Memory,
    kernels: KernelSet,
) -> torch.Tensor:
    """``branch.question_gated_delta`` with the fused kernels: the gated-delta preparation reads every block after
    its state's last convolution inputs, whose own outputs are dropped before the rule.
    """
    if not _prepares(kernels):
        return question_gated_delta(m, normed, branches, memory, kernels)
    _, length, _ = normed.shape
    window = m.conv_kernel_size
    mixed, z, b, a = project(
        normed, m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a
    )
    gapped = question_inputs(branches, memory, mixed, window)
    # The rule reads no gate of a lead row, so those rows are zeros.
    blank = b.new_zeros((1, gapped.shape[1] - length, b.shape[-1]))
    q, k, v, g, beta = (
        branches.questions_ungapped(x, window)
        for x in kernels("gdn_prep")(
            gapped.contiguous(),
            branches.questions_gapped(blank, b, window).contiguous(),
            branches.questions_gapped(blank, a, window).contiguous(),
            p["conv_w"], p["A_log"], p["dt_bias"], m.num_k_heads, m.head_k_dim,
        )
    )  # fmt: skip
    repeat = m.num_v_heads // m.num_k_heads
    if repeat > 1:
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
    core = question_rule(
        delta_kernel(kernels, branches), branches, q, k, v, g, beta, memory
    )
    out = kernels("gated_rmsnorm")(
        core.reshape(-1, m.head_v_dim).contiguous(),
        z.reshape(-1, m.head_v_dim).contiguous(),
        m.norm.weight,
        m.norm.variance_epsilon,
    )
    projected: torch.Tensor = m.out_proj(out.reshape(1, length, -1))
    return projected


def _packed_gated_delta(
    m: GatedDeltaNet,
    p: dict[str, Any],
    normed: torch.Tensor,
    packed: Packed,
    kernels: KernelSet,
) -> torch.Tensor:
    """``packed.packed_gated_delta`` with the fused kernels: ``gdn_prep`` over the gapped rows.

    The projections feeding the convolution have no bias, so the zero rows
    ``gapped`` puts before every row stay zero through them; their outputs are
    dropped before the delta rule.
    """
    _, length, _ = normed.shape
    window = m.conv_kernel_size
    gapped = packed.gapped(normed, window)
    q, k, v, g, beta = (
        packed.ungapped(x, window)
        for x in kernels("gdn_prep")(
            m.in_proj_qkv(gapped).contiguous(), m.in_proj_b(gapped).contiguous(),
            m.in_proj_a(gapped).contiguous(), p["conv_w"], p["A_log"], p["dt_bias"],
            m.num_k_heads, m.head_k_dim,
        )
    )  # fmt: skip
    # in_proj_z reads the ungapped rows, so it cannot share in_proj_qkv's quantization here
    z = m.in_proj_z(normed)
    repeat = m.num_v_heads // m.num_k_heads
    if repeat > 1:
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
    core = packed_rule(kernels("chunk_gated_delta_rule"), packed, q, k, v, g, beta)
    out = kernels("gated_rmsnorm")(
        core.reshape(-1, m.head_v_dim).contiguous(),
        z.reshape(-1, m.head_v_dim).contiguous(),
        m.norm.weight,
        m.norm.variance_epsilon,
    )
    projected: torch.Tensor = m.out_proj(out.reshape(1, length, -1))
    return projected


def _prepares(kernels: KernelSet) -> bool:
    """Whether ``gdn_prep`` fuses the convolution the model runs (its released one can be a kernel variant)."""
    conv = kernels.select("causal_conv1d").variant
    return conv is None or (
        kernels.has("gdn_prep") and kernels.select("gdn_prep").variant == conv
    )


def _gated_delta(
    m: GatedDeltaNet,
    p: dict[str, Any],
    normed: torch.Tensor,
    mask: torch.Tensor | Tree | Branches | StaticBranches | Packed | None,
    kernels: KernelSet,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _prepares(kernels):
        # The model's released convolution (a kernel variant) is not what gdn_prep fuses.
        eager: torch.Tensor = m(normed, mask, kernels)
        return eager if rows is None else eager[:, rows]
    if is_tree(mask):
        return _tree_gated_delta(m, p, normed, mask, kernels)
    if is_branches(mask):
        return _branch_gated_delta(m, p, normed, mask, kernels, rows)
    if is_packed(mask):
        return _packed_gated_delta(m, p, normed, mask, kernels)
    if mask is not None:
        normed = (normed * mask[:, :, None]).to(normed.dtype)
    batch, length, _ = normed.shape
    mixed, z, b, a = project(
        normed, m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a
    )
    q, k, v, g, beta = kernels("gdn_prep")(
        mixed.contiguous(), b.contiguous(), a.contiguous(), p["conv_w"], p["A_log"], p["dt_bias"],
        m.num_k_heads, m.head_k_dim,
    )  # fmt: skip
    repeat = m.num_v_heads // m.num_k_heads
    if repeat > 1:
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
    core, _ = kernels("chunk_gated_delta_rule")(
        q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
    )  # fmt: skip
    out = kernels("gated_rmsnorm")(
        core.reshape(-1, m.head_v_dim).contiguous(),
        z.reshape(-1, m.head_v_dim).contiguous(),
        m.norm.weight,
        m.norm.variance_epsilon,
    )
    projected: torch.Tensor = m.out_proj(out.reshape(batch, length, -1))
    return projected


def _gated_attention(
    m: GatedAttention,
    p: dict[str, Any],
    normed: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor | Tree | Branches | StaticBranches | AllKeys | None,
    kernels: KernelSet,
    rows: torch.Tensor | None = None,
    memory: Memory | None = None,
) -> torch.Tensor:
    """The layer's attention; with ``memory``, a question pass over the block rows of ``mask``, a branched layout."""
    batch, length, _ = normed.shape
    hd = m.head_dim
    qp, kp, vp = project(normed, m.q_proj, m.k_proj, m.v_proj)
    cos, sin = (t.contiguous() for t in rotary)
    heads = qp.shape[-1] // (2 * hd)
    kv_heads = kp.shape[-1] // hd
    q, k = kernels("attn_prep")(
        qp, kp, p["qw1"], p["kw1"], cos, sin, heads, kv_heads, hd, m.q_norm.eps
    )
    v = vp.view(batch, length, kv_heads, hd).transpose(1, 2)
    if memory is not None:
        assert is_branches(mask)
        out = question_attention(
            q, k, v, mask, memory, groups=m.groups, scaling=m.scaling
        )
    else:
        out = attention(kernels, q, k, v, mask, groups=m.groups, scaling=m.scaling)
    gate = qp.view(batch, length, heads, 2 * hd)[..., hd:]
    if rows is not None:
        out, gate = out[:, rows], gate[:, rows]
    gated: torch.Tensor = m.o_proj(kernels("sigmoid_gate")(out, gate))
    return gated


def _qwen3_forward(
    layer: Qwen3Layer,
    hidden_states: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor | Tree | None,
    kernels: KernelSet,
) -> torch.Tensor:
    p = cast(FusedLayer, layer)._fused
    hidden_states = hidden_states.contiguous()
    _, normed = kernels("add_rmsnorm")(hidden_states, None, p["w_in"], p["eps"])
    m = layer.self_attn
    batch, length, _ = normed.shape
    hd = m.head_dim
    qp, kp, vp = project(normed, m.q_proj, m.k_proj, m.v_proj)
    cos, sin = (t.contiguous() for t in rotary)
    heads = qp.shape[-1] // hd
    kv_heads = kp.shape[-1] // hd
    q, k = kernels("attn_prep")(
        qp, kp, p["qw"], p["kw"], cos, sin, heads, kv_heads, hd, m.q_norm.variance_epsilon,
        gated=False, zero_centred=False,
    )  # fmt: skip
    v = vp.view(batch, length, kv_heads, hd).transpose(1, 2)
    out = attention(kernels, q, k, v, mask, groups=m.groups, scaling=m.scaling)
    delta = m.o_proj(out.reshape(batch, length, -1).contiguous())
    hidden, normed = kernels("add_rmsnorm")(
        hidden_states, delta.contiguous(), p["w_post"], p["eps"]
    )
    mlp = layer.mlp
    act = kernels("silu_mul")(*project(normed, mlp.gate_proj, mlp.up_proj))
    return _residual(kernels, hidden, mlp.down_proj(act))


# ---------------------------------------------------------------------------
# Lean LoRA
# ---------------------------------------------------------------------------


def install_lean_lora(backbone: nn.Module) -> dict[str, int]:
    """The lean forward for every LoRA layer whose scaling is a power of two and whose base is BF16."""
    linear = torch.nn.functional.linear
    lean = kept = 0
    for module in backbone.modules():
        if not isinstance(module, LoRALinear):
            continue
        weights = _lean_weights(module)
        if weights is None:
            kept += 1
            continue
        base, factor_a, factor_b, bias = weights
        original = module.forward

        def forward(
            x: torch.Tensor,
            _w: torch.Tensor = base,
            _a: torch.Tensor = factor_a,
            _b: torch.Tensor = factor_b,
            _bias: torch.Tensor | None = bias,
            _original: Callable[[torch.Tensor], torch.Tensor] = original,
        ) -> torch.Tensor:
            if not (x.is_cuda and torch.is_autocast_enabled("cuda")):
                return _original(x)
            xb = x.to(torch.bfloat16)
            return linear(xb, _w, _bias) + linear(linear(xb, _a), _b)

        cast(nn.Module, module).forward = forward
        lean += 1
    return {"lean": lean, "kept": kept}


def _lean_weights(
    module: LoRALinear,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    base = module.base_layer
    scaling = float(module.scaling)
    if (
        base.weight.dtype != torch.bfloat16
        or scaling <= 0
        or not math.log2(scaling).is_integer()
    ):
        return None
    if base.bias is not None and base.bias.dtype != torch.bfloat16:
        return None
    with torch.no_grad():
        factor_a = module.lora_A.weight.detach().to(torch.bfloat16)
        rounded_b = module.lora_B.weight.detach().to(torch.bfloat16)
        factor_b = (rounded_b.float() * scaling).to(torch.bfloat16)
        if not torch.equal(factor_b.float(), rounded_b.float() * scaling):
            return None
    return base.weight, factor_a, factor_b, base.bias


# ---------------------------------------------------------------------------
# Host-built masks and graphs
# ---------------------------------------------------------------------------


class Masks:
    """The masks the eager backbone builds for a right-padded batch, from host-known padding.

    Unpadded: no mask for either layer type (SDPA runs causal; the gated-delta
    layers skip their padding multiply). Padded: the 2D mask for the gated-delta
    layers and, for full attention, the [B, 1, T, T] causal-and-key-valid mask in
    the form SDPA turns the eager boolean mask into: BF16 (the autocast query
    dtype), 0 where allowed and -inf elsewhere, its rows padded to a multiple of
    ``MASK_ALIGN`` so the memory-efficient kernel needs no re-padding.

    No mask is kept for the next forward: a [T, T] mask per length can fill the
    device, and one that a captured graph reads could never be freed.
    """

    def build(
        self, attention_mask: torch.Tensor, padded: bool
    ) -> dict[str, torch.Tensor | AllKeys | None]:
        if not padded:
            return {"full": None, "linear": None}
        length = attention_mask.shape[1]
        causal = torch.ones(
            length, length, dtype=torch.bool, device=attention_mask.device
        ).tril()
        allowed = causal[None, None] & attention_mask.bool()[:, None, None, :]
        stride = -(-length // MASK_ALIGN) * MASK_ALIGN
        additive = torch.zeros(
            attention_mask.shape[0],
            1,
            length,
            stride,
            dtype=torch.bfloat16,
            device=attention_mask.device,
        )[..., :length]
        return {
            "full": additive.masked_fill_(allowed.logical_not(), float("-inf")),
            "linear": attention_mask,
        }


class NoncausalMasks(Masks):
    """The masks of a noncausal backbone (``noncausal_masks``) from host-known padding.

    Both are read from the attention mask on the device without a read-back, so
    a graph captures them: the full-attention key mask is given to rows of up to
    ``unmasked_above`` tokens (always when None), and the gated-delta layers get
    the 2D mask only when the batch is padded. Graphs hold at most
    ``MAX_GRAPH_TOKENS`` tokens, so a threshold no lower keeps every captured
    shape and its eager runs on the key mask.
    """

    def __init__(self, unmasked_above: int | None = None):
        self.unmasked_above = unmasked_above

    def build(
        self, attention_mask: torch.Tensor, padded: bool
    ) -> dict[str, torch.Tensor | AllKeys | None]:
        full, linear = noncausal_masks(attention_mask, padded, self.unmasked_above)
        return {"full": full, "linear": linear}


class Filled(Protocol):
    """An input that is written where the forward reads it, not built first and copied (``static_segments.Copies``)."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    def into(self, target: torch.Tensor) -> None:
        """Write it into a graph's static input, whatever that held."""

    def fresh(self) -> torch.Tensor:
        """It as a tensor of its own."""


def fresh(value: torch.Tensor | Filled) -> torch.Tensor:
    return value if isinstance(value, torch.Tensor) else value.fresh()


class SharedBuffers:
    """Device memory in which every graph of a runner has its inputs and leaves its outputs. No two replays run at
    once, so none needs memory of its own: a kept state's keys and values are the most of what a graph would hold.
    One buffer per place and dtype, a larger one once a shape needs it; a graph keeps those it was captured with.
    """

    def __init__(self) -> None:
        self.buffers: dict[Hashable, torch.Tensor] = {}

    def take(
        self,
        place: Hashable,
        shape: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        make: Callable[..., torch.Tensor] = torch.zeros,
    ) -> torch.Tensor:
        """The buffer of ``place`` as a tensor of ``shape``; ``make`` allocates one that is missing or too small."""
        count = math.prod(shape)
        held = self.buffers.get((place, dtype))
        if held is None or held.numel() < count:
            size = 1 << max(0, count - 1).bit_length()
            held = self.buffers[place, dtype] = make(size, dtype=dtype, device=device)
        return held[:count].view(*shape)

    def input(self, place: int, value: torch.Tensor | Filled) -> torch.Tensor:
        """A graph's static input that holds ``value``."""
        target = self.take(("in", place), value.shape, value.dtype, value.device)
        if isinstance(value, torch.Tensor):
            target.copy_(value)
        else:
            value.into(target)
        return target

    def outputs(self, value: _Out, place: tuple[Hashable, ...] = ("out",)) -> _Out:
        """``value`` with every tensor in it (of a tuple, a dict or a dataclass) copied to its buffer: part of the graph
        that is being captured, whose own memory for them the next capture may then use.
        """
        found: Any = value
        if isinstance(value, torch.Tensor):
            found = self.take(
                place, value.shape, value.dtype, value.device, torch.empty
            )
            found.copy_(value)
        elif isinstance(value, tuple):
            found = tuple(self.outputs(v, (*place, i)) for i, v in enumerate(value))
        elif isinstance(value, dict):
            found = {k: self.outputs(v, (*place, k)) for k, v in value.items()}
        elif is_dataclass(value) and not isinstance(value, type):
            parts = {f.name: getattr(value, f.name) for f in fields(value)}
            found = replace(
                value, **{k: self.outputs(v, (*place, k)) for k, v in parts.items()}
            )
        return cast(_Out, found)


class Graphs:
    """Graphs of the backbone forward per exact padded shape (see the module docstring)."""

    def __init__(
        self,
        backbone: nn.Module,
        masks: Masks,
        *,
        capture_after: int = CAPTURE_AFTER,
        hot_capture_after: int = HOT_CAPTURE_AFTER,
        max_graphs: int = MAX_GRAPHS,
        max_tokens: int = MAX_GRAPH_TOKENS,
        max_bytes: int = MAX_GRAPH_BYTES,
        first_capture_tokens: int = 0,
        shared: bool = False,
        share: float = 0.5,
        gate: Gate | None = None,
    ):
        """A shape of at most ``first_capture_tokens`` tokens is captured the first time it runs,
        others on use ``capture_after`` or, under pressure, ``hot_capture_after``.
        With ``shared`` the graphs have their inputs and outputs in the
        same memory (``SharedBuffers``): an output holds until the next forward of any shape, not only of its own.
        ``share`` is the part of the memory free at the first capture that all of them may take.
        With ``gate``, forwards with the same adapters on as many rows replay graphs of their own, which read
        the gated rows from buffers.
        """
        self.backbone = backbone
        self.gate = gate
        self.first_capture_tokens = first_capture_tokens
        self.masks = masks
        self.capture_after = capture_after
        self.hot_capture_after = max(capture_after, hot_capture_after)
        self.max_graphs = max_graphs
        self.max_tokens = max_tokens
        self.max_bytes = max_bytes
        self.share = share
        self.graphs: dict[Hashable, dict[str, Any]] = {}
        # Captures that failed midway: destroying a graph has led to memory access faults on ROCm.
        self.broken: list[Any] = []
        self.seen: OrderedDict[Hashable, int] = OrderedDict()
        self.failed: set[Hashable] = set()
        self.budget: int | None = None
        self.spent = 0
        self.shared = SharedBuffers() if shared else None
        self.pool: Any = None
        self.stream: Any = None
        self.stats = {
            "lookups": 0,
            "misses": 0,
            "captures": 0,
            "replays": 0,
            "eager": 0,
            "failed": 0,
        }
        self.eager_reasons = {
            "warmup": 0,
            "pressure": 0,
            "too_large": 0,
            "not_inference": 0,
            "capture_failed": 0,
            "full": 0,
        }

    def __call__(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lengths: list[int]
    ) -> torch.Tensor:
        rows, length = input_ids.shape
        padded = any(n != length for n in lengths)
        gate = self.gate
        groups = gate.indices(rows, input_ids.device) if gate is not None else ()
        key = self._key(rows, length, padded, groups)
        if gate is None or not groups:
            return self.run(
                key,
                (input_ids, attention_mask),
                lambda ids, mask: self.eager(ids, mask, padded),
                rows * length,
            )

        names = [name for name, _ in groups]

        def gated(
            ids: torch.Tensor, mask: torch.Tensor, *held: torch.Tensor
        ) -> torch.Tensor:
            with gate.holding(tuple(zip(names, held, strict=True))):
                return self.eager(ids, mask, padded)

        return self.run(
            key,
            (input_ids, attention_mask, *(index for _, index in groups)),
            gated,
            rows * length,
        )

    @staticmethod
    def _key(
        rows: int,
        length: int,
        padded: bool,
        groups: Sequence[tuple[str, torch.Tensor]],
    ) -> Hashable:
        shape = (rows, length, padded)
        return (*shape, tuple((n, len(i)) for n, i in groups)) if groups else shape

    def admits_rows(self, rows: int, length: int, padded: bool) -> bool:
        """``admits`` for padded rows of this shape with the adapters the gate has on."""
        groups = self.gate.indices(rows, torch.device("cpu")) if self.gate else ()
        return self.admits(self._key(rows, length, padded, groups), rows * length)

    def run(
        self,
        key: Hashable,
        inputs: tuple[torch.Tensor | Filled, ...],
        body: Callable[..., _Out],
        tokens: int,
    ) -> _Out:
        """``body(*inputs)``, replayed from the graph of ``key`` once captured (the module docstring)."""
        self.stats["lookups"] += 1
        entry = self.graphs.get(key)
        if entry is None:
            self.stats["misses"] += 1
            if key in self.failed:
                return self._run_eager("capture_failed", inputs, body)
            if tokens > self.max_tokens:
                return self._run_eager("too_large", inputs, body)
            if not torch.is_inference_mode_enabled():
                return self._run_eager("not_inference", inputs, body)
            # Evict only the oldest candidate evidence, never a captured graph.
            observed = self.seen.pop(key, 0) + 1
            self.seen[key] = observed
            if len(self.seen) > MAX_GRAPH_CANDIDATES:
                self.seen.popitem(last=False)
            pressure = self._under_pressure()
            if tokens <= self.first_capture_tokens:
                needed = 1
            elif pressure:
                needed = self.hot_capture_after
            else:
                needed = self.capture_after
            if observed < needed:
                reason = "pressure" if pressure else "warmup"
                return self._run_eager(reason, inputs, body)
            failures = self.stats["failed"]
            entry = self._capture(key, inputs, body)
            self.seen.pop(key, None)
            if entry is None:
                reason = "capture_failed" if self.stats["failed"] > failures else "full"
                return self._run_eager(reason, inputs, body)
        for static, value in zip(entry["inputs"], inputs, strict=True):
            if isinstance(value, torch.Tensor):
                static.copy_(value)
            else:
                value.into(static)
        entry["graph"].replay()
        self.stats["replays"] += 1
        output: _Out = entry["output"]
        return output

    def admits(self, key: Hashable, tokens: int) -> bool:
        """Whether ``run`` replays ``key`` or may still capture it: not failed, small enough, room left."""
        return key in self.graphs or (
            key not in self.failed
            and tokens <= self.max_tokens
            and len(self.graphs) < self.max_graphs
            and not self.eager_reasons["full"]
        )

    def _under_pressure(self) -> bool:
        """Whether ordinary captures have crossed three quarters of a hard limit.

        Caches smaller than four graphs have no count-based reserve. The byte
        budget is fixed from free memory at the first capture; until then only
        graph count contributes to pressure.
        """
        graph_margin = self.max_graphs // GRAPH_PRESSURE_DIVISOR
        if graph_margin and len(self.graphs) >= self.max_graphs - graph_margin:
            return True
        if self.budget is None:
            return False
        byte_margin = self.budget // GRAPH_PRESSURE_DIVISOR
        return bool(byte_margin and self.spent >= self.budget - byte_margin)

    def _run_eager(
        self,
        reason: str,
        inputs: tuple[torch.Tensor | Filled, ...],
        body: Callable[..., _Out],
    ) -> _Out:
        self.stats["eager"] += 1
        self.eager_reasons[reason] += 1
        return body(*map(fresh, inputs))

    def eager(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, padded: bool
    ) -> torch.Tensor:
        hidden: torch.Tensor = self.backbone(
            input_ids, attention_mask, masks=self.masks.build(attention_mask, padded)
        )
        return hidden

    def _capture(
        self,
        key: Hashable,
        inputs: tuple[torch.Tensor | Filled, ...],
        body: Callable[..., object],
    ) -> dict[str, Any] | None:
        budget = self.max_bytes if self.budget is None else self.budget
        if len(self.graphs) >= self.max_graphs or self.spent >= budget:
            return None
        # A graph costs far more than its output. torch.cuda.graph empties the
        # allocator's cache when a capture begins, so with the cache emptied before
        # and after it, the device memory a capture takes is what the graph holds.
        # Growth of the cache between captures belongs to eager forwards.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        device = inputs[0].device
        free, total = torch.cuda.mem_get_info(device)
        if self.budget is None:
            # What the graphs leave free is for eager forwards, on a shared card for others' too.
            self.budget = min(self.max_bytes, int(free * self.share))
        if free < min(CAPTURE_ROOM, total // 8):
            self.failed.add(
                key
            )  # this shape stays eager; asking again each time would cost as much
            return None
        shared, graph = self.shared, None
        try:
            if shared is not None:
                static = tuple(shared.input(i, value) for i, value in enumerate(inputs))
            else:
                static = tuple(
                    value.clone() if isinstance(value, torch.Tensor) else value.fresh()
                    for value in inputs
                )
            # One capture stream: BLAS keeps a workspace per stream, so a new stream per
            # capture would leave a workspace behind for every graph. A shape captured
            # after an eager use has already compiled and tuned its kernels, so only the
            # stream's first capture (or a first-use capture) runs the forward beforehand.
            first_use = self.capture_after <= 1 or self.seen.get(key, 0) <= 1
            warmups = 1 if first_use else 0
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
                self.stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]  # torch leaves Stream's constructor unannotated
                warmups = 1
            stream = self.stream
            stream.wait_stream(torch.cuda.current_stream())
            # Capture under the caller's autocast, with the cast cache off as capture needs.
            with torch.autocast(
                "cuda",
                dtype=torch.get_autocast_dtype("cuda"),
                enabled=torch.is_autocast_enabled("cuda"),
                cache_enabled=False,
            ):
                with torch.cuda.stream(stream):
                    for _ in range(warmups):
                        body(*static)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                # Device work is serialized, but other threads may still query the device
                # meanwhile (placement); global capture mode would fail them and the capture.
                with torch.cuda.graph(
                    graph,
                    pool=self.pool,
                    stream=stream,
                    capture_error_mode="thread_local",
                ):
                    output = body(*static)
                    if shared is not None:
                        output = shared.outputs(output)
            torch.cuda.synchronize()
        except Exception as error:
            torch.cuda.synchronize()
            if graph is not None:
                self.broken.append(graph)
            if isinstance(error, torch.OutOfMemoryError):
                # No room for this one, nor for the next: the graphs there are stay, new shapes run eagerly.
                self.budget = self.spent
            self.failed.add(key)
            self.stats["failed"] += 1
            return None
        torch.cuda.empty_cache()
        self.spent += max(0, free - torch.cuda.mem_get_info(device)[0])
        entry = {"inputs": static, "graph": graph, "output": output}
        self.graphs[key] = entry
        self.stats["captures"] += 1
        return entry

    def receipt(self) -> dict[str, Any]:
        """Fixed benchmark schema; ``full`` counts rejected capture attempts.

        At capacity, other misses still wait in ``warmup`` or ``pressure`` before
        attempting capture. ``full`` aliases ``eager_reasons["full"]``.
        """
        return {
            "lookups": self.stats["lookups"],
            "misses": self.stats["misses"],
            "captures": self.stats["captures"],
            "replays": self.stats["replays"],
            "eager": self.stats["eager"],
            "full": self.eager_reasons["full"],
            "failed": self.stats["failed"],
            "cached": len(self.graphs),
            "candidates": len(self.seen),
            "spent_bytes": self.spent,
            "budget_bytes": self.budget,
            "eager_reasons": dict(self.eager_reasons),
        }


class StageGraphs:
    """Graphs of a split backbone's padded forward (``vllm_srun.split``), one ``Graphs`` per stage.

    The embeddings and rotary tables run eager on the towers' device. Each
    stage's layers, their masks and, after the last layer, the final norm are
    captured per exact padded shape on the stage's device, made current, and
    charged to that device's budget. A stage whose capture is refused runs
    eager, as one device does.
    """

    def __init__(self, backbone: Qwen3_5Backbone, masks: Masks):
        split = backbone.split
        assert split is not None, "split the backbone before capturing its stages"
        self.backbone = backbone
        self.masks = masks
        self.stages = [
            (
                split.devices[stage],
                [backbone.layers[index] for index, _ in layers],
                Graphs(backbone, masks),
            )
            for stage, layers in itertools.groupby(
                enumerate(split.layers), lambda item: item[1]
            )
        ]

    def __call__(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lengths: list[int]
    ) -> torch.Tensor:
        rows, length = input_ids.shape
        padded = any(n != length for n in lengths)
        hidden = self.backbone.embed_tokens(input_ids)
        positions = (
            torch.arange(length, device=hidden.device)
            .view(1, 1, -1)
            .expand(4, rows, -1)
        )
        cos, sin = self.backbone.rotary_emb(hidden, positions[1:])
        for device, layers, graphs in self.stages:
            inputs = tuple(
                value.to(device) for value in (hidden, cos, sin, attention_mask)
            )
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                hidden = graphs.run(
                    (rows, length, padded),
                    inputs,
                    partial(self._stage, layers, padded),
                    rows * length,
                )
        output: torch.Tensor = hidden.to(input_ids.device)
        return output

    def _stage(
        self,
        layers: list[nn.Module],
        padded: bool,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        masks = self.masks.build(attention_mask, padded)
        for layer in layers:
            hidden = layer(
                hidden,
                (cos, sin),
                masks["full"],
                masks["linear"],
                self.backbone.kernels,
            )
        if layers[-1] is self.backbone.layers[-1]:
            hidden = self.backbone.norm(hidden)
        return hidden

    def receipt(self) -> list[dict[str, Any]]:
        return [
            {"device": str(device), **graphs.receipt()}
            for device, _, graphs in self.stages
        ]
