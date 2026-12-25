"""Muse Glimmer on a GPU: the packed attention's variable-length flash calls against each segment's own call, and
the fused element-wise kernels against the eager ops."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch
from vllm_srun.engines.native.models.branch import CAUSAL, PREFIX_BIDIR, Branches
from vllm_srun.engines.native.models.muse_glimmer import (
    FUSED,
    WINDOWED,
    Attention,
    MuseGlimmerBackbone,
    PackedAttention,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and WINDOWED),
        reason="needs a GPU and PyTorch's windowed flash attention",
    ),
]

WINDOW = 64
# MOBIUS-1's attention shape: the flash kernel picks its tiles by it.
CONFIG = {
    "hidden_size": 256,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "layer_types": ["sliding_attention", "full_attention"],
    "layer_rope_theta": [10000.0, 0],
    "sliding_window": WINDOW,
    "rms_norm_eps": 1e-5,
    "qk_scale_factor": 3.87,
}
# States within, at and past the window; blocks that fit it with their state, reach past it from a short or a
# long state, or outgrow it themselves.
STATES = [20, 40, 60, 63, 64, 130, 300]
BLOCKS = [
    (0, 5), (0, 12), (1, 30), (2, 3), (2, 9), (3, 8), (4, 1), (5, 12), (5, 70), (6, 30),
]  # fmt: skip


def _unit(rows: int, heads: int, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(rows, heads, CONFIG["head_dim"], generator=generator)
    return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).cuda().to(torch.bfloat16)


@pytest.mark.parametrize("layout", [PREFIX_BIDIR, CAUSAL])
def test_packed_attention_answers_as_each_segment(layout: str) -> None:
    device = torch.device("cuda")
    branches = Branches(
        STATES, [n for _, n in BLOCKS], [owner for owner, _ in BLOCKS], layout, device
    )
    packed = PackedAttention(branches, WINDOW)
    generator = torch.Generator().manual_seed(0)
    total = branches.total
    q = _unit(total, 32, generator) * 3.87
    k = _unit(total, 2, generator)
    v = _unit(total, 2, generator)
    bidirectional = layout == PREFIX_BIDIR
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
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)

        def each(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn: Attention = attn,
        ) -> torch.Tensor:
            out = torch.empty_like(q)
            for a, b in states:
                out[a:b] = attn.state(q[a:b], k[a:b], v[a:b], bidirectional)
            for owner, c, d in blocks:
                a, b = states[owner]
                out[c:d] = attn.block(
                    q[c:d], k[a:b], v[a:b], k[c:d], v[c:d], bidirectional
                )
            return out

        theirs = each(q, k, v)
        exact = each(q.float(), k.float(), v.float())
        mine = (
            packed.sliding(q, k, v, attn.scaling)
            if attn.sliding
            else packed.full(q, k, v, bidirectional, attn.scaling)
        )
        # The flash kernel picks its tiles by a call's longest segment, and sliding blocks leave the masked
        # math kernel: rounding moves, each segment as close to FP32 as its own call.
        for segment in [(a, b) for a, b in states] + [(c, d) for _, c, d in blocks]:
            rows = slice(*segment)
            error = (mine[rows].float() - exact[rows]).abs().max().item()
            assert error <= 2 * max(
                (theirs[rows].float() - exact[rows]).abs().max().item(), 4e-3
            )
        assert torch.isfinite(mine).all()


class _Exact:
    """The exact fused kernels as a ``KernelSet`` serves them."""

    def __init__(self) -> None:
        from vllm_srun.accel import triton_gfx942

        self.module = triton_gfx942

    def has(self, name: str) -> bool:
        return hasattr(self.module, name)

    def __call__(self, name: str):
        return getattr(self.module, name)


def _gfx942() -> bool:
    name = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return name.split(":", 1)[0] == "gfx942"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _gfx942()),
    reason="the exact kernels are gfx942's",
)
def test_fused_layers_compute_the_eager_bits() -> None:
    config = {
        "vocab_size": 64,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [10000.0, 0],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": WINDOW,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "hidden_activation": "silu",
        "attention_mode": PREFIX_BIDIR,
    }
    torch.manual_seed(0)
    backbone = MuseGlimmerBackbone(config)
    with torch.no_grad():
        for parameter in backbone.parameters():
            parameter.normal_(0, 0.05)
    backbone.computed_buffers()
    backbone = backbone.cuda().to(torch.bfloat16)
    device = torch.device("cuda")
    branches = Branches(
        STATES,
        [n for _, n in BLOCKS],
        [owner for owner, _ in BLOCKS],
        PREFIX_BIDIR,
        device,
    )
    ids = torch.randint(0, 64, (1, branches.total), device=device)
    positions = (
        torch.cat(
            [torch.arange(n) for n in STATES]
            + [torch.arange(STATES[o], STATES[o] + n) for o, n in BLOCKS]
        )
        .to(device)[None]
        .expand(3, -1)
    )
    with torch.inference_mode():
        embeds = backbone.embed(ids)
        eager = backbone.forward_branches(embeds, positions, branches)
        backbone.kernels = _Exact()
        assert backbone.fuses(embeds[0]) and all(
            backbone.kernels.has(name) for name in FUSED
        )
        fused = backbone.forward_branches(embeds, positions, branches)
    assert torch.equal(eager, fused)
