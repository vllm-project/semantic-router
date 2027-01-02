"""Muse Glimmer on a GPU: the packed attention's variable-length flash calls and the one-launch tiled attention
against each segment's own call, and the fused element-wise kernels against the eager ops and each other.
"""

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
    SegmentAttention,
    TiledAttention,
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


def _gfx942() -> bool:
    name = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return name.split(":", 1)[0] == "gfx942"


gfx942 = pytest.mark.skipif(
    not (torch.cuda.is_available() and _gfx942()), reason="gfx942's kernels"
)


def _unit(rows: int, heads: int, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(rows, heads, CONFIG["head_dim"], generator=generator)
    return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).cuda().to(torch.bfloat16)


def _branches(layout: str, kept: int) -> Branches:
    """``STATES`` and ``BLOCKS``, the first ``kept`` states kept from an earlier forward."""
    return Branches(
        STATES[kept:],
        [n for _, n in BLOCKS],
        [owner for owner, _ in BLOCKS],
        layout,
        torch.device("cuda"),
        STATES[:kept],
    )


def _segments(branches: Branches) -> list[slice]:
    base = branches.state_tokens
    return [
        *(slice(*pair) for pair in pairwise(branches.cu_states_host)),
        *(slice(base + a, base + b) for a, b in pairwise(branches.cu_blocks_host)),
    ]


@pytest.mark.parametrize("kept", [0, 4, len(STATES)])
@pytest.mark.parametrize("layout", [PREFIX_BIDIR, CAUSAL])
@pytest.mark.parametrize("kind", ["packed", pytest.param("tiled", marks=gfx942)])
def test_attention_answers_as_each_segment(kind: str, layout: str, kept: int) -> None:
    branches = _branches(layout, kept)
    each = SegmentAttention(branches)
    if kind == "packed":
        mine = PackedAttention(branches, WINDOW)
    else:
        from vllm_srun.accel.triton_branch_attention import branch_attention

        mine = TiledAttention(branch_attention, branches, WINDOW)
    generator = torch.Generator().manual_seed(0)
    q = _unit(branches.total, 32, generator) * 3.87
    k = _unit(branches.kept + branches.total, 2, generator)
    v = _unit(branches.kept + branches.total, 2, generator)
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)
        theirs = each(attn, q, k, v)
        exact = each(attn, q.float(), k.float(), v.float())
        ours = mine(attn, q, k, v)
        # The flash kernel picks its tiles by a call's longest segment, sliding blocks leave the masked math
        # kernel and the tiled kernel sums in its own order: rounding moves, each segment as close to FP32 as
        # its own call.
        for rows in _segments(branches):
            error = (ours[rows].float() - exact[rows]).abs().max().item()
            assert error <= 2 * max(
                (theirs[rows].float() - exact[rows]).abs().max().item(), 4e-3
            )
        assert torch.isfinite(ours).all()


@gfx942
def test_a_last_layer_reads_its_rows_only() -> None:
    from vllm_srun.accel.triton_branch_attention import branch_attention

    branches = _branches(PREFIX_BIDIR, 2)
    read = [branches.total - 1, 0, *branches.last.tolist()]
    tiled = TiledAttention(branch_attention, branches, WINDOW, read)
    generator = torch.Generator().manual_seed(1)
    q = _unit(branches.total, 32, generator) * 3.87
    k = _unit(branches.kept + branches.total, 2, generator)
    v = _unit(branches.kept + branches.total, 2, generator)
    for index in range(len(CONFIG["layer_types"])):
        attn = Attention(CONFIG, index)
        whole = tiled(attn, q, k, v)[read]
        assert torch.allclose(tiled(attn, q[read], k, v, last=True), whole, atol=8e-3)


class _Exact:
    """The exact fused kernels as a ``KernelSet`` serves them."""

    def __init__(self) -> None:
        from vllm_srun.accel import triton_gfx942

        self.module = triton_gfx942

    def has(self, name: str) -> bool:
        return hasattr(self.module, name)

    def __call__(self, name: str):
        return getattr(self.module, name)


def _tiny_backbone() -> MuseGlimmerBackbone:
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
    return backbone.cuda().to(torch.bfloat16)


@gfx942
def test_fused_layers_compute_the_eager_bits() -> None:
    backbone = _tiny_backbone()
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


@gfx942
@pytest.mark.parametrize("dim", [128, 256])
def test_head_prep_computes_the_eager_bits(dim: int) -> None:
    from vllm_srun.accel.triton_gfx942 import head_prep
    from vllm_srun.engines.native.models.muse_glimmer import plain_norm, rotate_half

    generator = torch.Generator().manual_seed(0)
    for rows in (1, 7, 16, 1000):
        x = torch.randn(rows, 4, dim, generator=generator).cuda()
        x = (x * torch.arange(1, rows + 1).cuda()[:, None, None]).to(torch.bfloat16)
        angles = torch.randn(rows, dim // 2, generator=generator).cuda() * 100
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
        for scale in (None, 3.87):
            for rotary in (None, (cos, sin)):
                eager = plain_norm(x, 1e-5)
                if scale is not None:
                    eager = eager * scale
                if rotary is not None:
                    c, s = cos[:, None], sin[:, None]
                    eager = eager * c + rotate_half(eager) * s
                assert torch.equal(head_prep(x, 1e-5, scale, rotary), eager)


def _rows(rows: int, width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=generator)
    return (x * torch.randn(rows, 1, generator=generator).exp()).cuda().bfloat16()


@gfx942
@pytest.mark.parametrize("rows", [1, 9, 300])
def test_the_sandwich_rounds_as_its_kernels_do(rows: int) -> None:
    """One launch between two blocks: the exact kernels' values but for the order a norm sums its row in (each
    compiled variant of the kernel in its own), and the FP8 codes the quantizer would write.
    """
    from vllm_srun.accel.triton_fp8 import quantize_rows
    from vllm_srun.accel.triton_gfx942 import add_rmsnorm
    from vllm_srun.accel.triton_sandwich import norm_add_rmsnorm

    delta, residual = _rows(rows, 6656, 0), _rows(rows, 6656, 1)
    post, weight = (1 + 0.1 * _rows(1, 6656, seed)[0].float() for seed in (2, 3))
    _, normed = add_rmsnorm(delta, None, post, 1e-8)
    hidden, out = add_rmsnorm(residual, normed, weight, 1e-5)
    mine, rounded, none = norm_add_rmsnorm(delta, residual, post, 1e-8, weight, 1e-5)
    assert none is None
    # A normed value moves by a step of BF16 at most, and the sum with the residual by as much.
    step = 2**-7 * (normed.float().abs() + hidden.float().abs())
    scale_of = (out.float() / hidden.float()).abs().nan_to_num(0.0, 0.0, 0.0)
    fp8 = torch.float8_e4m3fnuz
    again, codes, scale = norm_add_rmsnorm(
        delta, residual, post, 1e-8, weight, 1e-5, fp8
    )
    for ours, theirs, bound in (
        (mine, hidden, step),
        (again, hidden, step),
        (rounded, out, step * scale_of.amax(-1, keepdim=True)),
    ):
        assert (ours != theirs).float().mean().item() < 1e-3
        assert ((ours.float() - theirs.float()).abs() <= bound + 1e-6).all()
    expected, expected_scale = quantize_rows(rounded, fp8)
    assert torch.allclose(scale, expected_scale, rtol=2**-7)
    # A row whose scale moved by a step may round some of its codes the other way.
    same = (scale == expected_scale)[:, 0]
    differ = codes.view(torch.uint8)[same] != expected.view(torch.uint8)[same]
    assert same.float().mean().item() > 0.95
    assert differ.float().mean().item() < 1e-3


@gfx942
@pytest.mark.parametrize("rows", [1, 9, 300])
def test_fp8_products_quantize_as_the_quantizer(rows: int) -> None:
    from vllm_srun.accel.triton_fp8 import (
        quantize_rows,
        sigmoid_gate_codes,
        silu_mul_codes,
    )
    from vllm_srun.accel.triton_gfx942 import sigmoid_gate, silu_mul

    fp8 = torch.float8_e4m3fnuz
    gate, up = _rows(rows, 19968, 0), _rows(rows, 19968, 1)
    attended, logits = _rows(rows, 4096, 2), _rows(rows, 4096, 3)
    shape = (1, rows, 32, 128)
    gated = sigmoid_gate(attended.view(shape), logits.view(shape)).view(rows, -1)
    for (codes, scale), product in (
        (silu_mul_codes(gate, up, fp8), silu_mul(gate, up)),
        (sigmoid_gate_codes(attended, logits, fp8), gated),
    ):
        expected, expected_scale = quantize_rows(product, fp8)
        assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scale, expected_scale)


@gfx942
@pytest.mark.parametrize("module", ["self_attn.v_proj", "mlp.down_proj"])
def test_an_adapter_on_any_projection_adapts_an_fp8_forward(module: str) -> None:
    """The FP8 path hands rows on as codes, which no adapter reads: a routed forward must leave it, wherever the
    adapter sits."""
    from vllm_srun.accel import triton_fp8, triton_sandwich
    from vllm_srun.engines.native import quantized
    from vllm_srun.engines.native.models.branch_lora import BranchLinear, Route

    backbone = _tiny_backbone()
    torch.manual_seed(1)
    for name, layer in list(backbone.named_modules()):
        if isinstance(layer, torch.nn.Linear):
            fp8 = quantized.Float8Linear(layer)
            scale = layer.weight.float().abs().amax(1, keepdim=True) / 448
            fp8.weight = (layer.weight.float() / scale).to(torch.float8_e4m3fn)
            fp8.weight_scale = scale
            fp8.prepare()
            parent, _, leaf = name.rpartition(".")
            setattr(backbone.get_submodule(parent), leaf, fp8)
    route = Route()
    parent, _, leaf = f"layers.0.{module}".rpartition(".")
    owner = backbone.get_submodule(parent)
    wrapped = BranchLinear(getattr(owner, leaf), route, 0)
    a = torch.randn(2, wrapped.in_features).cuda()
    b = torch.randn(wrapped.out_features, 2).cuda()
    wrapped.add("extension", a, b, 1.0)
    setattr(owner, leaf, wrapped)

    class Kernels(_Exact):
        """The exact kernels, the FP8 products and the sandwich, as gfx942 registers them for a consenting model."""

        extra = (triton_fp8, triton_sandwich)

        def has(self, name: str) -> bool:
            return super().has(name) or any(hasattr(m, name) for m in self.extra)

        def __call__(self, name: str):
            for source in (self.module, *self.extra):
                if hasattr(source, name):
                    return getattr(source, name)
            raise KeyError(name)

    backbone.kernels = Kernels()
    branches = _branches(PREFIX_BIDIR, 0)
    ids = torch.randint(0, 64, (1, branches.total), device="cuda")
    positions = torch.cat(
        [torch.arange(n) for n in STATES]
        + [torch.arange(STATES[o], STATES[o] + n) for o, n in BLOCKS]
    ).cuda()[None]
    block = torch.arange(branches.total - BLOCKS[-1][1], branches.total).cuda()
    with torch.inference_mode():
        embeds = backbone.embed(ids)
        assert backbone._codes() == torch.float8_e4m3fnuz
        plain = backbone.forward_branches(embeds, positions, branches)[0]
        with route.on({"extension": block}, branches.total):
            routed = backbone.forward_branches(embeds, positions, branches)[0]
    assert not torch.allclose(routed[block], plain[block], atol=0.05)
    others = slice(0, branches.total - BLOCKS[-1][1])
    assert torch.allclose(routed[others].float(), plain[others].float(), atol=0.1)
