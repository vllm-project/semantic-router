"""The native Muse Glimmer 1.5 text backbone against Transformers' ``MuseGlimmerTextModel``.

A tiny random-weight config (sliding window 4, so states run past it), FP64 on
the CPU. The reference runs each row (one state and one question block) alone
with explicit masks for the layout: full-attention layers ``prefix_bidir`` or
causal, sliding layers causal within the window.
"""

from __future__ import annotations

import pytest
import torch
from vllm_srun.engines.native.models.branch import Branches
from vllm_srun.engines.native.models.muse_glimmer import MuseGlimmerBackbone

pytestmark = pytest.mark.reference
modeling = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
configuration = pytest.importorskip(
    "transformers.models.muse_glimmer.configuration_muse_glimmer"
)

CONFIG = {
    "vocab_size": 300,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "layer_types": [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ],
    "layer_rope_theta": [10000.0, 10000.0, 0, 10000.0],
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "sliding_window": 4,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "qk_scale_factor": 3.87,
    "hidden_activation": "silu",
    "attention_bias": False,
    "pad_token_id": 0,
    "max_position_embeddings": 4096,
}


def models(layout: str) -> tuple[torch.nn.Module, MuseGlimmerBackbone]:
    torch.manual_seed(0)
    config = configuration.MuseGlimmerTextConfig(**CONFIG)
    config._attn_implementation = "sdpa"
    reference = modeling.MuseGlimmerTextModel(config).double().eval()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.endswith("layernorm.weight") or name == "norm.weight":
                parameter.copy_(torch.randn_like(parameter) * 0.3)
    native = MuseGlimmerBackbone({**CONFIG, "attention_mode": layout})
    native.computed_buffers()
    missing = native.load_state_dict(reference.state_dict(), strict=False)
    assert not missing.missing_keys and not missing.unexpected_keys
    return reference, native.double().eval()


def masks(state: int, block: int, layout: str, window: int) -> dict[str, torch.Tensor]:
    total = state + block
    q = torch.arange(total)[:, None]
    k = torch.arange(total)[None, :]
    full = (k < state) | (q >= state) if layout == "prefix_bidir" else k <= q
    sliding = (k <= q) & (k > q - window)
    zero = torch.tensor(0.0, dtype=torch.float64)
    blocked = torch.tensor(torch.finfo(torch.float64).min, dtype=torch.float64)

    def additive(allowed: torch.Tensor) -> torch.Tensor:
        return torch.where(allowed, zero, blocked)[None, None]

    return {"full_attention": additive(full), "sliding_attention": additive(sliding)}


def reference_row(
    reference: torch.nn.Module, ids: list[int], state: int, layout: str
) -> torch.Tensor:
    tokens = torch.tensor([ids])
    out = reference(
        input_ids=tokens,
        attention_mask=masks(state, len(ids) - state, layout, CONFIG["sliding_window"]),
        position_ids=torch.arange(len(ids))[None],
        use_cache=False,
    )
    hidden: torch.Tensor = out.last_hidden_state[0]
    return hidden


@pytest.mark.parametrize("layout", ["prefix_bidir", "causal"])
def test_branches_match_each_row_alone(layout: str) -> None:
    reference, native = models(layout)
    generator = torch.Generator().manual_seed(1)
    states = [
        torch.randint(1, 300, (n,), generator=generator).tolist() for n in (11, 3)
    ]
    blocks = [
        torch.randint(1, 300, (n,), generator=generator).tolist() for n in (5, 2, 7)
    ]
    owners = [0, 0, 1]
    ids = torch.tensor([[t for row in (*states, *blocks) for t in row]])
    layout_ = Branches(
        [len(s) for s in states],
        [len(b) for b in blocks],
        owners,
        layout,
        torch.device("cpu"),
    )
    positions = [torch.arange(len(s)) for s in states]
    positions += [
        torch.arange(len(states[o]), len(states[o]) + len(b))
        for o, b in zip(owners, blocks, strict=True)
    ]
    with torch.no_grad():
        hidden = native.forward_branches(
            native.embed(ids), torch.cat(positions)[None], layout_
        )[0]
        offset = sum(len(s) for s in states)
        state_offsets = [0, len(states[0])]
        for owner, block in zip(owners, blocks, strict=True):
            row = reference_row(
                reference, states[owner] + block, len(states[owner]), layout
            )
            s = len(states[owner])
            mine_state = hidden[state_offsets[owner] : state_offsets[owner] + s]
            torch.testing.assert_close(mine_state, row[:s], rtol=1e-9, atol=1e-9)
            torch.testing.assert_close(
                hidden[offset : offset + len(block)], row[s:], rtol=1e-9, atol=1e-9
            )
            offset += len(block)


def test_rows_alone_match_branches() -> None:
    _, native = models("prefix_bidir")
    ids = torch.randint(1, 300, (1, 14), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        embeds = native.embed(ids)
        rows = native.forward_rows(
            embeds,
            torch.ones(1, 14, dtype=torch.long),
            [9],
            torch.arange(14)[None],
            False,
        )
        layout = Branches([9], [5], [0], "prefix_bidir", torch.device("cpu"))
        branched = native.forward_branches(embeds, torch.arange(14)[None], layout)
    torch.testing.assert_close(rows, branched, rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["prefix_bidir", "causal"])
def test_blocks_continue_a_kept_state(layout: str) -> None:
    """A forward keeps its states; later ones branch other blocks from them, beside a state of their own, and compute
    what one forward over everything computes."""
    _, native = models(layout)
    generator = torch.Generator().manual_seed(3)

    def draw(n: int) -> list[int]:
        return torch.randint(1, 300, (n,), generator=generator).tolist()

    states, new = [draw(11), draw(3)], draw(6)
    blocks = [draw(5), draw(2), draw(7), draw(4)]
    cpu = torch.device("cpu")

    def run(rows, blocks_, owners, places, contexts=(), keep=()):
        ids = torch.tensor([[t for row in (*rows, *blocks_) for t in row]])
        layout_ = Branches(
            [len(s) for s in rows],
            [len(b) for b in blocks_],
            owners,
            layout,
            cpu,
            [c.tokens for c in contexts],
        )
        positions = [torch.arange(len(s)) for s in rows]
        positions += [
            torch.arange(places[o], places[o] + len(b))
            for o, b in zip(owners, blocks_, strict=True)
        ]
        return native.forward_branches(
            native.embed(ids), torch.cat(positions)[None], layout_, layout_.last,
            contexts, keep,
        )[0]  # fmt: skip

    with torch.no_grad():
        dtype = native.embed_tokens.weight.dtype
        kept = [native.new_context(len(s), len(s), dtype) for s in states]
        whole = run([*states, new], blocks, [0, 0, 1, 2], [11, 3, 6])
        first = run(states, [blocks[0], blocks[2]], [0, 1], [11, 3], (), kept)
        later = run([new], [blocks[1], blocks[3]], [0, 1], [11, 6], kept[:1])
    torch.testing.assert_close(
        torch.stack([first[0], later[0], first[1], later[1]]), whole, rtol=1e-9, atol=1e-9
    )  # fmt: skip
