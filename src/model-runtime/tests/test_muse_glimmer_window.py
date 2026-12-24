"""Muse Glimmer's packed sliding attention on the CPU, over a flash kernel that aligns its windows at either end."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch
from vllm_srun.engines.native.models import muse_glimmer
from vllm_srun.engines.native.models.branch import CAUSAL, PREFIX_BIDIR, Branches

WINDOW = 16
CONFIG = {
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "layer_types": ["sliding_attention"],
    "layer_rope_theta": [10000.0],
    "sliding_window": WINDOW,
    "rms_norm_eps": 1e-5,
    "qk_scale_factor": 1.0,
}
# States within, at and past the window; blocks that fit it with their state, pass it, or outgrow it themselves.
STATES = [5, 10, 15, 16, 40]
BLOCKS = [(0, 3), (1, 9), (1, 20), (2, 1), (2, 4), (3, 1), (4, 1), (4, 6), (4, 20)]


def dense_flash(at_end: bool):
    """``muse_glimmer.flash`` in dense masks, its windows aligned at the end or the start of each segment's keys."""

    def flash(
        q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, left=None, right=None
    ):  # fmt: skip
        out = torch.empty_like(q)
        repeats = q.shape[1] // k.shape[1]
        for (a, b), (c, d) in zip(
            pairwise(cu_q.tolist()), pairwise(cu_k.tolist()), strict=True
        ):
            rows, cols = torch.arange(b - a)[:, None], torch.arange(d - c)[None]
            end = (d - c) - (b - a)
            origin = rows + (end if at_end else 0)
            mask = torch.ones(b - a, d - c, dtype=torch.bool)
            if causal:
                mask &= cols <= rows + end
            if left is not None and left >= 0:
                mask &= cols >= origin - left
            if right is not None and right >= 0:
                mask &= cols <= origin + right
            keys = k[c:d].repeat_interleave(repeats, 1).float()
            values = v[c:d].repeat_interleave(repeats, 1).float()
            scores = torch.einsum("qhd,khd->hqk", q[a:b].float(), keys) * scale
            weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
            out[a:b] = torch.einsum("hqk,khd->qhd", weights, values).to(q.dtype)
        return out, None

    return flash


@pytest.mark.parametrize("layout", [PREFIX_BIDIR, CAUSAL])
@pytest.mark.parametrize("at_end", [True, False], ids=["end", "start"])
def test_blocks_past_the_window_read_their_states_last_keys(
    monkeypatch: pytest.MonkeyPatch, at_end: bool, layout: str
) -> None:
    monkeypatch.setattr(muse_glimmer, "flash", dense_flash(at_end))
    muse_glimmer.windows_align_at_end.cache_clear()
    try:
        device = torch.device("cpu")
        assert muse_glimmer.windows_align_at_end(device) is at_end
        branches = Branches(
            STATES, [n for _, n in BLOCKS], [o for o, _ in BLOCKS], layout, device
        )
        attn = muse_glimmer.Attention(CONFIG, 0)
        generator = torch.Generator().manual_seed(0)
        q = torch.randn(branches.total, 4, 8, generator=generator)
        k = torch.randn(branches.total, 2, 8, generator=generator)
        v = torch.randn(branches.total, 2, 8, generator=generator)
        bidirectional = layout == PREFIX_BIDIR
        expected = torch.empty_like(q)
        states = list(pairwise(branches.cu_states_host))
        for a, b in states:
            expected[a:b] = attn.state(q[a:b], k[a:b], v[a:b], bidirectional)
        base = branches.state_tokens
        for owner, (start, stop) in zip(
            branches.owners, pairwise(branches.cu_blocks_host), strict=True
        ):
            a, b = states[owner]
            c, d = base + start, base + stop
            expected[c:d] = attn.block(
                q[c:d], k[a:b], v[a:b], k[c:d], v[c:d], bidirectional
            )
        packed = muse_glimmer.PackedAttention(branches, WINDOW)
        torch.testing.assert_close(
            packed.sliding(q, k, v, attn.scaling), expected, rtol=0, atol=1e-5
        )
    finally:
        muse_glimmer.windows_align_at_end.cache_clear()
