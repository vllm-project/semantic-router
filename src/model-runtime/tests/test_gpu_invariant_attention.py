"""GPU: the ``invariant`` attention variants answer each row the same alone, padded beside longer rows, or packed with others.

Rows run through ``attention`` as the decoders call it: alone without a mask
(causal) or with ``ALL_KEYS`` (noncausal), in a padded batch with the masks the
engine builds, and packed through ``varlen_attention``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.accel.kernels import (  # noqa: E402
    INVARIANT,
    sdpa_ref,
    varlen_attention_ref,
)
from vllm_srun.engines.native.fast import causal_masks  # noqa: E402
from vllm_srun.engines.native.models.common import (  # noqa: E402
    ALL_KEYS,
    attention,
    causal_mask,
)
from vllm_srun.engines.native.models.packed import (  # noqa: E402
    Packed,
    varlen_attention,
)
from vllm_srun.engines.native.models.qwen3_5 import noncausal_masks  # noqa: E402

pytestmark = pytest.mark.gpu

# Decision 2.0 Kai-0.6B (Qwen3-0.6B): 16 query heads over 8 key heads of 128.
HEADS, KEY_HEADS, DIM = 16, 8, 128
GROUPS = HEADS // KEY_HEADS
SCALE = DIM**-0.5
LENGTHS = [9, 64, 65, 200, 333]


def invariant_kernels():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("needs a CUDA GPU")
    accelerator = CUDAAccelerator()
    kernels = accelerator.kernels(accelerator.devices()[0])
    if kernels.select("sdpa").variant == INVARIANT:
        pytest.fail("a model that names no variant runs the invariant kernel")
    kernels.use_variants({"sdpa": INVARIANT, "varlen_attention": INVARIANT})
    if kernels.select("sdpa").variant != INVARIANT:
        pytest.skip("needs Triton on Ampere or newer")
    return kernels


def random_rows(lengths, width, seed=0):
    """Query, key and value ``[B, H, T, D]``, padded to ``width`` with noise that a mask must hide."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shapes = [(HEADS, width, DIM), (KEY_HEADS, width, DIM), (KEY_HEADS, width, DIM)]
    return [
        torch.stack(
            [
                torch.randn(
                    shape, generator=generator, device="cuda", dtype=torch.bfloat16
                )
                for _ in lengths
            ]
        )
        for shape in shapes
    ]


def padding(lengths, width):
    return (
        torch.arange(width, device="cuda")[None, :]
        < torch.tensor(lengths, device="cuda")[:, None]
    ).long()


def alone(kernels, q, k, v, row, length, mask):
    rows = [x[row : row + 1, :, :length] for x in (q, k, v)]
    return attention(kernels, *rows, mask, groups=GROUPS, scaling=SCALE)[0]


@pytest.mark.parametrize("form", ["additive", "boolean"])
def test_padded_decoder_rows_attend_as_alone(form):
    kernels = invariant_kernels()
    width = max(LENGTHS) + 7
    q, k, v = random_rows(LENGTHS, width)
    attention_mask = padding(LENGTHS, width)
    if form == "additive":
        mask = causal_masks(attention_mask, padded=True)["full"]
    else:
        mask = causal_mask(attention_mask, width)
    batched = attention(kernels, q, k, v, mask, groups=GROUPS, scaling=SCALE)
    for row, length in enumerate(LENGTHS):
        want = alone(kernels, q, k, v, row, length, None)
        assert torch.equal(batched[row, :length], want)


@pytest.mark.parametrize("batch", [2, 8, 32])
def test_unpadded_rows_attend_as_alone_in_any_batch(batch):
    kernels = invariant_kernels()
    length = 200
    q, k, v = random_rows([length] * batch, length)
    batched = attention(kernels, q, k, v, None, groups=GROUPS, scaling=SCALE)
    for row in range(batch):
        want = alone(kernels, q, k, v, row, length, None)
        assert torch.equal(batched[row], want)


def test_noncausal_rows_attend_as_alone():
    kernels = invariant_kernels()
    width = max(LENGTHS)
    q, k, v = random_rows(LENGTHS, width)
    full, _ = noncausal_masks(padding(LENGTHS, width), padded=True)
    batched = attention(kernels, q, k, v, full, groups=GROUPS, scaling=SCALE)
    for row, length in enumerate(LENGTHS):
        want = alone(kernels, q, k, v, row, length, ALL_KEYS)
        assert torch.equal(batched[row, :length], want)


def test_packed_rows_attend_as_alone():
    kernels = invariant_kernels()
    q, k, v = random_rows(LENGTHS, max(LENGTHS))
    rows = (
        torch.cat(
            [x[row, :, :length].transpose(0, 1) for row, length in enumerate(LENGTHS)]
        )
        for x in (q, k, v)
    )
    packed = Packed(LENGTHS, torch.device("cuda"))
    together = varlen_attention(kernels, *rows, packed, groups=GROUPS, scaling=SCALE)
    starts = packed.cu_seqlens_cpu.tolist()
    for row, length in enumerate(LENGTHS):
        want = alone(kernels, q, k, v, row, length, ALL_KEYS)
        assert torch.equal(together[starts[row] : starts[row] + length], want)


def test_invariant_attention_stays_close_to_the_reference():
    kernels = invariant_kernels()
    width = max(LENGTHS)
    q, k, v = random_rows(LENGTHS, width)
    mask = causal_mask(padding(LENGTHS, width), width)
    got = kernels("sdpa")(q, k, v, mask, scale=SCALE, is_causal=False, enable_gqa=True)
    want = sdpa_ref(q, k, v, mask, scale=SCALE, is_causal=False, enable_gqa=True)
    for row, length in enumerate(LENGTHS):
        torch.testing.assert_close(
            got[row, :, :length], want[row, :, :length], rtol=0.02, atol=0.02
        )
    packed = Packed(LENGTHS, torch.device("cuda"))
    q, k, v = (
        torch.cat(
            [x[row, :, :length].transpose(0, 1) for row, length in enumerate(LENGTHS)]
        )
        for x in (q, k, v)
    )
    got = kernels.preferred("varlen_attention")(
        q, k, v, packed, scale=SCALE, groups=GROUPS
    )
    want = varlen_attention_ref(q, k, v, packed, scale=SCALE, groups=GROUPS)
    torch.testing.assert_close(got, want, rtol=0.02, atol=0.02)
