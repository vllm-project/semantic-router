"""GPU: the Qwen3.5 hybrid layers' gated-delta and convolution slots answer each right-padded or packed row the same alone or in any batch.

Under Decision-2.0-Eos-0.8B's pinned kernel choices, FLA's chunked gated delta rule and the exact causal
convolution give each row of a right-padded batch (the Decision 2.0 layout, whatever its padding holds) and
of a packed one (``cu_seqlens``, the convolution's zero gaps) the bits that row gets alone in the same layout.
Left-padded batches (Decision 3.0 and vela3_d3) and other models' kernel choices are not covered (#8556).
"""

from __future__ import annotations

from contextlib import nullcontext

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.autotune import KernelChoices  # noqa: E402
from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.engines.native.models.packed import Packed  # noqa: E402
from vllm_srun.registry import builtin  # noqa: E402

pytestmark = pytest.mark.gpu

HEADS, DIM, WINDOW = 16, 128, 4
CHANNELS = 3 * HEADS * DIM
LENGTHS = [1, 7, 64, 65, 300]
BATCHES = [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 3], [2, 2, 2] + [0, 4] * 14]
CUDA = torch.device("cuda")


def _cuda():
    accelerator = CUDAAccelerator()
    if not accelerator.available():
        pytest.skip("needs a CUDA GPU")
    device = accelerator.devices()[0]
    return device, accelerator.kernels(device)


def _padded(rows, batch, pad):
    """``rows[i]`` of ``batch`` from position 0 of their row, the rest filled by ``pad(shape)``."""
    out = pad((len(batch), max(LENGTHS[i] for i in batch), *rows[0].shape[1:]))
    for row, i in enumerate(batch):
        out[row, : LENGTHS[i]] = rows[i]
    return out


def _check(batch, padded, flat, packed, alone, alone_packed):
    """Each row of the padded and the packed batch equals that row alone, bit for bit."""
    starts = packed.cu_seqlens_cpu.tolist()
    for row, i in enumerate(batch):
        start, length = starts[row], LENGTHS[i]
        assert torch.equal(padded[row, :length], alone[i]), (batch, i)
        assert torch.equal(flat[start : start + length], alone_packed[i]), (batch, i)


def test_the_gated_delta_rule_answers_each_row_alone_or_in_any_batch():
    device, kernels = _cuda()
    delta = kernels.select("chunk_gated_delta_rule")
    if delta.source != "fla":
        pytest.skip("FLA's chunked gated delta rule is not installed")
    eos = builtin.lookup("vllm-sr/Decision-2.0-Eos-0.8B")
    recorded = eos.kernel_choices.get(f"cuda:{device.arch}")
    choices = KernelChoices(recorded) if recorded else None
    assert choices is None or choices.install() is None
    generator = torch.Generator(device=CUDA).manual_seed(0)

    def normal(shape):
        return torch.randn(shape, generator=generator, device=CUDA).bfloat16()

    def gate(shape):
        return -torch.rand(shape, generator=generator, device=CUDA) * 2

    def beta(shape):
        return torch.rand(shape, generator=generator, device=CUDA).bfloat16()

    fills = (normal, normal, normal, gate, beta)
    shapes = ((HEADS, DIM),) * 3 + ((HEADS,),) * 2
    rows = [
        [fill((n, *shape)) for fill, shape in zip(fills, shapes, strict=True)]
        for n in LENGTHS
    ]

    def rule(inputs, packed=None):
        extra = {}
        if packed is not None:
            extra = {
                "cu_seqlens": packed.cu_seqlens,
                "cu_seqlens_cpu": packed.cu_seqlens_cpu,
            }
        out, _ = delta.fn(*inputs, use_qk_l2norm_in_kernel=True, **extra)
        return out

    def one(row):
        return [x[None] for x in row]

    with torch.inference_mode(), choices.scope() if choices else nullcontext():
        alone = [rule(one(row))[0] for row in rows]
        alone_packed = [rule(one(row), Packed([len(row[0])], CUDA))[0] for row in rows]
        for batch in BATCHES:
            columns = [[row[x] for row in rows] for x in range(len(fills))]
            padded = rule(
                [_padded(c, batch, f) for c, f in zip(columns, fills, strict=True)]
            )
            packed = Packed([LENGTHS[i] for i in batch], CUDA)
            flat = rule(
                [torch.cat([c[i] for i in batch])[None] for c in columns], packed
            )
            _check(batch, padded, flat[0], packed, alone, alone_packed)


def test_the_exact_causal_convolution_answers_each_row_alone_or_in_any_batch():
    _, kernels = _cuda()
    conv = kernels.select("causal_conv1d").fn
    generator = torch.Generator(device=CUDA).manual_seed(1)

    def normal(shape):
        return torch.randn(shape, generator=generator, device=CUDA).bfloat16()

    weight = normal((CHANNELS, WINDOW)) * 0.3
    rows = [normal((n, CHANNELS)) for n in LENGTHS]

    def convolve(x):
        return conv(x.transpose(1, 2), weight, None, activation="silu").transpose(1, 2)

    def convolve_packed(x, packed):
        return packed.ungapped(convolve(packed.gapped(x, WINDOW)), WINDOW)[0]

    with torch.inference_mode():
        alone = [convolve(row[None])[0] for row in rows]
        alone_packed = [
            convolve_packed(row[None], Packed([len(row)], CUDA)) for row in rows
        ]
        for batch in BATCHES:
            padded = convolve(_padded(rows, batch, normal))
            packed = Packed([LENGTHS[i] for i in batch], CUDA)
            flat = convolve_packed(torch.cat([rows[i] for i in batch])[None], packed)
            _check(batch, padded, flat, packed, alone, alone_packed)
