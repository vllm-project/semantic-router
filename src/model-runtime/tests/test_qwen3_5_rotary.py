"""Cached text RoPE tables in ``Qwen3_5Rotary``: parity, growth, and cache reuse."""

from __future__ import annotations

import gc
import types
import weakref

import pytest
import torch
from vllm_srun.engines.native import encoder
from vllm_srun.engines.native.models import qwen3_5
from vllm_srun.engines.native.models.qwen3_5 import (
    _TEXT_CACHE_INIT_CAP,
    Qwen3_5Rotary,
)
from vllm_srun.testing.fixtures import qwen3_5_config


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [25, 339])
def test_cached_text_rotary_matches_mrope_forward(
    dtype: torch.dtype, length: int
) -> None:
    config = qwen3_5_config(384)
    rotary = Qwen3_5Rotary(config)
    batch = 3
    x = torch.empty((batch, length, config["hidden_size"]), dtype=dtype)
    key = (x.device, dtype)

    # CPU sin/cos rounding can depend on the table length and layout (e.g. the
    # 339-token Decision 3 fixture). Allow one FP32 epsilon, keeping BF16 exact.
    atol = torch.finfo(torch.float32).eps if dtype == torch.float32 else 0.0

    # 1. Compare a uniform range against the full 3-plane MRoPE forward.
    pos_3d = torch.arange(length).view(1, 1, -1).expand(3, batch, -1)
    want_cos, want_sin = rotary(x, pos_3d)
    got_cos, got_sin = rotary.forward_range(x, batch, length)
    torch.testing.assert_close(got_cos, want_cos, rtol=0, atol=atol)
    torch.testing.assert_close(got_sin, want_sin, rtol=0, atol=atol)

    # 2. Subsequent calls within the cached capacity reuse the exact same table tensors.
    first_cache = rotary._text_caches[key]
    assert first_cache[0].shape[0] == _TEXT_CACHE_INIT_CAP
    got_cos2, got_sin2 = rotary.forward_range(x, batch + 2, length - 5)
    assert rotary._text_caches[key] is first_cache
    want_cos2, want_sin2 = rotary(
        x, torch.arange(length - 5).view(1, 1, -1).expand(3, batch + 2, -1)
    )
    torch.testing.assert_close(got_cos2, want_cos2, rtol=0, atol=atol)
    torch.testing.assert_close(got_sin2, want_sin2, rtol=0, atol=atol)

    # 3. Arbitrary 2D text positions (packed, tree, forest) match the same reference.
    positions = torch.tensor([[0, 1, 2, 0, 1, 5, 19], [0, 0, 3, 4, 8, 9, 12]])
    want_p_cos, want_p_sin = rotary(x, positions[None].expand(3, -1, -1))
    got_p_cos, got_p_sin = rotary.forward_positions(
        x, positions, int(positions.max().item()) + 1
    )
    assert rotary._text_caches[key] is first_cache
    torch.testing.assert_close(got_p_cos, want_p_cos, rtol=0, atol=atol)
    torch.testing.assert_close(got_p_sin, want_p_sin, rtol=0, atol=atol)


def test_cached_text_rotary_grows_keeps_replaced_tables_alive_and_separates_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = qwen3_5_config(384, max_position_embeddings=512)
    rotary = Qwen3_5Rotary(config)
    x_bf16 = torch.empty((1, 16, config["hidden_size"]), dtype=torch.bfloat16)
    bf16_key = (x_bf16.device, torch.bfloat16)

    # Small max_position_embeddings bounds the initial table size instead of over-allocating.
    rotary.forward_range(x_bf16, 1, 16)
    first_cos, first_sin = rotary._text_caches[bf16_key]
    assert first_cos.shape[0] == 512
    first_cos_ptr, first_sin_ptr = first_cos.data_ptr(), first_sin.data_ptr()
    first_cos_ref = weakref.ref(first_cos)
    first_sin_ref = weakref.ref(first_sin)
    del first_cos, first_sin

    # Request beyond initial capacity grows the table (>= 2x), keeps the replaced table alive
    # (for previously captured device graphs), and remains bit-exact at tail positions.
    long_len = 512 + 37
    got_cos, got_sin = rotary.forward_range(x_bf16, 1, long_len)
    grown_cache = rotary._text_caches[bf16_key]
    assert grown_cache[0].shape[0] >= 512 * 2
    gc.collect()
    kept_cos, kept_sin = first_cos_ref(), first_sin_ref()
    assert kept_cos is not None and kept_sin is not None
    assert kept_cos.data_ptr() == first_cos_ptr and kept_sin.data_ptr() == first_sin_ptr
    assert (kept_cos, kept_sin) in rotary._retired_text_caches
    tail = torch.arange(long_len - 16, long_len).view(1, 1, -1).expand(3, 1, -1)
    want_tail_cos, want_tail_sin = rotary(x_bf16, tail)
    assert torch.equal(got_cos[:, -16:], want_tail_cos)
    assert torch.equal(got_sin[:, -16:], want_tail_sin)

    # Large max_position_embeddings caps the initial allocation at _TEXT_CACHE_INIT_CAP.
    large_rotary = Qwen3_5Rotary(qwen3_5_config(384, max_position_embeddings=262_144))
    large_rotary.forward_range(x_bf16, 1, 16)
    assert large_rotary._text_caches[bf16_key][0].shape[0] == _TEXT_CACHE_INIT_CAP

    # Switching dtype caches separately without evicting or rebuilding the bfloat16 table.
    x_fp32 = torch.empty((1, 16, config["hidden_size"]), dtype=torch.float32)
    fp32_cos, fp32_sin = rotary.forward_range(x_fp32, 1, 16)
    assert fp32_cos.dtype == torch.float32 and fp32_sin.dtype == torch.float32
    assert rotary._text_caches[bf16_key] is grown_cache
    want_fp32_cos, want_fp32_sin = rotary(
        x_fp32, torch.arange(16).view(1, 1, -1).expand(3, 1, -1)
    )
    assert torch.equal(fp32_cos, want_fp32_cos)
    assert torch.equal(fp32_sin, want_fp32_sin)

    # Growing while stream capture is active leaves cached and retired tables untouched.
    retired_before = len(rotary._retired_text_caches)
    monkeypatch.setattr(qwen3_5, "is_stream_capturing", lambda _device: True)
    cap_len = grown_cache[0].shape[0] + 19
    cap_cos, cap_sin = rotary.forward_range(x_bf16, 1, cap_len)
    assert cap_cos.shape == (1, cap_len, grown_cache[0].shape[1])
    assert cap_sin.shape == (1, cap_len, grown_cache[1].shape[1])
    assert rotary._text_caches[bf16_key] is grown_cache
    assert len(rotary._retired_text_caches) == retired_before


def test_is_stream_capturing_delegates_through_graph_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert encoder.is_stream_capturing(torch.device("cpu")) is False

    fake_active = types.SimpleNamespace(
        is_available=lambda: True,
        is_current_stream_capturing=lambda: True,
    )
    monkeypatch.setattr(encoder, "graph_module", lambda _device: fake_active)
    assert encoder.is_stream_capturing(torch.device("cpu")) is True

    fake_unavailable = types.SimpleNamespace(
        is_available=lambda: False,
        is_current_stream_capturing=lambda: True,
    )
    monkeypatch.setattr(encoder, "graph_module", lambda _device: fake_unavailable)
    assert encoder.is_stream_capturing(torch.device("cpu")) is False
