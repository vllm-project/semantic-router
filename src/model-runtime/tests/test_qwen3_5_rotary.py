"""Cached text RoPE tables in ``Qwen3_5Rotary``: exactness, growth, and cache reuse."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from vllm_srun.engines.native.models import qwen3_5
from vllm_srun.engines.native.models.qwen3_5 import (
    _TEXT_CACHE_MIN_CAP,
    Qwen3_5Rotary,
)
from vllm_srun.testing.fixtures import qwen3_5_config


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_text_rotary_matches_mrope_forward_exactly(dtype: torch.dtype) -> None:
    config = qwen3_5_config(384)
    rotary = Qwen3_5Rotary(config)
    batch, length = 3, 25
    x = torch.empty((batch, length, config["hidden_size"]), dtype=dtype)
    key = (x.device, dtype)

    # 1. Uniform range 0..length-1 matches full 3-plane MRoPE forward bit-for-bit.
    pos_3d = torch.arange(length).view(1, 1, -1).expand(3, batch, -1)
    want_cos, want_sin = rotary(x, pos_3d)
    got_cos, got_sin = rotary.forward_range(x, batch, length)
    assert got_cos.shape == want_cos.shape
    assert got_sin.shape == want_sin.shape
    assert torch.equal(got_cos, want_cos)
    assert torch.equal(got_sin, want_sin)

    # 2. Subsequent calls within the cached capacity reuse the exact same table tensors.
    first_cache = rotary._text_caches[key]
    assert first_cache[0].shape[0] == _TEXT_CACHE_MIN_CAP
    got_cos2, got_sin2 = rotary.forward_range(x, batch + 2, length - 5)
    assert rotary._text_caches[key] is first_cache
    want_cos2, want_sin2 = rotary(
        x, torch.arange(length - 5).view(1, 1, -1).expand(3, batch + 2, -1)
    )
    assert torch.equal(got_cos2, want_cos2)
    assert torch.equal(got_sin2, want_sin2)

    # 3. Arbitrary 2D text positions (packed, tree, forest) match 3-plane MRoPE forward bit-for-bit.
    positions = torch.tensor([[0, 1, 2, 0, 1, 5, 19], [0, 0, 3, 4, 8, 9, 12]])
    want_p_cos, want_p_sin = rotary(x, positions[None].expand(3, -1, -1))
    got_p_cos, got_p_sin = rotary.forward_positions(
        x, positions, int(positions.max().item()) + 1
    )
    assert rotary._text_caches[key] is first_cache
    assert torch.equal(got_p_cos, want_p_cos)
    assert torch.equal(got_p_sin, want_p_sin)


def test_cached_text_rotary_grows_keeps_replaced_tables_alive_and_separates_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = qwen3_5_config(384)
    rotary = Qwen3_5Rotary(config)
    x_bf16 = torch.empty((1, 16, config["hidden_size"]), dtype=torch.bfloat16)
    bf16_key = (x_bf16.device, torch.bfloat16)

    rotary.forward_range(x_bf16, 1, 16)
    first_cos, first_sin = rotary._text_caches[bf16_key]
    assert first_cos.shape[0] == _TEXT_CACHE_MIN_CAP
    first_cos_ptr, first_sin_ptr = first_cos.data_ptr(), first_sin.data_ptr()
    first_cos_ref = weakref.ref(first_cos)
    first_sin_ref = weakref.ref(first_sin)
    del first_cos, first_sin

    # Request beyond initial capacity grows the table (>= 2x), keeps the replaced table alive
    # (for previously captured device graphs), and remains bit-exact at tail positions.
    long_len = _TEXT_CACHE_MIN_CAP + 37
    got_cos, got_sin = rotary.forward_range(x_bf16, 1, long_len)
    grown_cache = rotary._text_caches[bf16_key]
    assert grown_cache[0].shape[0] >= _TEXT_CACHE_MIN_CAP * 2
    gc.collect()
    kept_cos, kept_sin = first_cos_ref(), first_sin_ref()
    assert kept_cos is not None and kept_sin is not None
    assert kept_cos.data_ptr() == first_cos_ptr and kept_sin.data_ptr() == first_sin_ptr
    assert (kept_cos, kept_sin) in rotary._retired_text_caches
    tail = torch.arange(long_len - 16, long_len).view(1, 1, -1).expand(3, 1, -1)
    want_tail_cos, want_tail_sin = rotary(x_bf16, tail)
    assert torch.equal(got_cos[:, -16:], want_tail_cos)
    assert torch.equal(got_sin[:, -16:], want_tail_sin)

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
    monkeypatch.setattr(qwen3_5, "_stream_capturing", lambda _device: True)
    cap_len = grown_cache[0].shape[0] + 19
    cap_cos, cap_sin = rotary.forward_range(x_bf16, 1, cap_len)
    assert cap_cos.shape == (1, cap_len, grown_cache[0].shape[1])
    assert cap_sin.shape == (1, cap_len, grown_cache[1].shape[1])
    assert rotary._text_caches[bf16_key] is grown_cache
    assert len(rotary._retired_text_caches) == retired_before
