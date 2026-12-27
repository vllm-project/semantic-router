"""The NPU fused infer-attention wrapper with ``torch_npu`` faked: unit-tested without torch_npu or a device."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from vllm_srun.accel import npu_attention, npu_fused


@pytest.fixture
def fake_torch_npu(monkeypatch):
    """A torch_npu module carrying the fused infer-attention op, recording its kwargs."""
    calls = []

    def fused_infer_attention(**kwargs):
        calls.append(kwargs)
        return torch.zeros_like(kwargs["query"]), None

    module = SimpleNamespace(
        npu_fused_infer_attention_score=fused_infer_attention,
        __version__="2.10.0.test",
    )
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return calls


def test_fused_infer_attention_uses_tnd_for_a_causal_segment(fake_torch_npu):
    """A causal segment runs the op in TND layout with the compressed 2048 causal mask."""
    torch.manual_seed(0)
    query = torch.randn(17, 16, 256, dtype=torch.bfloat16)
    key = torch.randn(41, 4, 256, dtype=torch.bfloat16)
    value = torch.randn(41, 4, 256, dtype=torch.bfloat16)
    out = npu_attention._fused_infer_attention(
        npu_attention._op(), query, key, value, causal=True, scale=0.125
    )
    assert out.shape == query.shape
    assert len(fake_torch_npu) == 1
    kwargs = fake_torch_npu[0]
    assert kwargs["input_layout"] == "TND"
    assert kwargs["actual_seq_lengths"] == [17]
    assert kwargs["actual_seq_lengths_kv"] == [41]
    assert kwargs["num_heads"] == 16
    assert kwargs["num_key_value_heads"] == 4
    assert kwargs["scale"] == 0.125
    assert kwargs["sparse_mode"] == 3
    assert kwargs["pre_tokens"] == 2147483647
    assert kwargs["next_tokens"] == 0
    mask = kwargs["atten_mask"]
    assert mask.shape == (2048, 2048)
    assert mask.dtype == torch.bool
    assert bool(mask[0, 0]) is False
    assert bool(mask[0, 1]) is True
    assert bool(mask[2047, 2047]) is False


def test_fused_infer_attention_leaves_a_noncausal_segment_mask_free(fake_torch_npu):
    """A non-causal segment runs sparse_mode=0 with no mask."""
    query = torch.randn(4, 2, 8, dtype=torch.bfloat16)
    key = torch.randn(6, 1, 8, dtype=torch.bfloat16)
    npu_attention._fused_infer_attention(
        npu_attention._op(), query, key, key, causal=False, scale=0.5
    )
    kwargs = fake_torch_npu[0]
    assert kwargs["sparse_mode"] == 0
    assert "atten_mask" not in kwargs
    assert "pre_tokens" not in kwargs
    assert "next_tokens" not in kwargs


def test_fused_infer_attention_contiguizes_its_inputs(fake_torch_npu):
    """Non-contiguous segment slices are made contiguous for the TND layout."""
    query = torch.randn(16, 17, 256, dtype=torch.bfloat16).transpose(0, 1)
    key = torch.randn(4, 41, 256, dtype=torch.bfloat16).transpose(0, 1)
    assert not query.is_contiguous()
    npu_attention._fused_infer_attention(
        npu_attention._op(), query, key, key, causal=True, scale=0.125
    )
    kwargs = fake_torch_npu[0]
    assert kwargs["query"].is_contiguous()
    assert kwargs["key"].is_contiguous()
    assert kwargs["value"].is_contiguous()


def test_causal_mask_is_cached_per_device():
    """The 2048 causal mask is built once per device and reused."""
    first = npu_attention.causal_mask(torch.device("cpu"))
    again = npu_attention.causal_mask(torch.device("cpu"))
    assert first is again
    assert first.shape == (npu_attention.MASK_SIDE, npu_attention.MASK_SIDE)


def test_attention_stays_off_the_npu_and_without_the_op(fake_torch_npu, monkeypatch):
    """Off the NPU (and when the op is missing) the caller keeps SDPA."""
    query = torch.randn(4, 2, 8, dtype=torch.bfloat16)
    assert npu_attention.attention(query, query, query, causal=True, scale=0.5) is None
    assert fake_torch_npu == []
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="2.10.0.test")
    )
    assert npu_attention._op() is None


def _npu_query(*, dtype=torch.bfloat16, head_dim=8):
    return SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        dtype=dtype,
        shape=(4, 2, head_dim),
    )


def test_attention_requires_the_opt_in(fake_torch_npu, monkeypatch):
    """A measured SoC alone keeps SDPA until the deployment opts in."""
    monkeypatch.delenv(npu_fused.FUSED_ATTN_ENV, raising=False)
    monkeypatch.setattr(npu_attention, "_device_soc", lambda device: "ascend910_93")
    query = _npu_query()
    assert npu_attention.attention(query, query, query, causal=True, scale=0.5) is None
    assert fake_torch_npu == []


def test_attention_requires_a_measured_soc(fake_torch_npu, monkeypatch):
    """The opt-in alone keeps SDPA on an unmeasured SoC."""
    monkeypatch.setenv(npu_fused.FUSED_ATTN_ENV, "1")
    monkeypatch.setattr(npu_attention, "_device_soc", lambda device: "ascend910b")
    query = _npu_query()
    assert npu_attention.attention(query, query, query, causal=True, scale=0.5) is None
    assert fake_torch_npu == []


def test_attention_uses_the_fused_op_on_a_measured_soc_with_the_opt_in(
    fake_torch_npu, monkeypatch
):
    """Measured SoC plus opt-in reaches the fused TND op."""
    monkeypatch.setenv(npu_fused.FUSED_ATTN_ENV, "1")
    monkeypatch.setattr(npu_attention, "_device_soc", lambda device: "ascend910_93")
    calls = []

    def fake_fused(op, query, key, value, *, causal, scale):
        calls.append((query, key, value, causal, scale))
        return "fused-out"

    monkeypatch.setattr(npu_attention, "_fused_infer_attention", fake_fused)
    query = _npu_query()
    assert (
        npu_attention.attention(query, query, query, causal=False, scale=0.25)
        == "fused-out"
    )
    assert calls == [(query, query, query, False, 0.25)]


def test_device_soc_reads_the_measured_device_name(monkeypatch):
    """Ascend910_9362 resolves to the measured ascend910_93 soc_version."""
    fake_npu = SimpleNamespace(
        get_device_properties=lambda index: SimpleNamespace(name="Ascend910_9362")
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    assert npu_attention._device_soc(SimpleNamespace(index=0)) == "ascend910_93"
