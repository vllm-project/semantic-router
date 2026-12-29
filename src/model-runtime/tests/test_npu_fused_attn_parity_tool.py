"""The NPU fused-attention probe keeps its inputs seeded and its failures recorded."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import npu_fused_attn_parity as probe


class FakeNpu:
    """The ``torch.npu`` counters ``run_case`` reads, without a device."""

    def __init__(self, peak_bytes: int = 2**30):
        self.peak_bytes = peak_bytes

    def empty_cache(self) -> None:
        pass

    def reset_peak_memory_stats(self) -> None:
        pass

    def synchronize(self, device=None) -> None:
        pass

    def max_memory_allocated(self) -> int:
        return self.peak_bytes


def test_parse_lengths_accepts_spaces_and_rejects_nonpositive():
    assert probe.parse_lengths("4096, 16384,32500") == (4096, 16384, 32500)
    for spec in ("", "0", "4096,0", "-1"):
        with pytest.raises(ValueError):
            probe.parse_lengths(spec)


def test_make_inputs_is_seeded_and_expands_grouped_kv():
    device = torch.device("cpu")
    query, key, value = probe.make_inputs(32, 16, 4, 256, torch.bfloat16, 7, device)
    again = probe.make_inputs(32, 16, 4, 256, torch.bfloat16, 7, device)
    assert query.shape == (1, 16, 32, 256)
    assert key.shape == (1, 16, 32, 256)
    assert value.shape == (1, 16, 32, 256)
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    assert all(
        torch.equal(left, right)
        for left, right in zip((query, key, value), again, strict=True)
    )
    # four KV heads expand to sixteen: heads 0-3 share KV head 0, head 4 is KV head 1
    assert torch.equal(key[:, 0], key[:, 1])
    assert not torch.equal(key[:, 0], key[:, 4])


def test_masks_are_all_true_boolean_views_of_the_expected_shapes():
    device = torch.device("cpu")
    broadcast = probe.broadcast_mask(48, device)
    assert broadcast.shape == (1, 1, 1, 48)
    assert broadcast.dtype == torch.bool and bool(broadcast.all())
    explicit = probe.key_mask(48, device)
    assert explicit.shape == (48, 48)
    assert explicit.dtype == torch.bool and bool(explicit.all())


def test_max_abs_delta_compares_in_float_precision():
    left = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    right = torch.tensor([1.0, 1.5], dtype=torch.bfloat16)
    assert probe.max_abs_delta(left, right) == 0.5


def test_run_case_times_and_checks_finiteness(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "npu", FakeNpu(peak_bytes=2**30), raising=False)

    def call():
        calls.append(1)
        return torch.ones(4)

    result = probe.run_case(call, 2)
    assert set(result) == {"s", "peak_gib", "finite"}
    assert result["finite"] is True
    assert result["peak_gib"] == 1.0
    # one warmup call, two timed calls, then one call for the finiteness check
    assert len(calls) == 4


def test_run_case_records_nonfinite_outputs(monkeypatch):
    monkeypatch.setattr(torch, "npu", FakeNpu(), raising=False)
    result = probe.run_case(lambda: torch.tensor([float("nan")]), 2)
    assert result["finite"] is False


def test_run_case_records_an_allocation_failure_instead_of_raising(monkeypatch):
    monkeypatch.setattr(torch, "npu", FakeNpu(), raising=False)

    def oom():
        raise torch.OutOfMemoryError("NPU out of memory. Tried to allocate 80.00 GiB")

    result = probe.run_case(oom, 2)
    assert result["error"].startswith("OutOfMemoryError: NPU out of memory")


def fake_fusion_attention(query, key, value, head_num, layout, **kwargs):
    """The op's dense contract in eager ops, enough for a CPU numeric check."""
    assert layout == "BNSD"
    scores = (
        torch.matmul(query.float(), key.float().transpose(-1, -2)) * kwargs["scale"]
    )
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, value.float()).to(query.dtype), None


def test_compare_numeric_measures_the_slot_against_all_references(monkeypatch):
    monkeypatch.setattr(torch, "npu", FakeNpu(), raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fusion_attention=fake_fusion_attention, __version__="test"),
    )
    result = probe.compare_numeric(8, 17, torch.device("cpu"))
    assert result["length"] == 8
    assert result["slot_vs_reference_no_mask"] < 0.01
    assert result["slot_vs_reference_key_mask"] < 0.01
    assert result["slot_vs_reference_broadcast_mask"] < 0.01
    assert result["reference_key_mask_vs_no_mask"] < 0.01
