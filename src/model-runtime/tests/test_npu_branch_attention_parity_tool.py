"""CPU coverage for the branched-attention NPU parity tool helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import npu_branch_attention_parity as probe


def test_cases_cover_the_review_shapes():
    by_name = {name: (query, key, causal) for name, query, key, causal in probe.CASES}
    assert by_name["short_equal_causal"] == (64, 64, True)
    assert by_name["short_q_long_k_causal"] == (17, 4096, True)
    assert by_name["non_causal"] == (17, 4096, False)


def test_make_inputs_is_seeded_and_in_tnd_layout():
    device = torch.device("cpu")
    query, key, value = probe.make_inputs(8, 17, 7, device)
    again = probe.make_inputs(8, 17, 7, device)
    assert query.shape == (8, probe.HEADS, probe.HEAD_DIM)
    assert key.shape == (17, probe.KV_HEADS, probe.HEAD_DIM)
    assert value.shape == (17, probe.KV_HEADS, probe.HEAD_DIM)
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    assert all(
        torch.equal(left, right)
        for left, right in zip((query, key, value), again, strict=True)
    )


def test_max_abs_delta_compares_in_float_precision():
    left = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    right = torch.tensor([1.0, 1.5], dtype=torch.bfloat16)
    assert probe.max_abs_delta(left, right) == 0.5
