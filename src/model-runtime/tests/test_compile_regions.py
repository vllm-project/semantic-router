"""Model/layout topology keys and dynamic dispatch without Inductor codegen."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.accel.kernels import reference_kernels
from vllm_srun.engines.native.compiled import CompiledEncoders
from vllm_srun.engines.native.models import modernbert, ultrabert
from vllm_srun.testing.fixtures import modernbert_config
from vllm_srun.testing.vela3 import ultrabert_config


def test_ultrabert_region_boundaries_follow_attention_loop():
    stack = ultrabert.UltraBertBackbone(ultrabert_config(300)).eval()
    for width, chunks in ((1, 0), (2, 1), (1791, 1), (1792, 2), (2815, 2), (2816, 3)):
        layout = stack.padded(None, 1, width, "cpu")
        assert stack.compile_region(layout) == (chunks,)
        if width > 1:
            assert chunks == ultrabert.local_chunks(width)


def test_layout_regions_include_masks_packing_and_banded_call_boundaries(monkeypatch):
    monkeypatch.setattr(modernbert, "BAND_CALL_TOKENS", 16)

    def packed(width):
        group = modernbert.packed_group([width], 4, "cpu", width, band_from=1, block=8)
        return modernbert.Layout((group,))

    region = packed(33).compile_region()
    assert packed(34).compile_region() == packed(47).compile_region() == region
    assert packed(32).compile_region() != region  # Two calls, not three.
    assert packed(48).compile_region() != region  # No partial block.
    assert packed(49).compile_region() != region  # Four calls.
    assert replace(packed(33), order=torch.arange(33)).compile_region() != region
    assert replace(packed(33), restore=torch.arange(33)).compile_region() != region
    assert modernbert.Layout(packed(33).groups * 2).compile_region() != region
    plain = modernbert.padded_layout(None, 1, 33, 4, "cpu")
    mask = torch.ones(1, 33, dtype=torch.long)
    mask[:, -1] = 0
    padded = modernbert.padded_layout(mask, 1, 33, 4, "cpu")
    assert plain.compile_region() != padded.compile_region()
    assert plain.compile_region() != region


def test_modernbert_dynamic_widths_and_padding_do_not_exhaust_guards(dynamo_capture):
    stack = modernbert.ModernBertBackbone(modernbert_config(300)).eval()
    stack.kernels = reference_kernels("cpu")
    compiled = CompiledEncoders()
    compiled.started = True
    exits = (1, stack.num_layers)
    try:
        for padding in (False, True, False, True):
            for width in range(32, 225, 16):
                ids = torch.ones(1, width, dtype=torch.long)
                mask = torch.ones_like(ids)
                if padding:
                    mask[:, -2:] = 0
                layout = stack.padded(mask, 1, width, "cpu")
                with torch.inference_mode():
                    expected = stack.encode(ids, layout, exits, True)
                    actual = compiled.encode(stack, None, ids, layout, exits, True)
                assert actual.keys() == expected.keys() == set(exits)
                assert all(torch.equal(actual[k], expected[k]) for k in exits)
        assert len(dynamo_capture.graphs) == 2
        assert compiled.stats["backbone"]["entries"] == 2
    finally:
        compiled.close()


@pytest.mark.parametrize("architecture", ["modernbert", "ultrabert"])
def test_packed_banded_regions_preserve_outputs_and_reuse_graphs(
    dynamo_capture, monkeypatch, architecture
):
    monkeypatch.setattr(modernbert, "BAND_BLOCK", 8)
    monkeypatch.setitem(modernbert.BAND_FROM, "cpu", 1)
    monkeypatch.setattr(modernbert, "BAND_CALL_TOKENS", 16)
    if architecture == "modernbert":
        stack = modernbert.ModernBertBackbone(modernbert_config(300)).eval()
    else:
        stack = ultrabert.UltraBertBackbone(ultrabert_config(300)).eval()
    stack.kernels = reference_kernels("cpu")
    compiled = CompiledEncoders()
    compiled.started = True
    exits = (1, stack.num_layers)
    try:
        counts = []
        for _ in range(2):
            # Both sides of block and call boundaries, with different packed
            # structures: one row, one grid of two rows, and two unequal grids.
            for width in (31, 32, 33, 34, 47, 48, 49):
                for lengths in ([width], [width, width - 2], [3, width]):
                    layout = stack.packed(lengths, "cpu")
                    ids = torch.ones(sum(lengths), dtype=torch.long)
                    with torch.inference_mode():
                        expected = stack.encode(ids, layout, exits, False)
                        actual = compiled.encode(stack, None, ids, layout, exits, False)
                    assert actual.keys() == expected.keys() == set(exits)
                    assert all(torch.equal(actual[k], expected[k]) for k in exits)
            counts.append(len(dynamo_capture.graphs))
        assert counts[0] == counts[1]
        assert compiled.stats["backbone"]["evictions"] == 0
    finally:
        compiled.close()
