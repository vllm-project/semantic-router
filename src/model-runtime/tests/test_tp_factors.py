"""The per-rank loader must slice branch factors in the base's coordinates."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.engines.native.parallel.adapters import branch_factors
from vllm_srun.engines.native.parallel.index import TensorInfo, inspect_headers
from vllm_srun.engines.native.parallel.layout import (
    Heads,
    ModelLayout,
    Segment,
    Split,
    Weight,
    compile_layout,
)
from vllm_srun.registry.artifacts import sha256_file
from vllm_srun.testing.fixtures import save


@pytest.mark.parametrize(
    "axis,split,starts",
    [
        (0, Split.QUERY, (0, 2, 4, 6)),
        (0, Split.KV, (0, 0, 4, 4)),
        (1, Split.CHANNEL, (0, 3, 6, 9)),
    ],
)
def test_factor_slices_follow_projection(tmp_path, axis, split, starts):
    path = tmp_path / "weights"
    save(
        {
            "base": torch.zeros((8, 12), dtype=torch.bfloat16),
            "a": torch.zeros((3, 12), dtype=torch.bfloat16),
            "b": torch.zeros((8, 3), dtype=torch.bfloat16),
        },
        path,
    )
    index = inspect_headers({"weights": (path, sha256_file(path))})
    a, b, source = index.tensors
    base = Weight("proj", (Segment(source, split),), axis)
    pair = branch_factors(base, a, b, name="test.proj", rank=3, alpha=6)
    assert pair.scale == 2
    assert (pair.a.name, pair.b.name) == ("test.proj.lora_a", "test.proj.lora_b")
    heads = Heads(4, 2, 4) if split is Split.KV else Heads(4, 2, 2)
    layout = ModelLayout((base, pair.a, pair.b), heads)
    for local, start in zip(
        compile_layout(layout, index, 4).ranks, starts, strict=True
    ):
        projection, down, up = local.weights
        assert down.dtype == up.dtype == torch.float32
        assert down.shape == (3, projection.shape[1])
        assert up.shape == (projection.shape[0], 3)
        assert down.copies[0].start == (start if axis == 1 else 0)
        assert up.copies[0].start == (start if axis == 0 else 0)


def test_reject_invalid_branch_factors():
    source = TensorInfo("model", "w", (4, 6), torch.float32)
    part = Segment(source, Split.CHANNEL)
    base = Weight("proj", (part,))
    a = TensorInfo("adapter", "a", (2, 6), torch.float32)
    b = TensorInfo("adapter", "b", (4, 2), torch.float32)
    for rank, alpha in ((0, 1), (2, float("inf")), (2, float("nan"))):
        with pytest.raises(ValueError, match="rank or scale"):
            branch_factors(base, a, b, name="x", rank=rank, alpha=alpha)
    for bad in (
        (part, part),
        (replace(part, length=2),),
        (replace(part, split=Split.QUERY_GATE),),
        (replace(part, split=Split.OWNER),),
    ):
        with pytest.raises(ValueError, match="projection"):
            branch_factors(replace(base, parts=bad), a, b, name="x", rank=2, alpha=1)
    for left, right in (
        (replace(a, shape=(2, 3)), b),
        (a, replace(b, shape=(2, 2))),
        (a, replace(b, key="a")),
    ):
        with pytest.raises(ValueError, match="factor pair"):
            branch_factors(base, left, right, name="x", rank=2, alpha=1)
