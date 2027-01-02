"""Model declarations, inventory coverage and local head identities."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.engines.native.parallel.budget import kv_bytes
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


@pytest.mark.parametrize("kv,size", [(1, 4), (2, 4), (2, 2), (4, 2), (8, 1)])
def test_local_head_identity(kv, size):
    heads = Heads(8, kv, 16)
    for rank in range(size):
        local = heads.local(rank, size)
        for q in range(local.query_count):
            assert local.kv_start + q // local.groups == (local.query_start + q) // (
                8 // kv
            )
        assert local.head_dim == 16
        assert local.kv_count == max(kv // size, 1)
        assert local.kv_replicas == max(size // kv, 1)


def test_resolve_head_width_before_sharding():
    inferred = Heads.resolve(hidden=64, query=4, kv=2).local(1, 4)
    explicit = Heads.resolve(hidden=64, query=4, kv=2, head_dim=32).local(1, 4)
    assert (inferred.head_dim, inferred.groups) == (16, 1)
    assert (explicit.head_dim, explicit.groups) == (32, 1)
    with pytest.raises(ValueError):
        Heads.resolve(hidden=65, query=4, kv=2)


def test_muse_geometry():
    heads = Heads(32, 2, 128)
    for size in (2, 4):
        local = heads.local(1, size)
        assert local.kv_count == 1
        assert local.groups == 32 // size
        assert (
            kv_bytes(
                layers=52,
                tokens=65536,
                kv_heads=local.kv_count,
                head_dim=local.head_dim,
                element_bytes=2,
            )
            == 1744830464
        )
    assert heads.local(1, 4).query_start == 8
    assert heads.local(1, 4).kv_start == 0


def _index(tmp_path):
    path = tmp_path / "weights"
    save({"packed": torch.zeros(16, 3), "ignored": torch.ones(4)}, path)
    return inspect_headers({"weights": (path, sha256_file(path))})


def test_two_targets_share_one_source(tmp_path):
    index = _index(tmp_path)
    ignored, src = index.tensors
    assert src == TensorInfo("weights", "packed", (16, 3), torch.float32)
    gate = Weight("gate", (Segment(src, Split.CHANNEL, 0, 8),))
    up = Weight("up", (Segment(src, Split.CHANNEL, 8),))
    layout = ModelLayout((gate, up), ignored=(ignored,))
    plan = compile_layout(layout, index, 2)
    assert plan.digest == compile_layout(layout, index, 2).digest
    assert plan.digest != compile_layout(layout, index, 2, output_rank=1).digest
    assert plan.ranks[0].digest != plan.ranks[1].digest
    assert [w.copies[0].start for w in plan.for_rank(1).weights] == [4, 12]
    for rank in (-1, True, 2):
        with pytest.raises(ValueError):
            plan.for_rank(rank)
    for bad in (
        replace(layout, ignored=()),
        replace(layout, ignored=(ignored, src)),
        replace(layout, weights=(gate,)),
        replace(layout, weights=(gate, replace(up, name="gate"))),
        replace(layout, weights=(gate, replace(up, aliases=("gate",)))),
        replace(layout, weights=(gate, replace(up, axis=1))),
    ):
        with pytest.raises(ValueError):
            compile_layout(bad, index, 2)
    for start in (-1, 0, 7, 9, 16):
        bad_up = replace(up, parts=(Segment(src, Split.CHANNEL, start),))
        with pytest.raises(ValueError):
            compile_layout(replace(layout, weights=(gate, bad_up)), index, 2)


def test_fail_before_allocation(tmp_path):
    index = _index(tmp_path)
    ignored, src = index.tensors
    weight = Weight("x", (Segment(src, Split.CHANNEL),))
    layout = ModelLayout((weight,), ignored=(ignored,))
    for width, output in ((0, 0), (True, 0), (3, 0), (2, 2), (2, -1), (2, False)):
        with pytest.raises(ValueError):
            compile_layout(layout, index, width, output)
    for heads in (
        Heads(0, 2, 2),
        Heads(8, 0, 2),
        Heads(8, 3, 2),
        Heads(12, 3, 2),
        Heads(4, 2, 0),
    ):
        with pytest.raises(ValueError):
            compile_layout(replace(layout, heads=heads), index, 4)
    for part in (
        Segment(replace(src, dtype=torch.float16), Split.CHANNEL),
        Segment(replace(src, shape=(8, 6)), Split.CHANNEL),
        Segment(src, Split.KV),
        Segment(src, Split.QUERY),
        Segment(src, Split.QUERY_GATE),
    ):
        with pytest.raises(ValueError):
            compile_layout(
                ModelLayout((Weight("x", (part,)),), Heads(4, 2, 1), (ignored,)),
                index,
                4,
            )
