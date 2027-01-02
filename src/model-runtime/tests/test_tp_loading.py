"""Reconstruct fixture tensors from real, bounded safetensors reads."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm_srun.engines.native.models.branch_lora import Route
from vllm_srun.engines.native.parallel import weights
from vllm_srun.engines.native.parallel.adapters import (
    BranchAdapter,
    branch_factors,
    with_adapters,
)
from vllm_srun.engines.native.parallel.binding import bind, describe
from vllm_srun.engines.native.parallel.index import (
    TensorIndex,
    TensorInfo,
    inspect_headers,
)
from vllm_srun.engines.native.parallel.layout import (
    Heads,
    ModelLayout,
    Segment,
    Split,
    Weight,
    compile_layout,
)
from vllm_srun.engines.native.parallel.weights import (
    allocate,
    load_into,
    verify_receipts,
)
from vllm_srun.registry.artifacts import sha256_file
from vllm_srun.testing.fixtures import save

from .tp_simulation import simulate


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("kv", [2, 4])
def test_kv_row_reduction_requires_distinct_inputs(tmp_path, axis, kv):
    path = tmp_path / "kv.safetensors"
    shape = (1, kv) if axis else (kv, 1)
    weight = torch.arange(1, kv + 1, dtype=torch.float32).reshape(shape)
    save({"0.weight": weight}, path)
    index = inspect_headers({"base": (path, sha256_file(path))})
    sources = {"0.weight": index.tensors[0]}
    projections = {"0": (Split.KV, axis)}

    def model(rows, cols):
        with torch.device("meta"):
            return torch.nn.Sequential(torch.nn.Linear(cols, rows, bias=False))

    layout = describe(model(*shape), projections, sources, Heads(4, kv, 1))
    plan = compile_layout(layout, index, 4)

    def run(group):
        local = plan.for_rank(group.rank)
        targets = allocate(local, torch.device("cpu"))
        load_into(targets, index, local)
        module = model(1, 1)
        if axis and kv < group.size:
            with pytest.raises(ValueError, match="distinct KV shards"):
                bind(module, projections, local, targets, group)
            assert module[0].weight.is_meta
            return
        bind(module, projections, local, targets, group)
        x = torch.ones(1, 1)
        if axis:
            expected = torch.ones(1, kv) @ weight.T
        else:
            head = group.rank * kv // group.size
            expected = weight[head : head + 1]
        torch.testing.assert_close(module(x), expected)
        assert group.calls == (["0"] if axis else [])

    simulate(4, run)


@pytest.mark.parametrize("axis", [0, 1])
def test_shared_projection_cannot_be_owner_only(axis):
    source = TensorInfo("base", "0.weight", (1, 1), torch.float32)
    with torch.device("meta"):
        module = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    with pytest.raises(ValueError, match="output rank"):
        describe(module, {"0": (Split.OWNER, axis)}, {"0.weight": source})


@pytest.mark.parametrize("axis", [0, 1])
def test_replicated_projection_keeps_the_full_result_without_reduction(tmp_path, axis):
    path = tmp_path / "replicated.safetensors"
    save({"0.weight": torch.tensor([[2.0, 3.0]]), "0.bias": torch.ones(1)}, path)
    lora = tmp_path / "adapter.safetensors"
    save({"a": torch.ones(1, 2), "b": torch.ones(1, 1)}, lora)
    index = inspect_headers(
        {"base": (path, sha256_file(path)), "delta": (lora, sha256_file(lora))}
    )
    projections = {"0": (Split.REPLICATE, axis)}

    def model():
        with torch.device("meta"):
            return torch.nn.Sequential(torch.nn.Linear(2, 1))

    base = {t.key: t for t in index.tensors if t.file == "base"}
    delta = {t.key: t for t in index.tensors if t.file == "delta"}
    layout = describe(model(), projections, base)
    adapter = BranchAdapter("delta", 1, 1.0, {"0": (delta["a"], delta["b"])})
    plan = compile_layout(with_adapters(layout, [adapter]), index, 2)

    def run(group):
        local = plan.for_rank(group.rank)
        targets = allocate(local, torch.device("cpu"))
        load_into(targets, index, local)
        module = model()
        route = Route()
        bind(module, projections, local, targets, group, route=route, layers={"0": 0})
        x = torch.tensor([[4.0, 5.0]])
        torch.testing.assert_close(module(x), torch.tensor([[24.0]]))
        with route.on({"delta": torch.tensor([0])}, 1):
            torch.testing.assert_close(module(x), torch.tensor([[33.0]]))
        assert group.calls == []

    simulate(2, run)


def _fixture(tmp_path, interleaved):
    values = {
        "q": torch.arange((16 if interleaved else 8) * 6).reshape(-1, 6),
        "o": torch.arange(48).reshape(6, 8),
        "kv": torch.arange(24).reshape(4, 6),
        "gate_up": torch.arange(96).reshape(16, 6),
        "norm": torch.arange(6),
        "readout": torch.arange(18).reshape(3, 6),
        "a": torch.arange(16).reshape(2, 8),
        "b": torch.arange(12).reshape(6, 2),
    }
    if not interleaved:
        values["gate"] = values["q"] + 100
    files = {}
    for label in ("base", "adapter"):
        path = tmp_path / label
        save(
            {
                k: v.half()
                for k, v in values.items()
                if (k in ("a", "b")) == (label == "adapter")
            },
            path,
        )
        files[label] = (path, sha256_file(path))
    index = inspect_headers(files)
    meta = {t.key: t for t in index.tensors}
    out = Weight("o", (Segment(meta["o"], Split.QUERY),), axis=1)
    pair = branch_factors(out, meta["a"], meta["b"], name="branch", rank=2, alpha=4)
    packed = meta["gate_up"]
    weights = [
        Weight(
            "q", (Segment(meta["q"], Split.QUERY_GATE if interleaved else Split.QUERY),)
        ),
        out,
        pair.a,
        pair.b,
        Weight("kv", (Segment(meta["kv"], Split.KV),)),
        Weight(
            "ff",
            (Segment(packed, Split.CHANNEL, 0, 8), Segment(packed, Split.CHANNEL, 8)),
        ),
        Weight("norm", (Segment(meta["norm"], Split.REPLICATE),), aliases=("tied",)),
        Weight(
            "readout", (Segment(meta["readout"], Split.OWNER),), dtype=torch.float32
        ),
    ]
    if not interleaved:
        weights.append(Weight("gate", (Segment(meta["gate"], Split.QUERY),)))
    return values, index, ModelLayout(tuple(weights), Heads(4, 2, 2))


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("size", [2, 4])
def test_load_local_targets(tmp_path, interleaved, size, monkeypatch):
    values, index, layout = _fixture(tmp_path, interleaved)
    plan = compile_layout(layout, index, size, 1, chunk_bytes=16)
    original = TensorIndex.open
    reads = []

    class Slice:
        def __init__(self, view):
            self.view = view

        def __getitem__(self, span):
            result = self.view[span]
            assert result.numel() <= 4
            reads.append(result.numel() * result.element_size())
            return result

    @contextmanager
    def bounded(self, file):
        with original(self, file) as reader:
            yield SimpleNamespace(get_slice=lambda key: Slice(reader.get_slice(key)))

    monkeypatch.setattr(TensorIndex, "open", bounded)
    receipts = []
    shards = []
    for local in plan.ranks:
        targets = allocate(local, torch.device("cpu"))
        receipts.append(load_into(targets, index, local))
        shards.append(targets)
        assert targets["norm"] is targets["tied"]
        assert torch.equal(targets["norm"], values["norm"])
        if local.rank == 1:
            assert torch.equal(targets["readout"], values["readout"])
        else:
            assert "readout" not in targets
        assert torch.equal(targets["kv"], values["kv"].chunk(2)[2 * local.rank // size])
        assert torch.equal(targets["branch.lora_b"], values["b"])
        assert (
            targets["branch.lora_a"].dtype
            == targets["branch.lora_b"].dtype
            == torch.float32
        )
        actual = sum(
            t.numel() * t.element_size() for k, t in targets.items() if k != "tied"
        )
        assert local.budget().resident_bytes == actual
        assert local.budget().load_scratch_bytes == 16
    verify_receipts(plan, tuple(reversed(receipts)))
    assert sum(reads) == 2 * sum(
        t.numel() for s in shards for k, t in s.items() if k != "tied"
    )
    assert torch.equal(torch.cat([s["q"] for s in shards]), values["q"])
    if not interleaved:
        assert torch.equal(torch.cat([s["gate"] for s in shards]), values["gate"])
    assert torch.equal(torch.cat([s["o"] for s in shards], 1), values["o"])
    assert torch.equal(torch.cat([s["branch.lora_a"] for s in shards], 1), values["a"])
    for i, segment in enumerate(values["gate_up"].chunk(2)):
        assert torch.equal(torch.cat([s["ff"].chunk(2)[i] for s in shards]), segment)


def test_reject_misplaced_or_incomplete_writes(tmp_path):
    _, index, layout = _fixture(tmp_path, False)
    plan = compile_layout(layout, index, 2)
    reports = tuple(
        load_into(allocate(p, torch.device("cpu")), index, p) for p in plan.ranks
    )
    first, second = reports
    with pytest.raises(ValueError, match="incomplete"):
        verify_receipts(plan, (first,))
    with pytest.raises(ValueError, match="rank"):
        verify_receipts(plan, (first, first))
    for bad in (
        first.writes[:-1],
        tuple(replace(w, offset=0) if w.target == "ff" else w for w in first.writes),
        tuple(replace(w, key="kv") if w.target == "q" else w for w in first.writes),
    ):
        with pytest.raises(ValueError, match="writes"):
            verify_receipts(plan, (replace(first, writes=bad), second))


def test_reject_wrong_storage_before_copy(tmp_path):
    _, index, layout = _fixture(tmp_path, False)
    rank = compile_layout(layout, index, 2).for_rank(0)
    targets = allocate(rank, torch.device("cpu"))
    with pytest.raises(ValueError, match="snapshot"):
        load_into(targets, replace(index, digest="other"), rank)
    shared = bytearray(targets["q"].numel() * 2 + 2)
    with pytest.raises(ValueError, match="overlapping"):
        load_into(
            {
                **targets,
                **{
                    name: torch.frombuffer(
                        shared,
                        dtype=torch.float16,
                        count=targets[name].numel(),
                        offset=offset,
                    ).view_as(targets[name])
                    for offset, name in [(0, "q"), (2, "gate")]
                },
            },
            index,
            rank,
        )
    for bad in (
        {"tied": targets["norm"].clone()},
        {"gate": targets["q"]},
        {"gate": targets["gate"].float()},
        {"gate": targets["gate"].to("meta")},
        {"extra": targets["norm"]},
    ):
        with pytest.raises(ValueError):
            load_into({**targets, **bad}, index, rank)


def test_column_segments_and_repeated_tile(tmp_path, monkeypatch):
    path = tmp_path / "source"
    matrix = torch.arange(64, dtype=torch.float32).reshape(4, 16)
    save({"packed": matrix}, path)
    index = inspect_headers({"file": (path, sha256_file(path))})
    (source,) = index.tensors
    parts = (Segment(source, Split.CHANNEL, 0, 8), Segment(source, Split.CHANNEL, 8))
    plan = compile_layout(
        ModelLayout((Weight("ff", parts, axis=1),)), index, 2, chunk_bytes=16
    )
    local = plan.for_rank(1)
    targets = allocate(local, torch.device("cpu"))
    load_into(targets, index, local)
    assert torch.equal(targets["ff"], torch.cat([matrix[:, 4:8], matrix[:, 12:16]], 1))

    original = weights._tiles

    def duplicate_first(shape, limit):
        tiles = list(original(shape, limit))
        tiles[1] = tiles[0]
        yield from tiles

    monkeypatch.setattr(weights, "_tiles", duplicate_first)
    with pytest.raises(ValueError, match="tile coverage"):
        load_into(targets, index, local)
