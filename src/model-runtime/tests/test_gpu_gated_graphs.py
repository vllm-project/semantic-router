"""GPU (CUDA): a model with gated adapters (the Vela 3.0 d3 sizes) replays graphs bit for bit.

The engine loads the vela3/3 fixture's gated text model twice, with graphs and without, and runs
batches with every adapter off, one adapter on every row and adapters on some rows, three times
each (first use eager, second captured, third replayed). The adapters on replay graphs of their own,
which read the gated rows from buffers, so one shape with the same adapters on as many other rows
replays the same graph. A span window on the noncausal base is a forward of its own layout, so it
replays the graphs of its adapter and window shape. vela3-turbo's base branches with every adapter
off, so its branched forwards replay the graphs of the plain base; its replay rows and span windows,
noncausal forwards with an adapter on, replay graphs of their own under the noncausal masks.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.engines.native.engine import NativeEngine  # noqa: E402
from vllm_srun.families.decision3.family import Decision3Family  # noqa: E402
from vllm_srun.plugins.base import (  # noqa: E402
    AdapterGate,
    BranchBatch,
    EngineOptions,
    ForwardBatch,
    GatedAdapterSpec,
    PackageRef,
)
from vllm_srun.testing import vela3_d3 as fixture  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.filterwarnings("ignore::UserWarning")]

# row lengths of a left-padded batch
ROWS = [[12, 30, 7], [40, 40, 40]]
GATES = [
    None,
    AdapterGate("decision"),
    AdapterGate("decision", (False, True, True)),
    AdapterGate("decision", (True, False, False)),
    AdapterGate("decision_df", (True, False, True)),
    AdapterGate(per_row=("decision", None, "decision_df")),
    AdapterGate(per_row=("decision_df", "decision", None)),
]
# token counts of single-row span windows
WINDOWS = [64, 90]


def load(tmp_path, variant, cases):
    """One engine per (gated, graphs) case over the fixture's base."""
    accelerator = CUDAAccelerator()
    if not accelerator.available():
        pytest.skip("needs a CUDA GPU")
    written = fixture.write_fixture(tmp_path / "pkg", variant, 5)
    family = Decision3Family()
    plain = family.describe(
        family.verify(PackageRef(written.parent / f"{written.name}-base"))
    )
    adapters = {
        name: GatedAdapterSpec(written / file, rank, alpha)
        for name, (file, rank, alpha, _first) in fixture.ADAPTERS.items()
    }
    gated = replace(plain, backbone=replace(plain.backbone, gated=adapters))
    device = accelerator.devices()[0]
    return [
        NativeEngine().load(
            gated if on else plain, accelerator, device, EngineOptions(graphs=graphs)
        )
        for on, graphs in cases
    ]


def rows(lengths, generator, adapter):
    width = max(lengths)
    input_ids = torch.zeros((len(lengths), width), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, n in enumerate(lengths):
        input_ids[row, width - n :] = torch.randint(5, 380, (n,), generator=generator)
        attention_mask[row, width - n :] = 1
    return ForwardBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        gather=torch.tensor([[width - n, width - 1] for n in lengths]),
        query=torch.tensor([width - 1] * len(lengths)),
        lengths=list(lengths),
        adapter=adapter,
    )


def test_gated_graphs_equal_the_eager_engine(tmp_path):
    graphed, eager = load(tmp_path, "text", ((True, True), (True, False)))
    assert graphed.graphs is not None and graphed.graphs.gate is graphed.gate
    generator = torch.Generator().manual_seed(5)
    batches = [
        rows(lengths, generator, adapter) for lengths in ROWS for adapter in GATES
    ]
    for _ in range(3):
        for batch in batches:
            got, want = graphed.forward(batch), eager.forward(batch)
            assert torch.equal(got.gathered, want.gathered), batch.adapter
            assert torch.equal(got.query, want.query), batch.adapter
    stats = graphed.receipt()["graphs"]
    # one graph per shape and adapters' row counts, which the two per-row gates share
    assert stats["captures"] == len(ROWS) * (len(GATES) - 1), stats
    assert stats["failed"] == 0, stats
    assert stats["replays"] > 0, stats


def test_an_adapter_changes_the_replayed_rows_only(tmp_path):
    (graphed,) = load(tmp_path, "text", ((True, True),))
    generator = torch.Generator().manual_seed(7)
    base = rows(ROWS[0], generator, None)
    off = graphed.forward(base).query.clone()
    every = graphed.forward(replace(base, adapter=AdapterGate("decision"))).query
    some = AdapterGate("decision", (False, True, False))
    for _ in range(3):
        got = graphed.forward(replace(base, adapter=some)).query
        assert torch.equal(got[0], off[0]) and torch.equal(got[2], off[2])
        assert torch.equal(got[1], every[1])


def test_span_windows_replay_the_graphs_of_their_adapter(tmp_path):
    graphed, eager = load(tmp_path, "text", ((True, True), (True, False)))
    generator = torch.Generator().manual_seed(11)
    batches = [
        replace(rows([n], generator, AdapterGate(route)), noncausal=True)
        for n in WINDOWS
        for route in ("span", "ner", "relation")
    ]
    # windows of several routes in one right-padded batch
    routed = rows(WINDOWS, generator, AdapterGate(per_row=("span", "ner")))
    batches.append(
        replace(
            routed,
            input_ids=routed.input_ids.flip(1),
            attention_mask=routed.attention_mask.flip(1),
            gather=torch.tensor([[0, n - 1] for n in WINDOWS]),
            query=torch.tensor([n - 1 for n in WINDOWS]),
            noncausal=True,
        )
    )
    for _ in range(3):
        for batch in batches:
            got, want = graphed.forward(batch), eager.forward(batch)
            assert torch.equal(got.gathered, want.gathered), batch.adapter
            assert torch.equal(got.query, want.query), batch.adapter
    stats = graphed.receipt()["graphs"]
    # one graph per window shape and adapter
    assert stats["captures"] == len(batches) and stats["failed"] == 0, stats
    assert stats["replays"] > 0, stats


def test_each_row_replays_as_its_adapter_alone(tmp_path):
    graphed, eager = load(tmp_path, "text", ((True, True), (True, False)))
    generator = torch.Generator().manual_seed(11)
    base = rows(ROWS[0], generator, None)
    mixed = ("decision_df", None, "decision")
    alone = [
        (
            replace(base, adapter=AdapterGate(name, tuple(n == name for n in mixed)))
            if name
            else base
        )
        for name in mixed
    ]
    want = [eager.forward(batch) for batch in alone]
    batch = replace(base, adapter=AdapterGate(per_row=mixed))
    for engine in (eager, graphed):
        for _ in range(3):
            got = engine.forward(batch)
            for row, single in enumerate(want):
                assert torch.equal(got.query[row], single.query[row]), row
                assert torch.equal(got.gathered[row], single.gathered[row]), row
    assert graphed.receipt()["graphs"]["replays"] > 0


def test_gated_branches_replay_the_base_graphs(tmp_path):
    graphed, plain = load(tmp_path, "turbo", ((True, True), (False, True)))
    assert graphed.static_branches() and graphed.branch_graphs is not None
    generator = torch.Generator().manual_seed(9)

    def ids(n):
        return torch.randint(5, 380, (n,), generator=generator).tolist()

    batches = [
        BranchBatch([ids(30)], [ids(9), ids(14)], [0, 0], None),
        BranchBatch([ids(21), ids(44)], [ids(6), ids(11), ids(8)], [0, 1, 1], None),
    ]
    for _ in range(3):
        for batch in batches:
            assert torch.equal(graphed.branch(batch), plain.branch(batch))
    stats = graphed.receipt()["branch_graphs"]
    assert stats["replays"] > 0 and stats["failed"] == 0, stats


def test_turbo_noncausal_rows_equal_the_eager_engine(tmp_path):
    graphed, eager = load(tmp_path, "turbo", ((True, True), (True, False)))
    assert graphed.noncausal_graphs is not None and eager.noncausal_graphs is None
    generator = torch.Generator().manual_seed(11)
    # replay rows, then span windows (one unpadded row each)
    batches = [
        replace(rows(lengths, generator, AdapterGate(name)), noncausal=True)
        for lengths, name in (
            (ROWS[0], "decision"),
            (ROWS[1], "decision_df"),
            ([WINDOWS[0]], "span"),
            ([WINDOWS[0]], "ner"),
        )
    ]
    for _ in range(3):
        for batch in batches:
            got, want = graphed.forward(batch), eager.forward(batch)
            assert torch.equal(got.gathered, want.gathered), batch.adapter
            assert torch.equal(got.query, want.query), batch.adapter
    stats = graphed.receipt()["noncausal_graphs"]
    # one graph per shape and adapter
    assert stats["captures"] == len(batches) and stats["failed"] == 0, stats
    assert stats["replays"] > 0, stats
