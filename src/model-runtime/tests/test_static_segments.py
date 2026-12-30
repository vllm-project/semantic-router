"""A tree of segments in one static forward (``models/static_segments.py``) against its levels, on the tiny random
backbone of ``test_segments.py``: FP32 on the CPU, where the static layout runs a segment at a time.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm_srun.engines.native import engine, fast
from vllm_srun.engines.native.models.branch import pack_layout
from vllm_srun.engines.native.models.segments import Kept
from vllm_srun.engines.native.models.static_segments import (
    Segment,
    SegmentShape,
    coarse,
    segment_layout,
)
from vllm_srun.plugins.base import SegmentBatch

from .test_recurrence import TOLERANCE
from .test_segments import LOOPS, STATES, TREE, adapter, directory, load  # noqa: F401

# What a request holds: the kept states, and the segments behind them.
CASES = {
    "one state kept, one read here": (["first", None], ["pre", "a", "b", "c", "dot"]),
    "both states kept": (["first", "second"], list(TREE)),
    "nothing kept": ([None, None], ["pre", "c", "dot"]),
    "one region": (["first", "second"], ["pre", "c", "dot"]),
    # ``a``, ``b`` and ``d`` stand behind preambles, so what these stand behind is read first.
    "nothing kept, three deep": ([None, None], list(TREE)),
}
# The largest gap of an adapted, looped tree: its hidden states are far larger than the plain backbone's.
ADAPTED = 5e-4


def batch(case: str, adapted: bool) -> SegmentBatch:
    keys, names = CASES[case]
    place = {"state 0": 0, "state 1": 1} | {n: i + 2 for i, n in enumerate(names)}
    on = ("x", 0) if adapted else None
    # A state read here runs the adapter too, as an extension's own read does; a kept one is the backbone's.
    roots = [on if key is None else None for key in keys]
    return SegmentBatch(
        [*STATES, *(TREE[n][0] for n in names)],
        [None, None, *(place[TREE[n][1]] for n in names)],
        [(0, 3, 69), (1,), *((0, len(TREE[n][0]) - 1) for n in names)],
        [*roots, *(on if n in ("pre", "a", "c", "dot") else None for n in names)],
        None,
        [*keys, *[None] * len(names)],
    )


class Runner:
    """Stands in for the graphs, so that the engine pads to a bucket: it runs the forward it is given."""

    max_tokens = 4096

    def __init__(self) -> None:
        self.shapes: list[SegmentShape] = []

    def run(self, key, inputs, body, tokens):
        self.shapes.append(key[1])
        return body(*map(fast.fresh, inputs))


class Poisoned(fast.SharedBuffers):
    """Buffers that start as NaN, so that a place read before it is written shows in the answer."""

    def take(self, place, shape, dtype, device, make=None):
        def poison(size, *, dtype, device):
            value = float("nan") if dtype.is_floating_point else -(1 << 30)
            return torch.full((size,), value, dtype=dtype, device=device)

        return super().take(place, shape, dtype, device, poison)


class SharedRunner(Runner):
    """Stands in for graphs that share their inputs' and outputs' memory."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = Poisoned()

    def run(self, key, inputs, body, tokens):
        self.shapes.append(key[1])
        given = [self.shared.input(i, value) for i, value in enumerate(inputs)]
        return self.shared.outputs(body(*given))


def padded(engine, monkeypatch, runner: Runner | None = None) -> Runner:
    runner = runner or Runner()
    monkeypatch.setattr(engine, "static_branches", lambda: True)
    monkeypatch.setattr(engine, "segment_graphs", runner)
    return runner


@pytest.mark.parametrize("bucket", [False, True], ids=["exact", "bucket"])
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("adapted", [False, True], ids=["plain", "adapted"])
@pytest.mark.parametrize("loop", ["plain", "all"])
def test_one_forward_computes_what_the_levels_do(
    directory, adapter, loop, adapted, case, bucket, monkeypatch  # noqa: F811
):
    engine = load(directory, LOOPS[loop], adapter if adapted else None)
    asked = batch(case, adapted)
    engine.static_trees = False
    engine.segments(asked)  # the kept states are read and kept
    want = engine.segments(asked)
    engine.static_trees = True
    runner = padded(engine, monkeypatch) if bucket else None
    held = engine._held(asked.keys, len(asked.ids))
    first = engine._read_first(asked, held)
    assert first == ([0, 1] if "three" in case else [])
    levels = []
    monkeypatch.setattr(engine, "_segments_by_level", lambda *of: levels.append(of))
    got = engine.segments(asked)
    assert not levels
    assert [part.shape for part in got] == [part.shape for part in want]
    gap = max((a - b).abs().max().item() for a, b in zip(got, want, strict=True))
    assert gap < (ADAPTED if adapted else TOLERANCE)
    if runner is not None:
        assert len(runner.shapes) == (2 if first else 1)
        for shape in runner.shapes:
            assert shape.state_rows % 64 == 0 and shape.block_rows % 64 == 0


def test_forwards_of_every_shape_share_their_memory(
    directory, adapter, monkeypatch  # noqa: F811
):
    """One set of inputs and outputs serves trees of any shape in turn, whatever the last one left there."""
    engine = load(directory, LOOPS["all"], adapter)
    asked = [batch(case, True) for case in CASES] + [batch("one region", False)]
    engine.static_trees = False
    want = []
    for tree in asked:
        engine.contexts = None
        engine.segments(tree)
        want.append(engine.segments(tree))
    engine.static_trees = True
    runner = padded(engine, monkeypatch, SharedRunner())
    for _ in range(2):
        for tree, answers in zip(asked, want, strict=True):
            engine.contexts = None
            for _ in range(2):  # its states read here, then kept
                got = engine.segments(tree)
                pairs = zip(got, answers, strict=True)
                assert max((a - b).abs().max().item() for a, b in pairs) < ADAPTED
    assert len(set(runner.shapes)) > 4


def test_a_state_is_read_first_where_its_tree_is_deep_or_a_later_batch_needs_it(
    directory, adapter  # noqa: F811
):
    engine = load(directory, None, adapter)
    engine.static_trees = True
    asked = batch("both states kept", False)
    assert engine._read_first(asked, {0: None, 1: None}) == []
    # The second state is to be kept; without its key it is only the root of a tree three deep.
    assert engine._read_first(asked, {0: None}) == [1]
    asked.keys = None
    assert engine._read_first(asked, {0: None}) == [1]
    shallow = batch("one region", False)
    shallow.keys = None
    assert engine._read_first(shallow, {}) == []
    # Four deep, or an adapter that starts at a later layer: level by level.
    deeper = batch("nothing kept, three deep", False)
    deeper.parents[4] = 3
    assert engine._read_first(deeper, {}) is None
    late = batch("one region", True)
    late.adapters[2] = ("x", 3)
    assert engine._read_first(late, {0: None, 1: None}) is None


@pytest.mark.parametrize("loop", ["plain", "all"])
def test_a_state_read_first_is_kept_for_later_batches(directory, loop):  # noqa: F811
    """What the static layout keeps serves both ways of running what stands behind it."""
    engine = load(directory, LOOPS[loop])
    asked = batch("both states kept", False)
    want = engine.segments(asked)
    engine.contexts = None
    engine.static_trees = True
    fresh = engine.segments(asked)
    assert len(engine.contexts) == 2
    behind = engine.segments(asked)
    engine.static_trees = False
    levels = engine.segments(asked)
    for got in (fresh, behind, levels):
        gap = max((a - b).abs().max().item() for a, b in zip(got, want, strict=True))
        assert gap < TOLERANCE


def test_a_loop_over_questions_runs_level_by_level(directory):  # noqa: F811
    engine = load(directory, LOOPS["questions"])
    engine.static_trees = True
    asked = batch("one region", False)
    assert engine._read_first(asked, {0: None, 1: None}) is None
    assert len(engine.segments(asked)) == len(asked.ids)


def segment(length: int, parent: int | None, first: int = 0, name=None) -> Segment:
    place = np.broadcast_to(np.arange(first, first + length), (3, length))
    return Segment(range(10, 10 + length), parent, place, (length - 1,), name)


def test_a_bucket_serves_every_tree_of_its_shape():
    kept = [Kept(rows=[np.arange(70)], after=[70], total=70)]
    slots = {"x": 0, "y": 1}

    def shape_of(front: int, back: int) -> SegmentShape:
        tree = [segment(front, 0, 70, "y")], [segment(back, 0, 70 + front, "x")]
        shape, values = segment_layout(*tree, kept, 4, slots)
        sizes = shape.int32_sizes() | shape.int64_sizes()
        assert {k: len(values[k]) for k in sizes} == sizes
        assert [len(flat) for flat in pack_layout(shape, values)] == [
            sum(shape.int32_sizes().values()),
            sum(shape.int64_sizes().values()),
        ]
        return shape

    assert shape_of(33, 50) == shape_of(40, 61)
    assert shape_of(33, 50) != shape_of(65, 50)


def test_the_listed_rows_and_leads_point_at_what_a_segment_continues_from():
    kept = [
        Kept(rows=[np.arange(9)], after=[9], total=9),
        Kept(rows=[np.arange(70)], after=[70], total=70),
    ]
    front = [segment(2, 1, 70, "y"), segment(5, None)]
    back = [segment(3, 0, 72, "x"), segment(4, 1, 5)]
    shape, values = segment_layout(front, back, kept, 4, {"x": 0, "y": 1}, gaps=True)
    leads = np.asarray(values["leads"]).reshape(-1, 3)
    # Behind the second kept state: its three lead rows, after the first state's.
    assert leads[0].tolist() == [-5, -6, -7]
    assert leads[1].tolist() == [-1, -1, -1]
    # A branch of a two-token preamble starts on what the preamble itself started from, then on its two tokens.
    assert leads[shape.state_segments].tolist() == [-7, 0, 1]
    assert leads[shape.state_segments + 1].tolist() == [4, 5, 6]
    assert values["origin"][:3] == [2, 0, 0]
    assert values["owner"][:3] == [0, 1, 2]
    routed = np.asarray(values["routed"])
    assert shape.adapters == ("x", "y") and shape.routed == (32, 32)
    assert routed[:3].tolist() == [64, 65, 66] and set(routed[3:32]) == {-1}
    assert routed[32:34].tolist() == [0, 1] and values["slots"] == [0, 1]
    # The first query segment reads the second state's keys, then its own rows behind all kept ones.
    cu = values["cu_keys"]
    first = np.asarray(values["block_keys"])[: cu[1]]
    assert first.tolist() == [*range(9, 79), shape.kept_rows, shape.kept_rows + 1]


@pytest.mark.parametrize(
    ("count", "want"), [(1, 64), (64, 64), (65, 128), (513, 640), (2049, 2560)]
)
def test_coarse_buckets(count, want):
    assert coarse(count) == want


def test_requests_of_varying_length_share_few_shapes():
    """A judged part of 20 to 300 tokens behind a state of 100 to 6,000: a preamble with two branches each time."""
    shapes = set()
    for state in range(100, 6000, 190):
        kept = [Kept(rows=[np.arange(state)], after=[state], total=state)]
        for part in range(20, 300, 23):
            tree = [segment(38, 0, state, "x"), segment(46, 0, state, "x")]
            preamble = segment(part, 0, state, "x")
            shapes.add(segment_layout([preamble], tree, kept, 4, {"x": 0})[0])
    # 416 requests; every further class of a size would multiply this.
    assert len(shapes) < 100


def test_a_wide_backbone_captures_only_short_forwards_at_first_sight():
    def first(hidden: int | None) -> int:
        config = None if hidden is None else {"hidden_size": hidden}
        return engine.first_capture_tokens(SimpleNamespace(config=config))

    assert first(None) == first(engine.NARROW_HIDDEN) == engine.BRANCH_GRAPH_TOKENS
    assert first(2 * engine.NARROW_HIDDEN) == engine.WIDE_FIRST_CAPTURE_TOKENS


def test_an_empty_tree_is_refused():
    with pytest.raises(ValueError, match="starts from a segment"):
        segment_layout([], [], [], 4, {})
    empty = SimpleNamespace(ids=[], parent=None)
    with pytest.raises(ValueError, match="at least one token"):
        segment_layout([empty], [], [], 4, {})
