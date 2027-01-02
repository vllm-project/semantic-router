import dataclasses
import threading
import time
import types

import pytest
import torch
from vllm_srun.config import (
    DEFAULT_MAX_NUM_BATCHED_TOKENS,
    DEFAULT_MAX_NUM_SEQS,
    EngineArgs,
)
from vllm_srun.errors import RuntimeServiceError
from vllm_srun.plugins.base import Job
from vllm_srun.plugins.decisions import DecisionModel, RenderedItem
from vllm_srun.scheduler import scheduler as scheduler_module
from vllm_srun.scheduler.batching import (
    Batch,
    Batcher,
    SharedContext,
    SharePolicy,
    coalesced,
    merged,
    reference,
    shared_batches,
)
from vllm_srun.scheduler.planner import cost, micro_batches
from vllm_srun.scheduler.scheduler import (
    BURST_WINDOWS,
    DEADLINE,
    Scheduler,
    SchedulerLimits,
)
from vllm_srun.supervision.metrics import RuntimeMetrics
from vllm_srun.timing import RunTiming

ALONE = EngineArgs(max_num_seqs=1)


def batcher(model=None, args=ALONE, shared=None):
    """A batcher bound to ``model``; every row runs alone unless ``args`` lets forwards hold more."""
    planner = Batcher(args, shared)
    if model is not None:
        planner.bind(model)
    return planner


def job(items, group=None, reference=False):
    return Job(items, None, 0.0, group=group, reference=reference)


def item(name, length, offset=0):
    return RenderedItem(
        name,
        "noul",
        list(range(offset, offset + length)),
        [offset + length - 3, offset + length - 2],
        offset + length - 1,
        ["false", "true"],
        ["No", "Yes"],
    )


class FakeModel(DecisionModel):
    def __init__(self, budget=None, gate=None, fail=False):
        self.calls = []
        self.budget = budget
        self.gate = gate
        self.fail = fail

    def plan(self, state, questions):
        raise NotImplementedError

    def run(self, items):
        if self.gate is not None:
            self.gate.wait()
        if self.fail:
            raise RuntimeError("HIP error: device fault")
        self.calls.append([i.question_id for i in items])
        return [[0.0, float(len(i.ids))] for i in items]

    def answer(self, item, logits):
        return {}

    def forward_token_budget(self):
        return self.budget

    def packing_key(self, item):
        return tuple(item.ids)


def test_micro_batches_split_longest_first_and_keep_request_order():
    assert micro_batches([10, 20, 30], None) == [[0, 1, 2]]
    assert micro_batches([10, 20, 30], 96) == [[0, 1, 2]]
    assert micro_batches([10, 20, 30], 64) == [[1, 2], [0]]
    with pytest.raises(ValueError):
        micro_batches([100], 64)


def test_micro_batches_batches_a_zero_cost_tail_instead_of_dividing_by_it():
    """A zero-padded row sorts last (longest first); dividing the budget by its
    padded length of zero must not raise, and every zero-cost row still gets a
    batch of its own rather than being dropped."""
    assert micro_batches([30, 30, 0, 0], 32) == [[0], [1], [2, 3]]


def test_over_budget_rows_of_one_state_share_a_batch_when_the_family_splits():
    """Equal-content over-budget rows pack: the family encodes their shared content once."""
    jobs = [job([item(f"j{i}", 300)]) for i in range(3)]  # padded 304 > budget 256
    model = FakeModel(256)
    model.splits_forwards = True
    batches = batcher(model, EngineArgs(max_num_batched_tokens=256)).plan(jobs, None)
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(jobs[0]), [0]), (id(jobs[1]), [0]), (id(jobs[2]), [0])],
    ]


def test_over_budget_rows_of_distinct_content_run_alone_when_the_family_splits():
    """Distinct-content over-budget rows do not pack: each waits for its own run.

    A burst of distinct large states then finishes like the runs-alone rule,
    not like one forward holding every state.
    """
    jobs = [
        job([item(f"j{i}", 300, offset=300 * i)]) for i in range(3)
    ]  # padded 304 > budget 256, distinct content
    model = FakeModel(256)
    model.splits_forwards = True
    batches = batcher(model, EngineArgs(max_num_batched_tokens=256)).plan(jobs, None)
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(jobs[0]), [0])],
        [(id(jobs[1]), [0])],
        [(id(jobs[2]), [0])],
    ]


def test_over_budget_rows_run_alone_when_the_family_does_not_split():
    jobs = [job([item(f"j{i}", 300)]) for i in range(3)]  # padded 304 > budget 256
    batches = batcher(FakeModel(256), EngineArgs(max_num_batched_tokens=256)).plan(
        jobs, None
    )
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(jobs[0]), [0])],
        [(id(jobs[1]), [0])],
        [(id(jobs[2]), [0])],
    ]


def test_sub_budget_packing_keeps_its_budget_when_the_family_splits():
    jobs = [job([item(f"j{i}", 100)]) for i in range(4)]  # padded 104; 104*3 > 256
    model = FakeModel(256)
    model.splits_forwards = True
    batches = batcher(model, EngineArgs(max_num_batched_tokens=256)).plan(jobs, None)
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(jobs[0]), [0]), (id(jobs[1]), [0])],
        [(id(jobs[2]), [0]), (id(jobs[3]), [0])],
    ]


def test_sub_budget_packing_recovers_after_an_over_budget_row():
    """The over-budget flag resets with the batch: sub-budget rows pack again after mixed traffic."""
    over_jobs = [job([item(f"o{i}", 300)]) for i in range(2)]  # padded 304 > 256
    small_jobs = [job([item(f"s{i}", 100)]) for i in range(4)]  # 104*3 > 256
    model = FakeModel(256)
    model.splits_forwards = True
    batches = batcher(model, EngineArgs(max_num_batched_tokens=256)).plan(
        over_jobs + small_jobs, None
    )
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(over_jobs[0]), [0]), (id(over_jobs[1]), [0])],
        [(id(small_jobs[0]), [0]), (id(small_jobs[1]), [0])],
        [(id(small_jobs[2]), [0]), (id(small_jobs[3]), [0])],
    ]


def test_over_budget_shared_trees_pack_when_content_equal():
    """One-question requests of one state are shared trees on the default config.

    ``shared_context_default`` makes each a tree planned by ``shared_batches``,
    so the over-budget split rule has to live there: equal-content trees pack
    into one batch (the family encodes the state once), distinct-content trees
    keep running alone.
    """
    same = [
        job([item(f"j{i}", 150)]) for i in range(3)
    ]  # ids = range(150): equal content
    other = job(
        [
            RenderedItem(
                "k",
                "noul",
                list(range(50, 200)),
                [197, 198],
                199,
                ["false", "true"],
                ["No", "Yes"],
            )
        ]
    )
    trees = [Batch(parts=[(j, [0])], shared_prefix=118) for j in same] + [
        Batch(parts=[(other, [0])], shared_prefix=118)
    ]
    packed = shared_batches(
        trees, 100, 8, splits=True, key=lambda item: tuple(item.ids)
    )
    assert (
        len(packed) == 2
    )  # the three equal trees share a batch; the distinct one runs alone
    keys = sorted(len(batch.parts) for batch in packed)
    assert keys == [1, 3]
    assert all(batch.shared_prefix == 118 for batch in packed)
    # without splits, the runs-alone rule holds as on main
    assert len(shared_batches(trees, 100, 8)) == 4


def test_one_question_requests_of_one_state_plan_as_one_batch():
    """The end-to-end plan path on the default shared-context config.

    Three one-question requests of one state, budget under the state length:
    a shared tree each, packed into one batch when the family splits forwards
    (three batches of one before the shared_batches rule) — the H100 fan-out
    shape this change is for.
    """
    jobs = [job([item(f"j{i}", 150)]) for i in range(3)]
    model = FakeModel(256)
    model.merges_shared_batches = True
    model.splits_forwards = True
    model.shared_context = lambda items, token_budget: len(items[0].ids) - 32
    # bind() reads the engine spec for the shared-token break-even; a model
    # that answers shared_context() itself never needs it.
    shared = SharedContext()
    shared.threshold = 0
    batches = batcher(model, EngineArgs(max_num_batched_tokens=100), shared).plan(
        jobs, None
    )
    assert len(batches) == 1
    assert len(batches[0].parts) == 3
    assert batches[0].shared_prefix == 118
    # the same plan without splits_forwards: each tree runs alone, as on main
    model.splits_forwards = False
    model2 = FakeModel(256)
    model2.merges_shared_batches = True
    model2.shared_context = model.shared_context
    assert (
        len(
            batcher(model2, EngineArgs(max_num_batched_tokens=100), shared).plan(
                jobs, None
            )
        )
        == 3
    )


def test_one_seq_per_forward_runs_every_row_alone():
    jobs = [
        job([item("a", 9), item("b", 17)]),
        job([item("c", 5)]),
    ]
    planner = batcher()
    assert not planner.coalesces
    batches = planner.plan(jobs, None)
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(jobs[0]), [1])],
        [(id(jobs[0]), [0])],
        [(id(jobs[1]), [0])],
    ]


def test_a_reference_runs_each_job_in_its_released_forwards():
    jobs = [
        job([item("a", 9), item("b", 17)]),
        job([item("c", 5)]),
    ]
    batches = reference(FakeModel(), jobs, None)
    assert [[(id(job), idx) for job, idx in b.parts] for b in batches] == [
        [(id(jobs[0]), [0, 1])],
        [(id(jobs[1]), [0])],
    ]
    assert all(batch.exact for batch in batches)


@pytest.mark.parametrize("golden", [True, False], ids=["reference", "shared"])
@pytest.mark.parametrize(
    "split",
    [[[0, 0]], [[0], [0]], [[0]], [[], [0, 1]], [[0, 2]], [[0, -1]], [[0, True]]],
)
def test_bad_family_split_fails_before_dispatch_and_keeps_serving(golden, split):
    model = FakeModel()
    model.exact_batches = lambda items: split
    model.shared_context = lambda items, budget: 1
    model.context_split = lambda items, budget: [(indices, 8) for indices in split]
    model.run_shared = lambda items, prefix: model.run(items)
    shared = SharedContext(SharePolicy(min_shared_tokens=0))
    scheduler = Scheduler(model, batcher(model, shared=shared))
    rows = [item("a", 4), item("b", 6)]
    scheduler.start()
    try:
        bad = scheduler.submit(rows, deadline=None, reference=golden)
        with pytest.raises(ValueError, match="custom split"):
            bad.result(timeout=5)
        assert model.calls == [] and scheduler.failure is None

        split = [[1, 0]]
        good = scheduler.submit(rows, deadline=None, reference=golden)
        assert good.result(timeout=5) == [[0.0, 4.0], [0.0, 6.0]]
        assert model.calls == [["b", "a"]]
    finally:
        assert scheduler.stop()


def test_context_split_owns_indices_and_counts_nonnegative_tokens():
    model = FakeModel()
    model.shared_context = lambda items, budget: 1
    indices = [0]
    model.context_split = lambda items, budget: [(indices, 0), ([1], 9)]
    shared = SharedContext(SharePolicy(min_shared_tokens=0))
    planner = batcher(model, shared=shared)
    request = job([item("a", 4), item("b", 6)])
    batches = planner.plan([request], None)
    indices.clear()
    assert [batch.tokens for batch in batches] == [0, 9]
    assert [batch.parts[0][1] for batch in batches] == [[0], [1]]
    model.context_split = lambda items, budget: [([0, 1], -1)]
    with pytest.raises(ValueError, match="invalid token count"):
        planner.plan([request], None)


def test_merged_forwards_cover_every_item_once_within_the_budget():
    jobs = [job([item(f"{j}{i}", 8 * (i + j + 1)) for i in range(5)]) for j in range(4)]
    planner = batcher(FakeModel(), EngineArgs(max_num_batched_tokens=256))
    assert planner.coalesces
    batches = planner.plan(jobs, None)
    seen = [
        (id(job), index)
        for batch in batches
        for job, indices in batch.parts
        for index in indices
    ]
    assert sorted(seen) == sorted((id(job), i) for job in jobs for i in range(5))
    for batch in batches:
        rows = batch.items()
        assert max(len(r.ids) for r in rows) * len(rows) <= 256 or len(rows) == 1


def test_scheduler_answers_in_item_order():
    model = FakeModel()
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    try:
        future = scheduler.submit([item("a", 4), item("b", 6)], deadline=None)
        assert future.result(timeout=5) == [[0.0, 4.0], [0.0, 6.0]]
    finally:
        scheduler.stop()


def test_expired_jobs_are_not_run():
    model = FakeModel()
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    try:
        future = scheduler.submit([item("a", 4)], deadline=time.monotonic() - 1)
        assert future.result(timeout=5) is DEADLINE
        assert model.calls == []
    finally:
        scheduler.stop()


def wait_until(condition, timeout=5.0):
    stop = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < stop, "condition not reached"
        time.sleep(0.001)


def test_admission_counts_every_job_until_it_is_answered(monkeypatch):
    monkeypatch.setattr(scheduler_module, "COST_SMOOTHING", 0.0)
    first, second = threading.Event(), threading.Event()
    model = GatedModel(budget=64, gates={"long0": first, "short": second})
    scheduler = started(model, SchedulerLimits(max_queue=2), token_cost=1e-2)

    def refused():
        with pytest.raises(RuntimeServiceError) as error:
            scheduler.submit([item("late", 4)], deadline=None)
        assert error.value.code == "overloaded" and error.value.status == 429

    try:
        long = scheduler.submit([item("long0", 64), item("long1", 64)], deadline=None)
        assert model.entered.wait(5)
        model.entered.clear()
        short = scheduler.submit([item("short", 8)], deadline=None)
        refused()
        first.set()
        assert model.entered.wait(5)
        # "short" runs and "long1" is planned: nothing is queued, both are pending.
        refused()
        second.set()
        short.result(timeout=5)
        long.result(timeout=5)
        wait_until(lambda: scheduler._pending_jobs == 0)
        late = scheduler.submit([item("late", 4)], deadline=None)
        assert late.result(timeout=5) == [[0.0, 4.0]]
    finally:
        first.set()
        second.set()
        scheduler.stop()


def test_the_cpu_row_cap_never_binds_at_the_cpu_token_budget():
    args = EngineArgs()
    assert (args.max_num_seqs, args.max_num_batched_tokens) == (None, None)
    assert args.batch_window_ms == 2.0 and args.dtype == "auto"
    limits = Batcher(args)
    assert (
        (limits.max_num_seqs, limits.max_num_batched_tokens)
        == (
            DEFAULT_MAX_NUM_SEQS,
            DEFAULT_MAX_NUM_BATCHED_TOKENS,
        )
        == (8_192, 65_536)
    )
    # The shortest row pads to 8 tokens, the most a 65,536-token forward holds.
    shortest = job([item(f"r{i}", 1) for i in range(9_000)])
    capped = coalesced([shortest], limits.max_num_batched_tokens, limits.max_num_seqs)
    uncapped = coalesced([shortest], limits.max_num_batched_tokens, 1 << 30)
    assert [len(b.items()) for b in capped] == [len(b.items()) for b in uncapped]
    assert [len(b.items()) for b in capped] == [8_192, 808]
    lengths = [1 + (i * 37) % 300 for i in range(4_000)]
    mixed = [job([item(f"m{i}", n)]) for i, n in enumerate(lengths)]
    assert [b.items() for b in coalesced(mixed, 65_536, limits.max_num_seqs)] == [
        b.items() for b in coalesced(mixed, 65_536, 1 << 30)
    ]


@pytest.mark.parametrize(
    "values, message",
    [
        ({"max_num_seqs": 0}, "max_num_seqs must be at least 1"),
        ({"max_num_batched_tokens": 4}, "max_num_batched_tokens must be at least 8"),
        ({"batch_window_ms": -1.0}, "batch_window_ms must be between 0 and 1000"),
        ({"layer_yield_tokens": -1}, "layer_yield_tokens must be at least 0"),
        ({"layer_yield_tokens": 1.5}, "layer_yield_tokens must be an integer"),
        ({"layer_yield_tokens": True}, "layer_yield_tokens must be an integer"),
        ({"dtype": "fp16"}, "dtype must be one of auto, float32, bfloat16, float16"),
        ({"enable_shared_context": "yes"}, "enable_shared_context must be a boolean"),
    ],
)
def test_engine_arguments_are_checked(values, message):
    with pytest.raises(ValueError, match=message):
        EngineArgs(**values)


def test_max_num_seqs_bounds_the_rows_of_one_forward():
    jobs = [job([item(f"r{i}", 8), item(f"s{i}", 8)]) for i in range(5)]
    batches = coalesced(jobs, 65_536, 3)
    assert [len(batch.items()) for batch in batches] == [3, 3, 3, 1]
    assert all(not batch.exact for batch in batches)
    seen = sorted(row.question_id for batch in batches for row in batch.items())
    assert seen == sorted(f"{p}{i}" for i in range(5) for p in "rs")
    # A request's own questions are rows too: ten questions take ten rows.
    ten = job([item(f"q{i}", 8) for i in range(10)])
    assert [len(b.items()) for b in coalesced([ten], 65_536, 4)] == [4, 4, 2]


class LaneModel(FakeModel):
    """Rows named ``img*`` read images: a lane of their own, whose forwards take ``media_seconds``."""

    def __init__(self, packs=False, media_seconds=0.0):
        super().__init__()
        self.packs_merged_rows = packs
        self.media_seconds = media_seconds

    def lane(self, item):
        return "media" if item.question_id.startswith("img") else "text"

    def run(self, items):
        if self.media_seconds and any(self.lane(i) == "media" for i in items):
            time.sleep(self.media_seconds)
        return super().run(items)


def test_merged_forwards_hold_one_lane_so_text_rows_are_not_padded_to_image_rows():
    model = LaneModel()
    planner = batcher(
        model, EngineArgs(max_num_seqs=256, max_num_batched_tokens=65_536)
    )
    jobs = [
        job([item("img0", 900), item("img1", 880)]),
        job([item("t0", 40), item("t1", 33)]),
        job([item("t2", 40)]),
    ]
    (turn,) = planner.plan(jobs, None)
    assert turn.lane == "media+text" and not turn.exact
    assert sorted(r.question_id for r in turn.items()) == [
        "img0",
        "img1",
        "t0",
        "t1",
        "t2",
    ]
    assert [(b.lane, sorted(r.question_id for r in b.items())) for b in turn.sub] == [
        ("media", ["img0", "img1"]),
        ("text", ["t0", "t1", "t2"]),
    ]
    assert all(not b.exact for b in turn.sub)
    text = turn.sub[1].items()
    assert len(text) * max(len(r.ids) for r in text) == 120


def test_padded_forwards_cut_at_a_shorter_length_class_once_they_hold_cut_tokens():
    rows = [item("a", 500), item("b", 496), item("c", 490), item("d", 100)]
    # Without a cut every row pads to the longest in one forward.
    assert [len(b.items()) for b in coalesced([job(rows)], 65_536, 256)] == [4]
    # Past 1000 padded tokens, c still shares the longest row's length class and
    # stays; d is of a shorter class and starts the next forward.
    cut = coalesced([job(rows)], 65_536, 256, cut_tokens=1000)
    assert [sorted(r.question_id for r in b.items()) for b in cut] == [
        ["a", "b", "c"],
        ["d"],
    ]
    # A forward below the cut keeps the shorter rows: splitting it costs more
    # than its padding.
    assert [
        len(b.items()) for b in coalesced([job(rows)], 65_536, 256, cut_tokens=2000)
    ] == [4]
    # Packed forwards never pad, so the cut does not apply.
    packed = coalesced([job(rows)], 65_536, 256, packed=True, cut_tokens=1000)
    assert [len(b.items()) for b in packed] == [4]


def test_the_batcher_cuts_by_length_only_for_a_model_that_sets_length_cut_tokens():
    rows = [item("a", 500), item("b", 400), item("c", 100), item("d", 90)]
    args = EngineArgs(max_num_seqs=256, max_num_batched_tokens=65_536)
    model = FakeModel()
    assert [len(b.items()) for b in batcher(model, args).plan([job(rows)], None)] == [4]
    model.length_cut_tokens = 1000
    assert [len(b.items()) for b in batcher(model, args).plan([job(rows)], None)] == [
        2,
        2,
    ]


def test_packed_forwards_count_real_tokens_in_arrival_order():
    rows = [item("a", 1000), item("b", 8), item("c", 8), item("d", 1000)]
    padded_batches = coalesced([job(rows)], 2048, 256)
    assert [sorted(r.question_id for r in b.items()) for b in padded_batches] == [
        ["a", "d"],
        ["b", "c"],
    ]
    packed_batches = coalesced([job(rows)], 2048, 256, packed=True)
    assert [[r.question_id for r in b.items()] for b in packed_batches] == [
        ["a", "b", "c", "d"]
    ]
    # A lane's budget still bounds its packed forwards, and a row over it runs alone.
    split = coalesced([job([*rows, item("e", 3000)])], 2048, 256, packed=True)
    assert [[r.question_id for r in b.items()] for b in split] == [
        ["a", "b", "c", "d"],
        ["e"],
    ]


def test_each_lane_takes_its_own_budget():
    model = LaneModel(packs=True)
    model.coalesced_token_budget = lambda lane="text": {"text": 64, "media": 2048}[lane]
    planner = batcher(
        model, EngineArgs(max_num_seqs=256, max_num_batched_tokens=65_536)
    )
    jobs = [
        job(
            [item(f"img{i}", 500) for i in range(4)]
            + [item(f"t{i}", 32) for i in range(4)]
        )
    ]
    turns = planner.plan(jobs, None)
    # The n-th batches of the lanes share a turn: one turn per batch of the busiest lane.
    assert [(b.lane, len(b.items())) for b in turns] == [
        ("media+text", 6),
        ("text", 2),
    ]
    assert [(b.lane, len(b.items())) for b in turns[0].sub] == [
        ("media", 4),
        ("text", 2),
    ]


def test_a_turn_answers_its_text_rows_before_its_image_forward_ends():
    gate = threading.Event()

    class Gated(LaneModel):
        def run(self, items):
            if any(self.lane(i) == "media" for i in items):
                gate.wait(5)
            return super().run(items)

    model = Gated()
    args = EngineArgs(max_num_seqs=256, max_num_batched_tokens=65_536)
    scheduler = Scheduler(
        model, batcher(model, args), SchedulerLimits(batch_window_ms=50.0)
    )
    scheduler.start()
    try:
        image, text = scheduler.submit_group(
            [[item("img0", 900)], [item("t0", 40), item("t1", 40)]],
            deadlines=[None, None],
        )
        # One turn holds both lanes; the text forward runs first and is answered at once.
        assert text.result(timeout=5) == [[0.0, 40.0], [0.0, 40.0]]
        assert not image.done()
        gate.set()
        assert image.result(timeout=5) == [[0.0, 900.0]]
        assert model.calls == [["t0", "t1"], ["img0"]]
    finally:
        gate.set()
        scheduler.stop()


def test_image_forwards_do_not_raise_the_cost_of_text_rows():
    model = LaneModel(media_seconds=0.05)
    args = EngineArgs(max_num_seqs=256, max_num_batched_tokens=65_536)
    scheduler = Scheduler(
        model, batcher(model, args), SchedulerLimits(batch_window_ms=0.0)
    )
    scheduler.start()
    try:
        scheduler.submit([item("t0", 64)], deadline=None).result(timeout=5)
        text = scheduler._token_cost["text"]
        scheduler.submit([item("img0", 64)], deadline=None).result(timeout=5)
        assert scheduler._token_cost["text"] == text
        assert scheduler._token_cost["media"] >= 0.05 / 64
        assert scheduler._token_cost["media"] > 10 * text
    finally:
        scheduler.stop()


def test_a_reference_job_runs_alone_whatever_the_engine_arguments():
    model = FakeModel()
    scheduler = Scheduler(
        model, batcher(model, EngineArgs()), SchedulerLimits(batch_window_ms=2_000)
    )
    scheduler.start()
    try:
        started = time.monotonic()
        scheduler.submit(
            [item("a", 8), item("b", 12)], deadline=None, reference=True
        ).result(timeout=5)
        assert time.monotonic() - started < 1.0
        assert model.calls == [["a", "b"]]
    finally:
        scheduler.stop()


def test_device_faults_fail_the_request_and_are_recorded():
    scheduler = Scheduler(
        FakeModel(fail=True),
        batcher(),
        device_fault=lambda error: "device fault" in str(error),
    )
    scheduler.start()
    try:
        future = scheduler.submit([item("a", 4)], deadline=None)
        with pytest.raises(RuntimeError, match="device fault"):
            future.result(timeout=5)
        assert scheduler.failure is not None
    finally:
        scheduler.stop()


def test_other_forward_errors_fail_only_their_batch():
    model = FakeModel(fail=True)
    scheduler = Scheduler(model, batcher(model), device_fault=lambda error: False)
    scheduler.start()
    try:
        failed = scheduler.submit([item("a", 4)], deadline=None)
        with pytest.raises(RuntimeError):
            failed.result(timeout=5)
        model.fail = False
        served = scheduler.submit([item("b", 4)], deadline=None)
        assert served.result(timeout=5) == [[0.0, 4.0]]
        assert scheduler.failure is None
    finally:
        scheduler.stop()


@pytest.mark.parametrize("boundary", ["budget", "queue", "forward", "planning"])
def test_worker_failure_answers_all_admitted_jobs_and_closes_admission(boundary):
    entered, release = threading.Event(), threading.Event()
    error = RuntimeError(f"injected {boundary} failure")

    def fail():
        entered.set()
        if boundary == "planning":
            # _take holds the condition; let admission proceed while this hook waits.
            assert scheduler._lock.wait_for(release.is_set, timeout=5)
        else:
            assert release.wait(5)
        raise error

    model = FakeModel()
    if boundary == "budget":
        model.forward_token_budget = fail
    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs(max_num_seqs=2)),
        observe=lambda event, values: fail() if event == boundary else None,
        planning=lambda opened: fail() if boundary == "planning" else False,
    )
    # More rows than one forward can hold: a forward failure also leaves ready work.
    futures = scheduler.submit_group(
        [[item("a", 8), item("b", 8), item("c", 8)], [item("d", 8)]],
        deadlines=[None, None],
    )
    scheduler.start()
    try:
        assert entered.wait(5)
        queued = scheduler.submit([item("queued", 8)], deadline=None)
        cancelled = scheduler.submit([item("cancelled", 8)], deadline=None)
        assert cancelled.cancel()
        release.set()
        with scheduler._lock:
            scheduler._lock.notify_all()
        for future in [*futures, queued]:
            with pytest.raises(RuntimeError, match=f"injected {boundary} failure"):
                future.result(timeout=2)
        scheduler._thread.join(2)
        assert not scheduler._thread.is_alive()
        assert scheduler.failure is error
        assert scheduler.depth() == 0
        assert scheduler._pending_jobs == scheduler._pending_tokens == 0
        assert cancelled.cancelled()
        with pytest.raises(RuntimeServiceError) as caught:
            scheduler.submit([item("later", 8)], deadline=None)
        assert caught.value.code == "not_ready"
        model.device_thread = False
        assert scheduler.run_now([[item("inline", 8)]], deadlines=[None]) is None
    finally:
        release.set()
        scheduler.stop()


@pytest.mark.parametrize("result_count", [0, 1, 3])
@pytest.mark.parametrize("inline", [False, True], ids=["worker", "inline"])
def test_wrong_result_count_fails_every_job_and_keeps_serving(
    monkeypatch, result_count, inline
):
    model = FakeModel()
    model.device_thread = not inline
    run = model.run

    def wrong_once(items):
        values = run(items)
        if len(model.calls) == 1:
            return (values + values)[:result_count]
        return values

    monkeypatch.setattr(model, "run", wrong_once)
    scheduler = Scheduler(model, batcher(model, EngineArgs(max_num_seqs=8)))
    scheduler.start()
    try:
        submit = scheduler.run_now if inline else scheduler.submit_group
        futures = submit([[item("a", 8)], [item("b", 8)]], deadlines=[None, None])
        assert futures is not None
        for future in futures:
            with pytest.raises(
                RuntimeError,
                match=f"model result count mismatch: expected 2, got {result_count}",
            ):
                future.result(timeout=5)
        assert model.calls == [["a", "b"]]
        assert scheduler.failure is None
        assert scheduler._thread.is_alive()
        wait_until(lambda: scheduler._pending_jobs == 0)
        served = scheduler.submit([item("later", 8)], deadline=None)
        assert served.result(timeout=5) == [[0.0, 8.0]]
        assert model.calls == [["a", "b"], ["later"]]
    finally:
        scheduler.stop()


class OutOfMemoryModel(FakeModel):
    def run(self, items):
        import torch

        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


def test_a_forward_out_of_device_memory_answers_request_too_large():
    scheduler = Scheduler(
        OutOfMemoryModel(), batcher(), device_fault=lambda error: False
    )
    scheduler.start()
    try:
        future = scheduler.submit([item("a", 4)], deadline=None)
        with pytest.raises(RuntimeServiceError) as caught:
            future.result(timeout=5)
        assert caught.value.code == "request_too_large"
        assert scheduler.failure is None
    finally:
        scheduler.stop()


def test_a_shared_forward_out_of_device_memory_answers_overloaded():
    import torch

    error = scheduler_module._out_of_memory(torch.OutOfMemoryError("oom"), jobs=2)
    assert error is not None and error.code == "overloaded"
    assert scheduler_module._out_of_memory(RuntimeError("other"), jobs=1) is None


class WorkerModel(FakeModel):
    """Runs on any thread; records the threads and the most batches in flight at once."""

    device_thread = False

    def __init__(self, gate=None, hold=0.0):
        super().__init__(gate=gate)
        self.hold = hold
        self.threads = []
        self.inside = 0
        self.most = 0
        self.count_lock = threading.Lock()

    def run(self, items):
        with self.count_lock:
            self.inside += 1
            self.most = max(self.most, self.inside)
            self.threads.append(threading.current_thread().name)
        try:
            time.sleep(self.hold)
            return super().run(items)
        finally:
            with self.count_lock:
                self.inside -= 1


def test_an_idle_scheduler_runs_the_group_on_the_calling_thread():
    model = WorkerModel()
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    try:
        futures = scheduler.run_now(
            [[item("a", 4)], [item("b", 6)]], deadlines=[None, None]
        )
        assert futures is not None and all(future.done() for future in futures)
        assert [future.result() for future in futures] == [
            [[0.0, 4.0]],
            [[0.0, 6.0]],
        ]
        assert set(model.threads) == {threading.current_thread().name}
        expired = scheduler.run_now([[item("c", 4)]], deadlines=[time.monotonic() - 1])
        assert expired[0].result() is DEADLINE
    finally:
        scheduler.stop()


@pytest.mark.parametrize("boundary", ["budget", "queue", "forward"])
def test_inline_scheduler_failure_settles_admitted_and_waiting_jobs(boundary):
    model = WorkerModel()
    error = RuntimeError(f"injected {boundary} failure")
    reported, queued = [], []

    def fail():
        # The caller owns the model, so the worker cannot take this job yet.
        # Fail only once. A second fault on the worker thread would settle
        # the leaked inline futures and hide the original admission leak.
        if queued:
            return None
        queued.append(scheduler.submit([item("waiting", 8)], deadline=None))
        raise error

    if boundary == "budget":
        model.forward_token_budget = fail
    scheduler = Scheduler(
        model,
        batcher(model),
        observe=lambda event, values: fail() if event == boundary else None,
        on_failure=reported.append,
    )
    scheduler.start()
    try:
        with pytest.raises(RuntimeError) as caught:
            scheduler.run_now([[item("a", 8)], [item("b", 8)]], deadlines=[None, None])
        assert caught.value is error
        assert queued[0].exception(timeout=5) is error
        scheduler._thread.join(timeout=5)
        assert not scheduler._thread.is_alive()
        assert scheduler.failure is error and reported == [error]
        assert scheduler.depth() == 0
        assert scheduler._pending_jobs == scheduler._pending_tokens == 0
        assert not scheduler._futures
        with pytest.raises(RuntimeServiceError, match="worker failed"):
            scheduler.submit([item("later", 8)], deadline=None)
    finally:
        assert scheduler.stop()


def test_bad_inline_input_releases_ownership_without_failing_the_worker():
    model = WorkerModel()
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    try:
        with pytest.raises(ValueError):
            scheduler.run_now([[item("bad", 8)]], deadlines=[])
        assert scheduler.failure is None
        futures = scheduler.run_now([[item("later", 8)]], deadlines=[None])
        assert futures is not None and futures[0].result(timeout=5) == [[0.0, 8.0]]
    finally:
        assert scheduler.stop()


def test_run_now_declines_device_thread_models_and_a_busy_scheduler():
    assert (
        Scheduler(FakeModel(), batcher()).run_now([[item("a", 4)]], deadlines=[None])
        is None
    )
    gate = threading.Event()
    model = WorkerModel(gate=gate)
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    try:
        running = scheduler.submit([item("a", 4)], deadline=None)
        while not model.threads:
            time.sleep(0.001)
        assert scheduler.run_now([[item("b", 4)]], deadlines=[None]) is None
        queued = scheduler.submit([item("c", 4)], deadline=None)
        assert scheduler.run_now([[item("d", 4)]], deadlines=[None]) is None
        gate.set()
        assert running.result(timeout=5) and queued.result(timeout=5)
        assert model.threads == ["vllm-srun-worker"] * 2
    finally:
        gate.set()
        scheduler.stop()


def test_callers_and_the_worker_never_run_one_model_at_once():
    model = WorkerModel(hold=0.0005)
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    answers = []

    def caller(index):
        for round_ in range(60):
            length = 4 + (index * 60 + round_) % 7
            items = [[item(f"{index}-{round_}", length)]]
            futures = scheduler.run_now(items, deadlines=[None])
            if futures is None:
                futures = [scheduler.submit(items[0], deadline=None)]
            answers.append((length, futures[0].result(timeout=10)))

    try:
        threads = [threading.Thread(target=caller, args=(i,)) for i in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        scheduler.stop()
    assert model.most == 1
    assert len(answers) == 180
    assert all(result == [[0.0, float(length)]] for length, result in answers)
    assert "vllm-srun-worker" in model.threads
    assert len(set(model.threads)) > 1


def test_batching_window_coalesces_concurrent_requests():
    model = FakeModel()
    scheduler = Scheduler(
        model, batcher(model, EngineArgs()), SchedulerLimits(batch_window_ms=50)
    )
    scheduler.start()
    try:
        futures = [
            scheduler.submit([item(f"r{i}", 8)], deadline=None) for i in range(3)
        ]
        for future in futures:
            future.result(timeout=5)
        assert len(model.calls) == 1 and sorted(model.calls[0]) == ["r0", "r1", "r2"]
    finally:
        scheduler.stop()


def test_a_job_served_alone_does_not_wait_for_the_batching_window():
    model = FakeModel()
    scheduler = Scheduler(
        model, batcher(model, EngineArgs()), SchedulerLimits(batch_window_ms=2_000)
    )
    scheduler.start()
    try:
        started = time.monotonic()
        scheduler.submit_group([[item("a", 8)]], deadlines=[None], alone=True)[
            0
        ].result(timeout=5)
        assert time.monotonic() - started < 1.0
    finally:
        scheduler.stop()


def test_a_window_waits_for_requests_still_being_planned_when_it_opened():
    model = FakeModel()
    planning = threading.Event()
    planning.set()
    opened: list[float] = []

    def still_planning(window_opened: float) -> bool:
        opened.append(window_opened)
        return planning.is_set()

    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs()),
        SchedulerLimits(batch_window_ms=100),
        planning=still_planning,
    )
    scheduler.start()
    try:
        first = scheduler.submit([item("a", 8)], deadline=None)
        # Past the window, within BURST_WINDOWS of it: the second request is still on its way.
        time.sleep(0.15)
        second = scheduler.submit([item("b", 8)], deadline=None)
        planning.clear()
        first.result(timeout=5)
        second.result(timeout=5)
        assert len(model.calls) == 1 and opened
    finally:
        scheduler.stop()


def test_a_window_waits_for_a_burst_at_most_burst_windows():
    model = FakeModel()
    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs()),
        SchedulerLimits(batch_window_ms=100),
        planning=lambda opened: True,
    )
    scheduler.start()
    try:
        started = time.monotonic()
        scheduler.submit([item("a", 8)], deadline=None).result(timeout=5)
        elapsed = time.monotonic() - started
        assert 0.1 * BURST_WINDOWS - 0.05 <= elapsed < 0.1 * BURST_WINDOWS + 0.7
    finally:
        scheduler.stop()


def test_only_merging_models_wait_for_the_batching_window():
    model = FakeModel()
    scheduler = Scheduler(
        model,
        batcher(model, ALONE, SharedContext(SharePolicy(min_shared_tokens=1))),
        SchedulerLimits(batch_window_ms=2_000),
    )
    scheduler.start()
    try:
        started = time.monotonic()
        scheduler.submit([item("a", 8)], deadline=None).result(timeout=5)
        assert time.monotonic() - started < 1.0
    finally:
        scheduler.stop()


def test_a_batch_invariant_model_merges_queued_requests_without_waiting():
    invariant = FakeModel()
    invariant.batch_invariant = True
    planner = batcher(invariant, EngineArgs())
    assert not planner.coalesces
    scheduler = Scheduler(invariant, planner, SchedulerLimits(batch_window_ms=2_000))
    scheduler.start()
    try:
        started = time.monotonic()
        scheduler.submit([item("a", 8)], deadline=None).result(timeout=5)
        assert time.monotonic() - started < 1.0
    finally:
        scheduler.stop()


def test_queued_requests_share_an_exact_forward_only_on_a_batch_invariant_model():
    jobs = [
        job([item("a", 9)]),
        job([item("b", 13)]),
    ]
    assert len(batcher(FakeModel()).plan(jobs, None)) == 2
    invariant = FakeModel()
    invariant.batch_invariant = True
    assert len(batcher(invariant).plan(jobs, None)) == 2
    (batch,) = batcher(invariant, EngineArgs()).plan(jobs, None)
    assert [job for job, _ in batch.parts] == jobs and batch.exact
    (merged_batch,) = batcher(FakeModel(), EngineArgs()).plan(jobs, None)
    assert len(merged_batch.parts) == 2 and not merged_batch.exact


def names(batch):
    return sorted(row.question_id for row in batch.items())


def window(name, length, start):
    return dataclasses.replace(
        item(name, length), ids=list(range(start, start + length))
    )


def test_shared_batches_hold_one_length_class_within_the_cap():
    short = job([item("s1", 5), item("s2", 7)])
    windows = Job(
        [window(f"w{i}", 512, 1000 * i) for i in range(3)] + [item("tail", 6)],
        None,
        0.0,
        "exact",
    )
    batches = merged([windows, short], cap=512)
    assert [names(batch) for batch in batches] == [
        ["s1", "s2", "tail"],
        ["w0"],
        ["w1"],
        ["w2"],
    ]


def test_packed_rows_share_batches_across_length_classes_within_the_cap():
    short = job([item("s", 9)])
    medium = job([item("m", 20)])
    longer = job([item("l", 40)])
    windows = Job(
        [window(f"w{i}", 512, 1000 * i) for i in range(2)], None, 0.0, "exact"
    )
    batches = merged([longer, windows, short, medium], cap=512, banded=False)
    assert [names(batch) for batch in batches] == [["l", "m", "s"], ["w0"], ["w1"]]


def test_batch_invariant_merging_bands_lengths_only_for_models_that_pad():
    jobs = [job([item(name, length)]) for name, length in (("a", 9), ("b", 40))]
    padded_model = FakeModel()
    padded_model.batch_invariant = True
    packed_model = FakeModel()
    packed_model.batch_invariant = True
    packed_model.packs_rows = True
    merging = EngineArgs()
    assert [
        names(batch) for batch in batcher(padded_model, merging).plan(jobs, None)
    ] == [["a"], ["b"]]
    assert [
        names(batch) for batch in batcher(packed_model, merging).plan(jobs, None)
    ] == [["a", "b"]]
    uninvariant = FakeModel()
    uninvariant.packs_rows = True
    assert len(batcher(uninvariant).plan(jobs, None)) == 2


def test_concurrent_requests_of_different_lengths_share_one_forward_on_a_packed_model():
    gate = threading.Event()
    model = GatedModel(gates={"blocker": gate})
    model.batch_invariant = True
    model.packs_rows = True
    scheduler = Scheduler(model, batcher(model, EngineArgs()))
    scheduler.start()
    try:
        scheduler.submit([item("blocker", 8)], deadline=None)
        assert model.entered.wait(5)
        lengths = {"r9": 9, "r20": 20, "r40": 40, "r70": 70}
        futures = {
            name: scheduler.submit([item(name, length)], deadline=None)
            for name, length in lengths.items()
        }
        gate.set()
        for name, future in futures.items():
            assert future.result(timeout=5) == [[0.0, float(lengths[name])]]
        assert model.calls[0] == ["blocker"]
        assert [sorted(call) for call in model.calls[1:]] == [sorted(lengths)]
    finally:
        gate.set()
        scheduler.stop()


def test_shared_batches_keep_identical_sequences_together():
    first = job([item("a", 512)])
    other = job([item("b", 500)])
    twin = job([item("c", 512)])
    batches = merged([first, other, twin], cap=512)
    assert [names(batch) for batch in batches] == [["b"], ["a", "c"]]


@dataclasses.dataclass(frozen=True)
class Media:
    question_id: str
    ids: tuple = ()
    cost: int = 300


def test_inputs_without_token_ids_count_by_their_cost():
    images = job([Media("i1"), Media("i2")])
    text = job([item("t", 8)])
    batches = merged([images, text], cap=512)
    assert [names(batch) for batch in batches] == [["t"], ["i1"], ["i2"]]
    assert cost(Media("i1")) == 300 and cost(item("t", 8)) == 8


def test_cost_keeps_an_explicitly_declared_zero():
    """A state-once question whose share of its state and own block both come
    out to zero still has real token IDs (the shared state's); only an unset
    cost should fall back to len(ids)."""
    assert cost(Media("q", ids=(1, 2, 3, 4, 5), cost=0)) == 0
    assert cost(Media("q", ids=(1, 2, 3, 4, 5))) == 300


class GatedModel(FakeModel):
    """Blocks a forward that holds a gated item until its gate opens."""

    def __init__(self, budget=None, gates=None):
        super().__init__(budget=budget)
        self.gates = gates or {}
        self.entered = threading.Event()

    def run(self, items):
        self.calls.append([i.question_id for i in items])
        for row in items:
            if row.question_id in self.gates:
                self.entered.set()
                self.gates[row.question_id].wait(5)
        return [[0.0, float(len(i.ids))] for i in items]


def started(model, limits=None, token_cost=None):
    scheduler = Scheduler(model, batcher(model), limits)
    if token_cost is not None:
        scheduler._token_cost = {"text": token_cost}
    scheduler.start()
    return scheduler


def test_a_job_is_answered_as_soon_as_its_own_batches_ran():
    gate = threading.Event()
    model = GatedModel(gates={"blocker": gate, "long": gate})
    scheduler = started(model)
    try:
        scheduler.submit([item("blocker", 8)], deadline=None)
        assert model.entered.wait(5)
        long = scheduler.submit([item("long", 64)], deadline=None)
        short = scheduler.submit([item("short", 8)], deadline=None)
        model.entered.clear()
        gate.clear()
        threading.Timer(0.05, gate.set).start()
        assert short.result(timeout=5) == [[0.0, 8.0]]
        long.result(timeout=5)
        assert model.calls == [["blocker"], ["short"], ["long"]]
    finally:
        gate.set()
        scheduler.stop()


def test_cancelled_jobs_are_skipped_and_the_worker_keeps_serving():
    gate = threading.Event()
    model = GatedModel(gates={"blocker": gate})
    scheduler = started(model)
    try:
        blocker = scheduler.submit([item("blocker", 8)], deadline=None)
        assert model.entered.wait(5)
        left = scheduler.submit([item("left", 8)], deadline=None)
        assert left.cancel() and blocker.cancel()
        assert not scheduler._queue and scheduler._pending_jobs == 0
        gate.set()
        after = scheduler.submit([item("after", 8)], deadline=None)
        assert after.result(timeout=5) == [[0.0, 8.0]]
        assert model.calls == [["blocker"], ["after"]]
        wait_until(lambda: scheduler._pending_jobs == 0)
    finally:
        gate.set()
        scheduler.stop()


def test_short_requests_run_between_the_batches_of_a_long_one(monkeypatch):
    monkeypatch.setattr(scheduler_module, "COST_SMOOTHING", 0.0)
    gate = threading.Event()
    model = GatedModel(budget=64, gates={"long0": gate})
    scheduler = started(model, token_cost=1e-2)
    try:
        long = scheduler.submit([item("long0", 64), item("long1", 64)], deadline=None)
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        gate.set()
        short.result(timeout=5)
        long.result(timeout=5)
        assert model.calls == [["long0"], ["short"], ["long1"]]
    finally:
        gate.set()
        scheduler.stop()


class GatedCallerModel(GatedModel):
    """A gated model whose batches may run on the calling thread."""

    device_thread = False

    def __init__(self, budget=None, gates=None):
        super().__init__(budget=budget, gates=gates)
        self.threads = []

    def run(self, items):
        self.threads.append(threading.current_thread().name)
        return super().run(items)


def test_a_caller_leaves_its_remaining_batches_to_the_worker_when_work_arrives(
    monkeypatch,
):
    monkeypatch.setattr(scheduler_module, "COST_SMOOTHING", 0.0)
    gate = threading.Event()
    model = GatedCallerModel(budget=64, gates={"long0": gate})
    scheduler = started(model, token_cost=1e-2)
    ran = {}

    def caller():
        ran["futures"] = scheduler.run_now(
            [[item("long0", 64), item("long1", 64)]], deadlines=[None]
        )

    thread = threading.Thread(target=caller, name="caller")
    try:
        thread.start()
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        gate.set()
        thread.join(5)
        assert short.result(timeout=5) == [[0.0, 8.0]]
        assert ran["futures"][0].result(timeout=5) == [[0.0, 64.0], [0.0, 64.0]]
        assert model.calls == [["long0"], ["short"], ["long1"]]
        assert model.threads == ["caller"] + ["vllm-srun-worker"] * 2
    finally:
        gate.set()
        scheduler.stop()


def test_a_long_job_runs_before_work_queued_after_its_expected_finish(monkeypatch):
    monkeypatch.setattr(scheduler_module, "COST_SMOOTHING", 0.0)
    gate = threading.Event()
    model = GatedModel(budget=64, gates={"long0": gate})
    scheduler = started(model, token_cost=1e-6)
    try:
        long = scheduler.submit([item("long0", 64), item("long1", 64)], deadline=None)
        assert model.entered.wait(5)
        time.sleep(0.02)
        late = scheduler.submit([item("late", 8)], deadline=None)
        gate.set()
        late.result(timeout=5)
        long.result(timeout=5)
        assert model.calls == [["long0"], ["long1"], ["late"]]
    finally:
        gate.set()
        scheduler.stop()


def test_coalescing_jobs_join_a_busy_worker_after_one_window():
    gate = threading.Event()
    model = GatedModel(budget=64, gates={"long0": gate})
    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs(max_num_batched_tokens=64)),
        SchedulerLimits(batch_window_ms=20),
    )
    scheduler.start()
    try:
        long = scheduler.submit([item("long0", 64), item("long1", 64)], deadline=None)
        assert model.entered.wait(5)
        batched = scheduler.submit([item("b", 8)], deadline=None)
        time.sleep(0.05)
        gate.set()
        batched.result(timeout=5)
        long.result(timeout=5)
        assert ["b"] in model.calls
    finally:
        gate.set()
        scheduler.stop()


def test_requests_that_arrive_while_a_batch_waits_share_its_forward():
    blocker, first = threading.Event(), threading.Event()
    model = GatedModel(gates={"blocker": blocker, "a": first})
    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs(max_num_batched_tokens=16)),
        SchedulerLimits(batch_window_ms=20),
    )
    scheduler.start()
    try:
        scheduler.submit([item("blocker", 8)], deadline=None)
        assert model.entered.wait(5)
        model.entered.clear()
        waiting = [scheduler.submit([item(name, 8)], deadline=None) for name in "abc"]
        blocker.set()
        # [a, b] runs, [c] waits for the device.
        assert model.entered.wait(5)
        late = scheduler.submit([item("d", 8)], deadline=None)
        time.sleep(0.05)
        first.set()
        for future in [*waiting, late]:
            future.result(timeout=5)
        assert model.calls == [["blocker"], ["a", "b"], ["c", "d"]]
    finally:
        blocker.set()
        first.set()
        scheduler.stop()


def test_a_job_past_its_deadline_skips_its_remaining_batches():
    gate = threading.Event()
    model = GatedModel(budget=64, gates={"long0": gate})
    scheduler = started(model)
    try:
        future = scheduler.submit(
            [item("long0", 64), item("long1", 64)],
            deadline=time.monotonic() + 0.05,
        )
        assert model.entered.wait(5)
        time.sleep(0.1)
        gate.set()
        assert future.result(timeout=5) is DEADLINE
        assert model.calls == [["long0"]]
    finally:
        gate.set()
        scheduler.stop()


def test_a_job_whose_deadline_passes_during_its_last_forward_is_answered_deadline():
    gate = threading.Event()
    model = GatedModel(gates={"only": gate})
    scheduler = started(model)
    try:
        future = scheduler.submit([item("only", 8)], deadline=time.monotonic() + 0.05)
        assert model.entered.wait(5)
        time.sleep(0.1)
        gate.set()
        assert future.result(timeout=5) is DEADLINE
        assert model.calls == [["only"]]
    finally:
        gate.set()
        scheduler.stop()


def dropped_questions(metrics):
    return metrics.registry.get_sample_value(
        "vllm_srun_deadline_dropped_questions_total"
    )


@pytest.mark.parametrize(
    ("names", "calls", "dropped"),
    [
        (["only"], [["only"]], 0),
        (["first", "second"], [["first"]], 1),
        (["first", "second", "third"], [["first"]], 2),
    ],
)
def test_questions_whose_forward_finished_late_are_not_queue_drops(
    names, calls, dropped
):
    gate = threading.Event()
    model = GatedModel(budget=64, gates={names[0]: gate})
    metrics = RuntimeMetrics()
    scheduler = started(model)
    scheduler.observe = metrics.observe
    try:
        deadline = time.monotonic() + 0.2
        future = scheduler.submit([item(name, 64) for name in names], deadline=deadline)
        assert model.entered.wait(5)
        leave("past its deadline", future, deadline)
        gate.set()
        assert future.result(timeout=5) is DEADLINE
        # The worker counts after it answers.
        assert scheduler.stop()
        assert model.calls == calls
        assert dropped_questions(metrics) == dropped
    finally:
        gate.set()
        scheduler.stop()


def test_a_late_forward_shared_with_another_job_counts_only_the_late_jobs_rows():
    gate = threading.Event()
    model = GatedModel(gates={"late0": gate})
    metrics = RuntimeMetrics()
    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs(max_num_batched_tokens=24)),
        observe=metrics.observe,
    )
    scheduler.start()
    try:
        deadline = time.monotonic() + 0.2
        late, other = scheduler.submit_group(
            [
                [item("late0", 8), item("late1", 8), item("late2", 24)],
                [item("other", 8)],
            ],
            deadlines=[deadline, None],
        )
        assert model.entered.wait(5)
        leave("past its deadline", late, deadline)
        gate.set()
        assert late.result(timeout=5) is DEADLINE
        assert other.result(timeout=5) == [[0.0, 8.0]]
        assert scheduler.stop()
        assert [sorted(call) for call in model.calls] == [["late0", "late1", "other"]]
        assert dropped_questions(metrics) == 1
    finally:
        gate.set()
        scheduler.stop()


@pytest.mark.parametrize("names", [["a"], ["a", "b"]])
@pytest.mark.parametrize("planned", [False, True])
def test_questions_that_expire_before_their_first_forward_are_queue_drops(
    names, planned
):
    """Whether the deadline passes before the job is planned or while its batches wait."""
    gate = threading.Event()
    model = GatedModel(budget=64, gates={"blocker": gate})
    metrics = RuntimeMetrics()
    scheduler = started(model)
    scheduler.observe = metrics.observe
    try:
        deadline = time.monotonic() + 0.2
        items = [item(name, 64) for name in names]
        if planned:
            # One group is planned at once; the blocker's batch runs first.
            _, late = scheduler.submit_group(
                [[item("blocker", 8)], items], deadlines=[None, deadline]
            )
            assert model.entered.wait(5)
        else:
            scheduler.submit([item("blocker", 8)], deadline=None)
            assert model.entered.wait(5)
            late = scheduler.submit(items, deadline=deadline)
        leave("past its deadline", late, deadline)
        gate.set()
        assert late.result(timeout=5) is DEADLINE
        assert scheduler.stop()
        assert model.calls == [["blocker"]]
        assert dropped_questions(metrics) == len(names)
    finally:
        gate.set()
        scheduler.stop()


class Layer(torch.nn.Module):
    """A layer of ``LayeredModel``: records that it ran; the first waits for the model's gate."""

    def __init__(self, model, index):
        super().__init__()
        self.owner, self.index = model, index

    def forward(self, x):
        if self.index == 0:
            self.owner.entered.set()
            self.owner.gate.wait(5)
        self.owner.layers_run.append(self.index)
        return x


class LayeredModel(FakeModel):
    """A forward of four torch layers, which its engine declares as stop points."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.layers_run = []
        self.layers = torch.nn.ModuleList(Layer(self, index) for index in range(4))
        self.engine_model = types.SimpleNamespace(stop_points=lambda: self.layers)

    def run(self, items):
        hidden = torch.zeros(1)
        for layer in self.layers:
            hidden = layer(hidden)
        return super().run(items)


def leave(leaves, future, deadline):
    """The job of ``future`` stops wanting its forward: its client leaves or its deadline passes."""
    if leaves == "cancelled":
        assert future.cancel()
    else:
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.05)


@pytest.mark.parametrize("leaves", ["cancelled", "past its deadline"])
def test_a_forward_no_job_wants_stops_at_its_next_layer(leaves):
    model = LayeredModel()
    events = []
    metrics = RuntimeMetrics()

    def observe(event, values):
        events.append(event)
        metrics.observe(event, values)

    scheduler = Scheduler(model, batcher(model), observe=observe)
    scheduler.start()
    try:
        deadline = time.monotonic() + 0.2
        gone = scheduler.submit(
            [item("gone", 8)], deadline=None if leaves == "cancelled" else deadline
        )
        assert model.entered.wait(5)
        leave(leaves, gone, deadline)
        model.gate.set()
        if leaves != "cancelled":
            assert gone.result(timeout=5) is DEADLINE
        wait_until(lambda: scheduler.forward is None)
        assert model.layers_run == [0] and model.calls == []
        # Not a device fault, and no forward measured.
        assert scheduler.failure is None and scheduler._token_cost == {}
        assert "forward" not in events
        assert events.count("deadline") == (leaves != "cancelled")
        # Its question had left the queue.
        assert dropped_questions(metrics) == 0
        after = scheduler.submit([item("after", 8)], deadline=None)
        assert after.result(timeout=5) == [[0.0, 8.0]]
        assert model.layers_run == [0, 0, 1, 2, 3] and model.calls == [["after"]]
        wait_until(lambda: scheduler._pending_jobs == 0)
    finally:
        model.gate.set()
        scheduler.stop()


@pytest.mark.parametrize("leaves", ["cancelled", "past its deadline"])
def test_a_forward_another_job_still_wants_runs_to_its_end(leaves):
    model = LayeredModel()
    scheduler = Scheduler(
        model,
        batcher(model, EngineArgs(max_num_batched_tokens=16)),
        SchedulerLimits(batch_window_ms=20),
    )
    scheduler.start()
    try:
        deadline = time.monotonic() + 0.2
        gone = scheduler.submit(
            [item("gone", 8)], deadline=None if leaves == "cancelled" else deadline
        )
        kept = scheduler.submit([item("kept", 8)], deadline=None)
        assert model.entered.wait(5)
        leave(leaves, gone, deadline)
        model.gate.set()
        assert kept.result(timeout=5) == [[0.0, 8.0]]
        assert model.calls == [["gone", "kept"]] and model.layers_run == [0, 1, 2, 3]
        if leaves != "cancelled":
            assert gone.result(timeout=5) is DEADLINE
    finally:
        model.gate.set()
        scheduler.stop()


def test_stop_points_stop_only_their_own_thread_and_never_a_graph_capture(
    monkeypatch,
):
    model = LayeredModel()
    scheduler = started(model)
    try:
        gone = scheduler.submit([item("gone", 8)], deadline=None)
        assert model.entered.wait(5)
        assert gone.cancel()
        # Another thread runs the same layers (a family generating while it plans).
        hidden = torch.zeros(1)
        for layer in model.layers[1:]:
            hidden = layer(hidden)
        model.gate.set()
        wait_until(lambda: scheduler.forward is None)
        assert model.layers_run == [1, 2, 3, 0]
        monkeypatch.setattr(scheduler_module, "_capturing", lambda: True)
        model.gate.clear()
        model.entered.clear()
        model.layers_run.clear()
        deadline = time.monotonic() + 0.2
        late = scheduler.submit([item("late", 8)], deadline=deadline)
        assert model.entered.wait(5)
        leave("past its deadline", late, deadline)
        model.gate.set()
        assert late.result(timeout=5) is DEADLINE
        assert model.layers_run == [0, 1, 2, 3] and scheduler.failure is None
    finally:
        model.gate.set()
        scheduler.stop()


def test_a_caller_that_left_runs_none_of_its_remaining_batches():
    gate = threading.Event()
    model = GatedCallerModel(budget=64, gates={"long0": gate})
    scheduler = started(model)
    left = threading.Event()
    ran = {}

    def caller():
        ran["futures"] = scheduler.run_now(
            [[item("long0", 64), item("long1", 64)]], deadlines=[None], left=left
        )

    thread = threading.Thread(target=caller, name="caller")
    try:
        thread.start()
        assert model.entered.wait(5)
        left.set()
        gate.set()
        thread.join(5)
        assert ran["futures"][0].cancelled()
        assert model.calls == [["long0"]]
        wait_until(lambda: scheduler._pending_jobs == 0)
    finally:
        gate.set()
        scheduler.stop()


def test_stopping_answers_every_planned_and_queued_job():
    gate = threading.Event()
    model = GatedModel(budget=64, gates={"long0": gate})
    scheduler = started(model)
    long = scheduler.submit([item("long0", 64), item("long1", 64)], deadline=None)
    assert model.entered.wait(5)
    queued = scheduler.submit([item("queued", 8)], deadline=None)
    stopper = threading.Thread(target=scheduler.stop)
    stopper.start()
    time.sleep(0.05)
    gate.set()
    stopper.join(5)
    for future in (long, queued):
        with pytest.raises(RuntimeServiceError) as error:
            future.result(timeout=5)
        assert error.value.code == "not_ready"


def test_a_bundles_jobs_share_forwards_with_other_requests():
    jobs = [
        job([item("a", 9)], group=7),
        job([item("b", 17)], group=7),
        job([item("c", 5)]),
    ]
    assert len(batcher(FakeModel()).plan(jobs, None)) == 3
    (batch,) = batcher(FakeModel(), EngineArgs()).plan(jobs, None)
    assert names(batch) == ["a", "b", "c"]


def test_a_group_is_queued_at_once_and_answered_per_job():
    model = FakeModel()
    scheduler = Scheduler(model, batcher(model, EngineArgs()))
    scheduler.start()
    try:
        first, empty, second = scheduler.submit_group(
            [[item("a", 4)], [], [item("b", 6)]], deadlines=[None] * 3
        )
        assert first.result(timeout=5) == [[0.0, 4.0]]
        assert empty.result(timeout=5) == []
        assert second.result(timeout=5) == [[0.0, 6.0]]
        assert [sorted(call) for call in model.calls] == [["a", "b"]]
    finally:
        scheduler.stop()


def test_a_group_beyond_the_queue_bound_is_admitted_only_when_nothing_is_pending():
    scheduler = Scheduler(FakeModel(), batcher(), SchedulerLimits(max_queue=1))
    first = scheduler.submit_group(
        [[item("a", 4)], [item("b", 4)]], deadlines=[None, None]
    )
    with pytest.raises(RuntimeServiceError) as error:
        scheduler.submit_group([[item("c", 4)], [item("d", 4)]], deadlines=[None, None])
    assert error.value.code == "overloaded" and scheduler.depth() == 2
    scheduler.start()
    try:
        assert [future.result(timeout=5) for future in first] == [[[0.0, 4.0]]] * 2
    finally:
        scheduler.stop()


def test_a_group_timing_counts_a_forward_once_however_many_of_its_jobs_it_holds():
    timing = RunTiming()
    timing.ran(3, 0.010, 100.0)
    timing.ran(3, 0.010, 100.0)
    timing.ran(4, 0.005, 100.5)
    assert timing.forward == pytest.approx(0.015) and timing.done == 100.5


class SlowModel(FakeModel):
    """Every forward takes ``seconds``."""

    def __init__(self, seconds):
        super().__init__()
        self.seconds = seconds

    def run(self, items):
        time.sleep(self.seconds)
        return super().run(items)


@pytest.mark.parametrize("args, forwards", [(ALONE, 2), (EngineArgs(), 1)])
def test_a_group_timing_holds_the_forwards_that_ran_its_jobs(args, forwards):
    model = SlowModel(0.03)
    scheduler = Scheduler(model, batcher(model, args))
    scheduler.start()
    timing = RunTiming()
    try:
        submitted = time.monotonic()
        futures = scheduler.submit_group(
            [[item("a", 4)], [item("b", 6)]],
            deadlines=[None, None],
            timing=timing,
        )
        for future in futures:
            future.result(timeout=5)
        answered = time.monotonic()
        assert len(model.calls) == forwards
        assert forwards * 0.03 <= timing.forward <= timing.done - submitted
        assert submitted < timing.done <= answered
    finally:
        scheduler.stop()


def test_a_group_timing_leaves_the_forwards_of_other_jobs_to_its_wait():
    gate = threading.Event()
    model = GatedModel(gates={"blocker": gate})
    scheduler = started(model)
    timing = RunTiming()
    try:
        scheduler.submit([item("blocker", 8)], deadline=None)
        assert model.entered.wait(5)
        submitted = time.monotonic()
        (future,) = scheduler.submit_group(
            [[item("mine", 8)]], deadlines=[None], timing=timing
        )
        time.sleep(0.05)
        gate.set()
        future.result(timeout=5)
        waited = timing.done - submitted
        assert waited >= 0.05 and timing.forward < 0.025
    finally:
        gate.set()
        scheduler.stop()


def test_a_caller_records_its_group_timing_and_a_failed_forward_counts():
    model = WorkerModel(hold=0.01)
    scheduler = Scheduler(model, batcher(model))
    scheduler.start()
    try:
        timing = RunTiming()
        futures = scheduler.run_now([[item("a", 4)]], deadlines=[None], timing=timing)
        assert futures is not None and futures[0].done()
        assert model.threads == [threading.current_thread().name]
        assert timing.forward >= 0.01 and timing.done > 0
    finally:
        scheduler.stop()
    failing = Scheduler(FakeModel(fail=True), batcher())
    failing.start()
    try:
        timing = RunTiming()
        (future,) = failing.submit_group(
            [[item("a", 4)]], deadlines=[None], timing=timing
        )
        with pytest.raises(RuntimeError):
            future.result(timeout=5)
        assert timing.done > 0
    finally:
        failing.stop()


def test_depth_counts_waiting_jobs_in_a_shared_batch():
    gate = threading.Event()
    names = [str(i) for i in range(8)]
    model = GatedModel(gates=dict.fromkeys(names, gate))
    args = EngineArgs(max_num_seqs=4, max_num_batched_tokens=512)
    scheduler = Scheduler(model, batcher(model, args))
    futures = scheduler.submit_group(
        [[item(name, 8)] for name in names], deadlines=[None] * len(names)
    )
    assert scheduler.depth() == 8
    scheduler.start()
    try:
        assert model.entered.wait(5)
        assert len(model.calls[0]) == 4
        assert scheduler.depth() == 4
        waiting = next(i for i, name in enumerate(names) if name not in model.calls[0])
        assert futures[waiting].cancel()
        assert scheduler.depth() == 3
        gate.set()
        for future in futures:
            if not future.cancelled():
                future.result(timeout=5)
        assert scheduler.depth() == 0
    finally:
        gate.set()
        scheduler.stop()


def test_depth_excludes_remaining_batches_of_a_started_job():
    gate = threading.Event()
    model = GatedModel(gates={"a": gate, "b": gate, "c": gate})
    scheduler = Scheduler(model, batcher(model, ALONE))
    future = scheduler.submit([item(name, 8) for name in "abc"], deadline=None)
    scheduler.start()
    try:
        assert model.entered.wait(5)
        assert len(model.calls[0]) == 1
        assert scheduler.depth() == 0
        gate.set()
        future.result(timeout=5)
        assert len(model.calls) == 3
        assert scheduler.depth() == 0
    finally:
        gate.set()
        scheduler.stop()
