"""Segments behind segments (``models/segments.py``) through the native engine, on a small random Qwen3.5 backbone.

A segment must compute what it computes in the row of its ancestors and itself where no earlier part sees a later
one, plain and looped, with and without an adapter; and keeping a forward's states must change none of its answers.
FP32 on the CPU: the two sides differ by the order of FP32 sums only.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.accel.kernels import reference_kernels
from vllm_srun.engines.native import fast, models
from vllm_srun.engines.native.contexts import Contexts
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.engines.native.models.branch import (
    PREFIX_BIDIR,
    StaticBranches,
    pack_layout,
    static_layout,
)
from vllm_srun.engines.native.models.segments import (
    StaticKeeper,
    copied,
    keep_layout,
)
from vllm_srun.plugins.base import (
    BackboneSpec,
    BranchAdapterSpec,
    BranchBatch,
    DtypePolicy,
    EngineOptions,
    ModelSpec,
    SegmentBatch,
)

from .test_recurrence import BLOCKS, TOLERANCE, build, config, gap

LOOPS = {
    "plain": None,
    "all": {"blocks": BLOCKS, "steps": [0.5, 0.5], "scope": "all"},
    "questions": {"blocks": BLOCKS, "steps": [0.5, 0.5], "scope": "questions"},
}
RANK, ALPHA = 2, 2.0
# Merged factors round otherwise than factors applied beside the weights; the adapter itself moves these rows by more than 1.
MERGED = 0.01


def draw(length: int, seed: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 200, (length,), generator=generator).tolist()


# Two states, a preamble behind the first, branches behind the preamble and behind both states; a one-token
# preamble (shorter than the convolution's window) with a branch of its own.
STATES = [draw(70, 1), draw(9, 2)]
TREE = {
    "pre": (draw(30, 3), "state 0"),
    "a": (draw(5, 4), "pre"),
    "b": (draw(66, 5), "pre"),
    "c": (draw(12, 6), "state 0"),
    "dot": (draw(1, 7), "state 1"),
    "d": (draw(8, 8), "dot"),
}
ORDER = list(TREE)


def spec_of(directory, loop, adapter=None) -> ModelSpec:
    weights = directory / "model.safetensors"
    if not weights.exists():
        state = build(None).state_dict()
        save_file(
            {k: v.contiguous() for k, v in state.items() if not k.endswith("inv_freq")},
            str(weights),
        )
    return ModelSpec(
        name="tiny",
        backbone=BackboneSpec(
            model_type="qwen3_5_text",
            config=config(loop),
            weight_files=(weights,),
            branch_adapters={} if adapter is None else {"x": adapter},
        ),
        dtype=DtypePolicy(weights="float32", autocast=None),
        max_input_tokens=4096,
    )


def load(directory, loop, adapter=None):
    accelerator = CPUAccelerator()
    return NativeEngine().load(
        spec_of(directory, loop, adapter),
        accelerator,
        accelerator.devices()[0],
        EngineOptions(),
    )


@pytest.fixture(scope="module")
def directory(tmp_path_factory):
    return tmp_path_factory.mktemp("segments")


@pytest.fixture(scope="module")
def engines(directory):
    return {name: load(directory, loop) for name, loop in LOOPS.items()}


@pytest.fixture(scope="module")
def adapter(directory) -> BranchAdapterSpec:
    generator = torch.Generator().manual_seed(9)
    factors = {}
    for module, layer in build(None).named_modules():
        if isinstance(layer, torch.nn.Linear):
            for part, shape in (
                ("lora_a", (RANK, layer.in_features)),
                ("lora_b", (layer.out_features, RANK)),
            ):
                factors[f"{module}.{part}"] = 0.2 * torch.randn(
                    shape, generator=generator
                )
    save_file(factors, str(directory / "adapter.safetensors"))
    return BranchAdapterSpec(directory / "adapter.safetensors", RANK, ALPHA, prefix="")


def path_of(name: str) -> list[list[int]]:
    """A segment's ancestors, from the state on, and itself."""
    tokens, parent = TREE[name]
    if parent.startswith("state"):
        return [STATES[int(parent[-1])], tokens]
    return [*path_of(parent), tokens]


def row_of(backbone, parts: list[list[int]]) -> torch.Tensor:
    """The last part's hidden states in one row where every part sees the parts before it and itself, both ways."""
    ids = torch.tensor([[t for part in parts for t in part]])
    owner = torch.tensor([i for i, part in enumerate(parts) for _ in part])
    mask = (owner[:, None] >= owner[None])[None, None]
    place = torch.arange(ids.shape[1])[None, None].expand(3, 1, -1)
    questions = (owner > 0)[None, :, None]
    with torch.inference_mode():
        hidden = backbone.forward_embeds(
            backbone.embed(ids), place, mask, None, questions
        )
    return hidden[0, -len(parts[-1]) :]


def batch_of(keys=(None, None), adapted=()) -> SegmentBatch:
    """The states and the tree behind them, whole rows read; ``keys`` names the states to keep."""
    ids = [*STATES, *(TREE[name][0] for name in ORDER)]
    number = {f"state {i}": i for i in range(len(STATES))}
    number |= {name: len(STATES) + i for i, name in enumerate(ORDER)}
    return SegmentBatch(
        ids,
        [None] * len(STATES) + [number[TREE[name][1]] for name in ORDER],
        [tuple(range(len(tokens))) for tokens in ids],
        adapters=[None] * len(STATES)
        + [("x", 0) if name in adapted else None for name in ORDER],
        keys=[*keys, *([None] * len(ORDER))],
    )


def spied(monkeypatch, engine) -> list[list[int]]:
    """The states' tokens of every branched forward, and the segments' of every level."""
    seen: list[list[int]] = []
    level, branches = engine.backbone.forward_level, engine.backbone.forward_branches

    def forward_level(embeds, positions, level_, *rest):
        seen.append(level_.blocks)
        return level(embeds, positions, level_, *rest)

    def forward_branches(embeds, positions, layout, *rest, **extra):
        seen.append(["branches", layout.state_tokens])
        return branches(embeds, positions, layout, *rest, **extra)

    monkeypatch.setattr(engine.backbone, "forward_level", forward_level)
    monkeypatch.setattr(engine.backbone, "forward_branches", forward_branches)
    return seen


@pytest.mark.parametrize("name", LOOPS)
def test_a_segment_equals_the_row_of_its_ancestors_and_itself(engines, name):
    engine = engines[name]
    got = engine.segments(batch_of())
    for state, hidden in zip(STATES, got, strict=False):
        questions = LOOPS[name] is not None and LOOPS[name]["scope"] == "questions"
        backbone = engine.backbone if not questions else engines["plain"].backbone
        if questions:
            # A question-only loop leaves a state as the plain model has it only up to its first looped block.
            assert hidden.shape == (len(state), 48)
            continue
        assert gap(hidden, row_of(backbone, [state])) < TOLERANCE
    for segment, hidden in zip(ORDER, got[len(STATES) :], strict=True):
        parts = path_of(segment)
        if name == "questions" and len(parts) > 2:
            continue  # a row cannot say which pass of a preamble its branches read
        assert gap(hidden, row_of(engine.backbone, parts)) < TOLERANCE, segment


BRANCHED = [draw(20, 11), draw(6, 12), draw(9, 13)]
OWNERS = [1, 0, 0]


@pytest.mark.parametrize("name", LOOPS)
def test_a_branched_forward_keeps_its_states_and_its_bits(
    directory, engines, name, monkeypatch
):
    engine = load(directory, LOOPS[name])
    assert engine.keeps_contexts and engine.supports_segments
    alone = engine.branch(BranchBatch(STATES, BRANCHED, OWNERS))
    assert engine.contexts is None
    keys = ["one", "two"]
    kept = engine.branch(BranchBatch(STATES, BRANCHED, OWNERS, keys=keys))
    assert torch.equal(kept, alone)
    assert len(engine.contexts) == 2
    fresh = engines[name].segments(batch_of())
    seen = spied(monkeypatch, engine)
    behind = engine.segments(batch_of(keys))
    # The first level holds what stands behind the states, never a state.
    assert seen[0] == [30, 12, 1]
    for segment, a, b in zip(ORDER, behind[2:], fresh[2:], strict=True):
        assert gap(a, b) < TOLERANCE, segment
    # One state kept, the other read again: the tree's rows are numbered by what stands there.
    seen.clear()
    mixed = engine.segments(batch_of([None, "two"]))
    assert seen[0] == [len(STATES[0])]
    assert mixed[1].shape[0] == 0 and gap(mixed[0], fresh[0]) < TOLERANCE
    for segment, a, b in zip(ORDER, mixed[2:], fresh[2:], strict=True):
        assert gap(a, b) < TOLERANCE, segment


@pytest.mark.parametrize("name", LOOPS)
def test_later_blocks_branch_from_a_kept_state(directory, name, monkeypatch):
    """The questions of one request over several forwards: only the first reads the state."""
    engine = load(directory, LOOPS[name])
    whole = engine.branch(BranchBatch(STATES, BRANCHED, OWNERS))
    engine.branch(BranchBatch(STATES[:1], BRANCHED[1:2], [0], keys=["one"]))
    seen = spied(monkeypatch, engine)
    later = engine.branch(BranchBatch(STATES[:1], BRANCHED[2:], [0], keys=["one"]))
    assert seen == [[len(BRANCHED[2])]]
    assert gap(later[0], whole[2]) < TOLERANCE
    # Beside a state that is not kept, and with readouts of its own: every row in the batch's order.
    seen.clear()
    got = engine.branch(
        BranchBatch(
            STATES,
            BRANCHED,
            OWNERS,
            readouts=[(0,), (2, 0), (0,)],
            keys=["one", None],
        )
    )
    assert ["branches", len(STATES[1])] in seen
    assert ["branches", len(STATES[0])] not in seen
    assert got.shape[0] == 4
    for index, row in enumerate((0, None, 1, 2)):
        if row is not None:
            assert gap(got[index], whole[row]) < TOLERANCE


def test_a_kept_state_holds_the_reads_its_batch_asked_for(directory, adapter):
    engine = load(directory, LOOPS["all"], adapter)
    tokens, positions = TREE["c"][0], (3, 40, 41)
    fork = [("x", 0), ("x", 0)]
    batch = SegmentBatch(
        [STATES[0], tokens], [None, 0], [positions, (0,)], fork, keys=["own", None]
    )
    first, second = engine.segments(batch), engine.segments(batch)
    assert first[0].shape[0] == len(positions)
    assert torch.equal(second[0], first[0])
    assert gap(second[1], first[1]) < TOLERANCE


def test_kept_states_make_room(directory, engines, monkeypatch):
    """A state past the limit is read again, and so is every one when the device runs out of memory."""
    engine = load(directory, LOOPS["all"])
    keys = ["one", "two"]
    fresh = engines["all"].segments(batch_of())[len(STATES) :]
    engine.branch(BranchBatch(STATES, BRANCHED, OWNERS, keys=keys))
    size = engine.contexts.bytes
    engine.contexts.limit = size - 1
    engine.contexts.clear()
    engine.branch(BranchBatch(STATES, BRANCHED, OWNERS, keys=keys))
    assert len(engine.contexts) == 1 and 0 < engine.contexts.bytes < size
    calls = []
    level = engine.backbone.forward_level

    def failing(*args):
        calls.append(len(engine.contexts))
        if len(calls) == 1:
            raise torch.OutOfMemoryError
        return level(*args)

    monkeypatch.setattr(engine.backbone, "forward_level", failing)
    got = engine.segments(batch_of(keys))[len(STATES) :]
    assert calls[:2] == [1, 0]
    for segment, a, b in zip(ORDER, got, fresh, strict=True):
        assert gap(a, b) < TOLERANCE, segment


@pytest.mark.parametrize("joined", [False, True], ids=["merged", "joined"])
@pytest.mark.parametrize("name", ["plain", "all"])
def test_a_static_layout_keeps_what_the_dynamic_one_does(
    directory, engines, name, joined
):
    """The buckets' layouts, padded and with states and blocks in one row, hold a state's rows elsewhere."""
    engine = load(directory, LOOPS[name])
    backbone = engine.backbone
    blocks, owners = [draw(20, 11), draw(6, 12)], [0, 1]
    if not joined:
        blocks, owners = [*blocks, draw(9, 13)], [0, 1, 1]
    shape, values = static_layout(
        STATES, blocks, owners, 4, joined=joined, merged=not joined
    )
    view = StaticBranches(shape, PREFIX_BIDIR, *pack_layout(shape, values), values)
    starts = values["cu_states"]
    lengths = [len(s) for s in STATES]
    kept, picks = keep_layout(
        shape, starts, lengths, [len(b) for b in blocks], owners, [0, 1]
    )
    keeper = StaticKeeper(shape, kept, torch.from_numpy(picks))

    def run(**extra) -> torch.Tensor:
        with torch.inference_mode():
            return backbone.forward_branches(
                backbone.embed(view.ids[None]),
                view.positions.expand(3, -1),
                view,
                view.last,
                **extra,
            )

    assert torch.equal(run(keeper=keeper), run())
    engine.contexts = Contexts(1 << 30)
    keys = ["one", "two"]
    spans = [(a, a + n) for a, n in zip(starts, lengths, strict=False)]
    for key, part in zip(keys, copied(keeper.stores, spans, lengths), strict=True):
        engine.contexts.put(key, replace(part, reads=torch.zeros(0, 48)))
    behind = engine.segments(batch_of(keys))[len(STATES) :]
    fresh = engines[name].segments(batch_of())[len(STATES) :]
    for segment, a, b in zip(ORDER, behind, fresh, strict=True):
        assert gap(a, b) < TOLERANCE, segment


@pytest.mark.parametrize("name", ["plain", "all"])
def test_an_adapter_acts_on_its_segments_only(engines, directory, adapter, name):
    """Adapted segments compute what the merged weights compute; the backbone itself never sees the adapter."""
    engine = load(directory, LOOPS[name], adapter)
    assert engine.adapted is not engine.backbone
    assert engine.parameter_count() == engines[name].parameter_count()
    blocks, owners = [draw(20, 11), draw(6, 12)], [0, 1]
    batch = BranchBatch(STATES, blocks, owners)
    assert torch.equal(engine.branch(batch), engines[name].branch(batch))

    plain = engine.segments(batch_of())
    assert all(
        torch.equal(a, b)
        for a, b in zip(plain, engines[name].segments(batch_of()), strict=True)
    )
    got = engine.segments(batch_of(adapted=("dot", "d")))
    changed = {ORDER.index("dot"), ORDER.index("d")}
    for i, (a, b) in enumerate(zip(got, plain, strict=True)):
        if i - len(STATES) in changed:
            assert gap(a, b) > 0.05
        else:
            assert gap(a, b) < TOLERANCE

    # A state of its own with the adapter on, and a branch behind it: the backbone with the factors merged.
    merged = models.build("qwen3_5_text", config(LOOPS[name]))
    merged.load_state_dict(engine.backbone.state_dict(), strict=False)
    merged.kernels = reference_kernels("cpu")
    from safetensors.torch import load_file

    factors = load_file(str(adapter.weight_file))
    with torch.no_grad():
        for module, layer in merged.named_modules():
            if isinstance(layer, torch.nn.Linear):
                a, b = (factors[f"{module}.{part}"] for part in ("lora_a", "lora_b"))
                layer.weight.copy_(layer.weight + b @ a * ALPHA / RANK)
    tokens = TREE["c"][0]
    whole = [tuple(range(len(STATES[0]))), tuple(range(len(tokens)))]
    state, hidden = engine.segments(
        SegmentBatch([STATES[0], tokens], [None, 0], whole, adapters=[("x", 0)] * 2)
    )
    assert gap(state, row_of(merged.eval(), [STATES[0]])) < MERGED
    assert gap(hidden, row_of(merged, [STATES[0], tokens])) < MERGED
    assert gap(hidden, plain[len(STATES) + ORDER.index("c")]) > 100 * MERGED


def test_a_late_fork_adapts_a_state_from_its_layer_up(engines, directory, adapter):
    engine = load(directory, None, adapter)
    tokens = TREE["c"][0]
    whole = [tuple(range(len(STATES[0]))), tuple(range(len(tokens)))]

    def run(first: int):
        return engine.segments(
            SegmentBatch(
                [STATES[0], tokens], [None, 0], whole, adapters=[("x", first), ("x", 0)]
            )
        )

    full, late, never = run(0), run(5), run(8)
    plain = engines["plain"].segments(SegmentBatch([STATES[0]], [None], whole[:1]))[0]
    assert torch.equal(never[0], plain)
    assert gap(late[0], plain) > 0.05
    assert gap(late[0], full[0]) > 0.05
    assert gap(late[1], full[1]) > 0.05


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"parents": [1, None]}, "comes before"),
        ({"reads": [(0,), (99,)]}, "read outside"),
        ({"adapters": [None, ("y", 0)]}, "no branch adapter"),
        ({"reads": [(0,)]}, "every segment"),
        ({"keys": [None, "x"]}, "only a root"),
        ({"keys": ["x"]}, "one key or None"),
    ],
)
def test_a_malformed_batch_is_refused(engines, change, match):
    fields = {
        "ids": [STATES[1], TREE["d"][0]],
        "parents": [None, 0],
        "reads": [(0,), (0,)],
        **change,
    }
    with pytest.raises(ValueError, match=match):
        engines["plain"].segments(SegmentBatch(**fields))


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, RuntimeError])
def test_a_full_device_switches_off_no_fused_layer(monkeypatch, error):
    """A kernel that fails on a shape hands the layer to its eager forward from then on; a forward out of memory is the
    engine's to answer, and the shape runs again once there is room."""

    def fail(hidden):
        raise error("no")

    monkeypatch.setattr(fast, "fused_applies", lambda hidden: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    layer = SimpleNamespace(_fused_failed=set(), _fused_forward=fail)
    hidden = torch.zeros(1, 3, 4)
    if error is RuntimeError:
        assert fast.run_fused(layer, lambda hidden: "eager", hidden) == "eager"
        assert layer._fused_failed == {(1, 3, 4)}
        return
    with pytest.raises(torch.OutOfMemoryError):
        fast.run_fused(layer, lambda hidden: "eager", hidden)
    assert not layer._fused_failed


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, RuntimeError])
def test_a_full_device_switches_off_no_question_pass(monkeypatch, error):
    """The question passes of a loop, as ``run_fused``."""

    def fail(layer, hidden):
        raise error("no")

    monkeypatch.setattr(fast, "fused_applies", lambda hidden: True)
    monkeypatch.setattr(fast, "_qwen3_5_questions", fail)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    layer = SimpleNamespace(
        _fused_failed=set(), forward_questions=lambda hidden: "eager"
    )
    fast._install_fused_questions(layer)
    hidden = torch.zeros(1, 3, 4)
    if error is RuntimeError:
        assert layer.forward_questions(hidden) == "eager"
        assert layer._fused_failed == {("questions", (1, 3, 4))}
        return
    with pytest.raises(torch.OutOfMemoryError):
        layer.forward_questions(hidden)
    assert not layer._fused_failed
