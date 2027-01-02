"""MOBIUS text planning, replay identity and the pre-COMMIT answer boundary."""

from dataclasses import replace

import pytest
import torch
from safetensors.torch import load_file
from vllm_srun.execution.coordinator import ReservationError
from vllm_srun.execution.protocol import Access, ProtocolError
from vllm_srun.families.mobius import tp_codec, tp_readout, tp_steps, tp_weights
from vllm_srun.families.mobius.family import MobiusFamily, MobiusItem, MobiusState
from vllm_srun.plugins.base import PackageRef
from vllm_srun.plugins.execution import BatchInput
from vllm_srun.testing.mobius import write_extensions, write_fixture

TEXT = ("extract", "span", "verify", "relation")


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = write_fixture(tmp_path_factory.mktemp("mobius-plan"))
    write_extensions(root, kinds=TEXT, fork=2)
    verified = MobiusFamily().verify(PackageRef(root))
    return verified, tp_weights.describe(verified)


def item(state, token=9, kind=None, *, pointer=False):
    return MobiusItem(
        "question",
        "noul",
        [token],
        ["no", "yes"],
        [],
        state,
        1 + len(state.ids),
        extension=kind,
        adapter=kind,
        pointer=pointer,
    )


def steps(release, items, limit=64):
    frontend = tp_steps.frontend(*release, limit)
    batch = BatchInput(items, False, 0, "text", False)
    return tp_steps.plan(frontend, 2, batch)


def test_regroup_preserves_slots_and_distinguishes_forks(release):
    _, package = release
    plain = MobiusState((1, 2, 3), (0, 1), blocks=2)
    forked = replace(plain, fork=("span", 2), blocks=1)
    items = [
        item(plain, 4, "verify"),
        item(forked, 5, "span", pointer=True),
        item(plain, 6, "extract", pointer=True),
    ]
    first, second = steps(release, items)
    assert (first.slots, second.slots) == ((0, 2), (1,))
    fresh, fork = (
        tp_codec.unpack(s.payload.ranks[0], package) for s in (first, second)
    )
    assert fresh.state_digest != fork.state_digest
    assert fresh.blocks == ((4,), (6,))
    assert fresh.adapters == ("verify", "extract")
    assert fork.fork == ("span", 2)
    assert fresh.batch().state_reads == fork.batch().state_reads == [(0, 1)]
    assert fresh.batch().owners == [0, 0]
    assert fresh.readout_bytes > 0


def test_replay_requires_original_state_and_questions(release):
    _, package = release
    state = MobiusState((1, 2, 3), (0, 2), blocks=3)
    items = [item(state, i, "verify", pointer=i > 4) for i in (4, 5, 6)]
    plan = steps(release, items, 4)
    saved = next(plan).payload.ranks[0]
    assert saved.access == Access.SAVE
    work = plan.send(1).payload
    cached, retry = work.ranks[0], work.recompute[0]
    assert cached.access == Access.READ
    assert retry.access == Access.SAVE and retry.version == 2
    assert work.probe == tuple(tp_codec.unpack(saved, package).state_digest)
    hit = tp_codec.unpack(cached, package)
    assert hit.batch().states == [[]] and hit.context_length == len(state.ids)
    assert hit.positions == state.reads and hit.reads[0].pointer
    work.validate_retry(cached, retry)
    # Prefix corruption must be detected even if its *claimed* digest matches.
    bad = replace(retry, payload=retry.payload[:-1] + b"\x04")
    with pytest.raises(ProtocolError, match="identity"):
        work.validate_retry(cached, bad)
    changed = tp_codec.encode(
        package,
        replace(tp_codec.unpack(retry, package).batch(), blocks=[[7]]),
        hit.reads,
        hit.width,
    )
    with pytest.raises(ProtocolError, match="logical step"):
        work.validate_retry(
            cached, replace(changed, access=Access.SAVE, key=retry.key, version=2)
        )
    final = plan.send(2).payload
    last = final.ranks[0]
    assert last.access == Access.RELEASE and last.version == 2
    assert final.recompute[0].access == Access.NONE
    final.validate_retry(last, final.recompute[0])
    with pytest.raises(StopIteration):
        next(plan)


def test_planner_declines_before_dispatch_and_checks_feedback(release):
    state = MobiusState((1, 2, 3), blocks=2)
    first = item(state)
    for invalid in (replace(first, block=[4, 5]), replace(first, readouts=(1,))):
        with pytest.raises(ReservationError) as exc:
            next(steps(release, [first, invalid], 4))
        assert exc.value.exceeds_limit
    for version in (None, 2):
        plan = steps(release, [first, first], 4)
        assert next(plan).payload.ranks[0].access == Access.SAVE
        with pytest.raises(ProtocolError, match="version"):
            plan.send(version)


def test_pointer_reply_splits_even_when_all_inputs_fit(release):
    size = 32_760
    state = MobiusState((1,) * size, tuple(range(size)), blocks=5)
    branch = item(state, kind="extract", pointer=True)
    plan = steps(release, [branch] * 5, size + 5)
    first = next(plan)
    last = plan.send(1)
    assert first.slots == (0, 1, 2, 3)
    assert last.slots == (4,)
    for step in (first, last):
        assert step.payload.ranks[0].fits_frame(step.slots)
    assert last.payload.recompute[0].fits_frame(last.slots)


def test_bad_wire_layout_is_rejected_before_forward(release):
    _, package = release
    state = MobiusState((1, 2, 3), (0, 1))
    branch = item(state, kind="extract", pointer=True)
    rank = next(steps(release, [branch])).payload.ranks[0]
    for malformed in (
        replace(rank, payload=rank.payload[:-1]),
        replace(rank, units=rank.units + 1),
        replace(rank, width=rank.width + 1),
        replace(rank, access=Access.READ, key=1, version=1),
    ):
        with pytest.raises(ProtocolError):
            tp_codec.unpack(malformed, package)
    for invalid in (
        replace(branch, state=replace(state, reads=(1, 1))),
        replace(branch, state=replace(state, reads=(0, 3))),
        replace(branch, block=[package.config["vocab_size"]]),
        replace(branch, adapter="verify"),
        replace(branch, pointer=False),
        replace(branch, state=replace(state, fork=("span", 2))),
    ):
        bad = next(steps(release, [invalid])).payload.ranks[0]
        with pytest.raises(ProtocolError):
            tp_codec.unpack(bad, package)


def test_precommit_checks_padding_probabilities_and_pointer_positions(release):
    verified, package = release
    files = {
        name: load_file(str(verified.ref.root / name))
        for name in {h.file for h in package.heads}
    }
    heads = package.bind_heads(
        {h.name: files[h.file][h.key] for h in package.heads}, torch.device("cpu")
    )
    frontend = tp_steps.frontend(*release, 64)
    state = MobiusState((1, 2, 3), (0, 2), blocks=2)
    items = [item(state, 4, "verify"), item(state, 5, "verify", pointer=True)]
    work = next(steps(release, items)).payload
    data = tp_codec.unpack(work.ranks[0], package)
    hidden = torch.ones((2, package.config["hidden_size"]), dtype=torch.bfloat16)
    for missing in (None, hidden[:1]):
        with pytest.raises(ProtocolError, match="incomplete"):
            tp_readout.read_rows(data, package, heads, hidden, missing)
    rows = tp_readout.read_rows(data, package, heads, hidden, hidden)
    work.validate(rows)
    # FP32 roundoff in the options is allowed. The two pointer scores
    # need not sum to one.
    work.validate((rows[0], (1, (0.5, 0.5000001, 0.8, 0.9))))
    probs = heads.extensions["verify"].heads
    options = probs.probabilities(hidden[0], 2)
    assert tp_steps.decode(frontend, items, [v for _, v in rows]) == [
        (options, None),
        (options, probs.pointer(hidden, hidden[1])),
    ]
    for invalid in (
        rows[:1],
        rows[::-1],
        ((0, (0.5, 0.5, 0.1, 0.0)), rows[1]),
        ((0, (0.3, 0.5, 0.0, 0.0)), rows[1]),
        ((0, (0.5, 0.500002, 0.0, 0.0)), rows[1]),
        ((0, (0.0, 1.0000001, 0.0, 0.0)), rows[1]),
        (rows[0], (1, (0.5, 0.5, 0.1))),
        (rows[0], (1, (0.5, 0.5, 0.1, 1.1))),
    ):
        with pytest.raises(ProtocolError):
            work.validate(invalid)


def test_group_preserves_state_order_and_checks_the_entire_frame(release):
    _, package = release
    plain = MobiusState((1, 2, 3), (0, 1), blocks=2)
    forked = replace(plain, fork=("span", 2), blocks=1)
    items = [item(plain, 4), item(forked, 5, "span", pointer=True), item(plain, 6)]
    frontend = tp_steps.frontend(*release, 64)
    batch = BatchInput(items, False, 0, "text", False)
    (step,) = tp_steps.plan(frontend, 2, batch, pack_fresh=True)
    frame = step.payload.ranks[0]
    assert frame.rows == step.slots == (0, 2, 1)
    assert frame.access == Access.NONE and frame.units == 9 and frame.width == 4
    a, b = tp_codec.unpack_group(frame, package)
    assert a.blocks == ((4,), (6,)) and b.fork == ("span", 2)
    assert (a.width, b.width) == (2, 4)
    rows = (
        (0, (0.5, 0.5, 0.0, 0.0)),
        (2, (0.5, 0.5, 0.0, 0.0)),
        (1, (0.5, 0.5, 0.2, 0.6)),
    )
    step.payload.validate(rows)
    for bad in [
        rows[:-1],
        rows[::-1],
        rows + rows,
        ((0, (0.5, 0.5, 0.0, 0.1)), *rows[1:]),
    ]:
        with pytest.raises(ProtocolError):
            step.payload.validate(bad)
    for bad_frame in [
        replace(frame, payload=frame.payload[:-1]),
        replace(frame, payload=frame.payload + b"x"),
        replace(frame, access=Access.SAVE, key=2, version=1),
        replace(frame, units=frame.units + 1),
        replace(frame, width=3),
        replace(frame, inputs=frame.inputs[:-1]),
    ]:
        with pytest.raises(ProtocolError):
            tp_codec.unpack_group(bad_frame, package)


def test_fresh_group_never_absorbs_a_cache_hit(release):
    state = MobiusState((1, 2, 3), (0, 2), blocks=2)
    items = [item(state, 4), item(state, 5)]
    frontend = tp_steps.frontend(*release, 4)
    gen = tp_steps.plan(
        frontend, 2, BatchInput(items, False, 0, "text", False), pack_fresh=True
    )
    first = next(gen).payload.ranks[0]
    assert first.access == Access.SAVE
    second = gen.send(1).payload.ranks[0]
    assert second.access == Access.RELEASE and second.key == first.key
