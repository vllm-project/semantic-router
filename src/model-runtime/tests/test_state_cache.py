"""Cross-batch state reuse in the native Decision 3.0 serving path."""

from __future__ import annotations

import pytest
import torch
from vllm_srun.config import EngineArgs, ModelConfig, ServeConfig
from vllm_srun.engines.native import engine
from vllm_srun.errors import UnsupportedArgumentError, VerificationError
from vllm_srun.families.decision3 import package as pkg
from vllm_srun.plugins.base import BranchBatch
from vllm_srun.runtime import Runtime
from vllm_srun.scheduler import yielding
from vllm_srun.testing.decision3 import write_fixture, write_quantized_fixture

from .test_state_once import FP32_TOLERANCE, QUESTIONS, STATE, call


def start(package, budget, *, device="cpu", dtype="float32", batch_invariant=False):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(package),
                    device=device,
                    options={"state_cache_bytes": budget},
                ),
            ),
            engine_args=EngineArgs(dtype=dtype, batch_invariant=batch_invariant),
            result_cache_entries=0,
        )
    )
    runtime.start(background=False)
    return runtime


def native_model(runtime):
    model = runtime.lookup(None).model.engine_model
    assert isinstance(model, engine.NativeEngineModel)
    return model


@pytest.mark.parametrize("layout", pkg.STATE_ONCE_MODES)
def test_cross_batch_state_cache_preserves_served_answers(
    tmp_path, monkeypatch, layout
):
    package = write_fixture(tmp_path / "fixture", layout, seed=31)
    uncached, cached = start(package, 0), start(package, 4 << 20)
    try:

        def record_state_rows(runtime):
            backbone = native_model(runtime).backbone
            forward = backbone.forward_branches
            observed = []

            def record(embeds, positions, branches, *args, **kwargs):
                observed.append(embeds.shape[1] - sum(branches.blocks))
                return forward(embeds, positions, branches, *args, **kwargs)

            monkeypatch.setattr(backbone, "forward_branches", record)
            return observed

        baseline = record_state_rows(uncached)
        cached_rows = record_state_rows(cached)
        model = native_model(cached)
        assert model.receipt()["state_cache"]["entries"] == 0
        for names in (("domain", "reasoning"), ("difficulty", "long"), ("single",)):
            questions = {
                name: (
                    QUESTIONS[name]
                    if name != "single"
                    else {"type": "noul", "instructions": "Is the input about sorting?"}
                )
                for name in names
            }
            body = {"state": STATE, "questions": questions}
            want_status, want = call(uncached, body)
            got_status, got = call(cached, body)
            assert want_status == got_status == 200
            for name in names:
                left, right = got["answers"][name], want["answers"][name]
                assert left.keys() == right.keys()
                assert "error" not in left and "error" not in right
                for key, value in right.items():
                    if isinstance(value, float) or key == "probabilities":
                        assert left[key] == pytest.approx(value, abs=FP32_TOLERANCE)
                    else:
                        assert left[key] == value
        stats = model.receipt()["state_cache"]
        assert len(baseline) == 2
        # One packed miss, then exactly one blocks-only forward per hit.
        assert baseline[0] > 0
        assert cached_rows == [baseline[0], 0, 0]
        assert stats == {"entries": 1, "bytes": stats["bytes"], "hits": 2, "misses": 1}
        assert 0 < stats["bytes"] <= 4 << 20
    finally:
        cached.stop()
        uncached.stop()


@pytest.mark.parametrize("layout", pkg.STATE_ONCE_MODES)
def test_cached_readouts_match_packed_branch(tmp_path, layout):
    package = write_fixture(tmp_path / "fixture", layout, seed=31)
    uncached, cached = start(package, 0), start(package, 4 << 20)
    try:
        one = [1, 2, 3, 4]
        two = [4, 3]
        batch = BranchBatch(
            [one, two, one.copy()],
            [[5, 6], [7], [8, 9], [6, 7, 8]],
            [1, 0, 2, 0],
            readouts=[(0, 1), (0,), (0,), (2, 0)],
        )
        baseline = native_model(uncached).branch(batch)
        model = native_model(cached)
        cold = model.branch(batch)
        warm = model.branch(batch)
        torch.testing.assert_close(cold, baseline, atol=FP32_TOLERANCE, rtol=0)
        torch.testing.assert_close(warm, cold, atol=FP32_TOLERANCE, rtol=0)
        assert model.receipt()["state_cache"]["entries"] == 2
        assert model.receipt()["state_cache"]["hits"] == 2

        # Put a cold state between branches reading the warm state.
        mixed = BranchBatch(
            [one, [4, 3, 8, 9]],
            [[5, 6], [7], [8, 9]],
            [0, 1, 0],
            readouts=[(0, 1), (0,), (1, 0)],
        )
        torch.testing.assert_close(
            model.branch(mixed),
            native_model(uncached).branch(mixed),
            atol=FP32_TOLERANCE,
            rtol=0,
        )
        stats = model.receipt()["state_cache"]
        assert stats["entries"] == 3
        assert stats["misses"] == stats["hits"] == 3
    finally:
        cached.stop()
        uncached.stop()


def test_warm_cache_does_not_bypass_state_reads_or_adapter_routing(tmp_path):
    package = write_fixture(tmp_path / "fixture", "prefix_causal", seed=31)
    runtime = start(package, 4 << 20)
    try:
        model = native_model(runtime)
        states, blocks, owners = [[1, 2, 3]], [[4, 5]], [0]
        batch = BranchBatch(states, blocks, owners)
        expected = model.branch(batch)
        warm = model.branch_reads(batch)
        torch.testing.assert_close(warm.blocks, expected, atol=FP32_TOLERANCE, rtol=0)
        assert warm.states == [None]
        before = model.receipt()["state_cache"]
        assert before["hits"] == 1

        batch.state_reads = [(0, 2)]
        result = model.branch_reads(batch)
        assert result.states[0] is not None and result.states[0].shape[0] == 2
        torch.testing.assert_close(result.blocks, expected, atol=FP32_TOLERANCE, rtol=0)
        batch.state_reads = None
        batch.adapters = ["missing"]
        with pytest.raises(ValueError, match="no branch adapter"):
            model.branch(batch)
        batch.adapters = None
        batch.forks = [("missing", 0)]
        with pytest.raises(ValueError, match="no branch adapter"):
            model.branch(batch)
        assert model.receipt()["state_cache"] == before
    finally:
        runtime.stop()


def test_header_v1_refuses_state_cache_only_when_enabled(tmp_path):
    package = write_fixture(tmp_path / "fixture", "ultra", seed=31)
    with pytest.raises(ValueError, match="header-v1"):
        start(package, 4 << 20)
    start(package, 0).stop()


def test_batch_invariant_rejects_state_reuse(tmp_path):
    package = write_fixture(tmp_path / "fixture", "prefix_bidir", seed=31)
    with pytest.raises(
        UnsupportedArgumentError, match=r"state_cache_bytes.*batch_invariant"
    ):
        start(package, 4 << 20, dtype="auto", batch_invariant=True)
    start(package, 0, dtype="auto", batch_invariant=True).stop()


def test_cache_too_small_for_a_golden_hit_is_refused(tmp_path):
    package = write_fixture(tmp_path / "fixture", "prefix_bidir", seed=31)
    with pytest.raises(VerificationError, match="miss and a hit"):
        start(package, 1)


@pytest.mark.parametrize("phase", ["cold", "warm"])
def test_cache_golden_rejects_incorrect_answers(tmp_path, monkeypatch, phase):
    package = write_fixture(tmp_path / "fixture", "prefix_bidir", seed=31)
    original = engine.branch_cached

    def corrupt(model, batch, device, cache):
        hits = cache.hits
        hidden = original(model, batch, device, cache)
        if (cache.hits > hits) == (phase == "warm"):
            return torch.zeros_like(hidden)
        return hidden

    monkeypatch.setattr(engine, "branch_cached", corrupt)
    with pytest.raises(VerificationError, match=f"{phase} state cache"):
        start(package, 4 << 20)


def test_cache_can_serve_a_nested_forward_between_layers(tmp_path):
    package = write_fixture(tmp_path / "fixture", "prefix_bidir", seed=31)
    runtime = start(package, 4 << 20)
    try:
        model = native_model(runtime)
        outer = BranchBatch([[1, 2, 3, 4]], [[5, 6]], [0])
        inner = BranchBatch([[4, 3, 2]], [[1]], [0])
        expected = model.branch(outer)
        nested = []

        def pause(settle):
            if nested:
                return False
            settle()
            # Fail promptly instead of hanging if the lock stops being reentrant.
            assert model._backbone_lock.acquire(blocking=False)
            model._backbone_lock.release()
            with yielding.suspended():
                nested.append(model.branch(inner))
            return True

        with yielding.yielding(pause):
            actual = model.branch(outer)
        torch.testing.assert_close(actual, expected, atol=FP32_TOLERANCE, rtol=0)
        assert len(nested) == 1
        torch.testing.assert_close(
            model.branch(inner), nested[0], atol=FP32_TOLERANCE, rtol=0
        )
    finally:
        runtime.stop()


def test_state_cache_enforces_bytes_and_is_empty_after_reload(tmp_path, monkeypatch):
    package = write_fixture(tmp_path / "fixture", "prefix_bidir", seed=31)
    # One entry must also be large enough for the startup golden state.
    tokens = [1, 2, 3, 4] * 64
    a = BranchBatch([tokens], [[5, 6]], [0])
    b = BranchBatch([tokens[::-1]], [[5, 6]], [0])
    probe = start(package, 4 << 20)
    try:
        model = native_model(probe)
        model.branch(a)
        entry_bytes = model.receipt()["state_cache"]["bytes"]
        assert entry_bytes > 0
    finally:
        probe.stop()

    large = BranchBatch([[*tokens, 7]], [[5, 6]], [0])
    mixed = BranchBatch([large.states[0], b.states[0]], [[5, 6], [5, 6]], [0, 1])
    uncached = start(package, 0)
    try:
        want_large = native_model(uncached).branch(large)
        want_mixed = native_model(uncached).branch(mixed)
    finally:
        uncached.stop()

    cached = start(package, entry_bytes)
    try:
        model = native_model(cached)
        first = model.branch(a)
        model.branch(b)
        torch.testing.assert_close(model.branch(a), first)
        stats = model.receipt()["state_cache"]
        assert stats == {"entries": 1, "bytes": entry_bytes, "hits": 0, "misses": 3}

        captures = []
        forward = model.backbone.forward_branches

        def observe(embeds, positions, branches, *args, **kwargs):
            result = forward(embeds, positions, branches, *args, **kwargs)
            captures.append(
                None
                if branches.capture is None
                else [len(layer) for layer in branches.capture]
            )
            return result

        monkeypatch.setattr(model.backbone, "forward_branches", observe)
        torch.testing.assert_close(
            model.branch(large), want_large, atol=FP32_TOLERANCE, rtol=0
        )
        assert captures == [None]
        torch.testing.assert_close(model.branch(a), first)
        assert model.receipt()["state_cache"] == {
            "entries": 1,
            "bytes": entry_bytes,
            "hits": 1,
            "misses": 4,
        }

        # Keep one packed forward and cache just the second miss.
        captures.clear()
        torch.testing.assert_close(
            model.branch(mixed), want_mixed, atol=FP32_TOLERANCE, rtol=0
        )
        assert captures == [[1] * len(model.backbone.layers)]
        torch.testing.assert_close(
            model.branch(b), want_mixed[1:], atol=FP32_TOLERANCE, rtol=0
        )
        assert model.receipt()["state_cache"]["hits"] == 2
    finally:
        cached.stop()

    reloaded = start(package, entry_bytes)
    try:
        model = native_model(reloaded)
        assert model.receipt()["state_cache"]["bytes"] == 0
        torch.testing.assert_close(model.branch(a), first)
        assert model.receipt()["state_cache"]["misses"] == 1
    finally:
        reloaded.stop()


@pytest.mark.gpu
def test_ada_fp8_state_cache_preserves_the_native_branch(tmp_path, monkeypatch):
    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        pytest.skip("NVIDIA Ada GPU required")

    plain = write_fixture(tmp_path / "plain", "turbo", seed=31)
    package = write_quantized_fixture(plain, tmp_path / "fp8", scheme="float8")
    native = start(package, 0, device="cuda:0", dtype="auto")
    requested = start(package, 4 << 20, device="cuda:0", dtype="auto")
    try:

        def fail_encode(*args, **kwargs):
            pytest.fail("Ada FP8 should keep the native packed projections")

        monkeypatch.setattr(engine, "branch_cached", fail_encode)
        model = native_model(requested)
        baseline = native_model(native)
        assert model.receipt()["state_cache_mode"] == "packed_attention"
        assert "state_cache" not in baseline.receipt()

        for names in (("domain", "reasoning"), ("difficulty", "long")):
            body = {
                "state": STATE,
                "questions": {name: QUESTIONS[name] for name in names},
            }
            want_status, want = call(native, body)
            got_status, got = call(requested, body)
            assert want_status == got_status == 200
            assert want["answers"] == got["answers"]
        assert model.receipt()["state_cache"]["entries"] == 0

        # Force eager dispatch with the tiny fixture. A real long input
        # selects it through the graph token limit.
        baseline.branch_graphs = model.branch_graphs = None
        state = list(range(1, 65))
        first = BranchBatch([state], [[1, 2], [3, 4, 5]], [0, 0])
        second = BranchBatch([state], [[5, 6], [8, 9, 7]], [0, 0])
        different_layout = BranchBatch([state], [[2, 3, 4], [3, 2]], [0, 0])
        different_state = BranchBatch([state[::-1]], first.blocks, first.owners)

        assert torch.equal(baseline.branch(first), model.branch(first))
        recorded = model.receipt()["state_cache"]
        assert recorded["entries"] == 1 and recorded["misses"] == 1
        assert recorded["bytes"] > 0
        assert model._packed_state_cache is not None
        model._packed_state_cache.max_bytes = recorded["bytes"]
        for batch in (second, different_layout, different_state, first, second):
            assert torch.equal(baseline.branch(batch), model.branch(batch))
        assert model.receipt()["state_cache"] == {
            "entries": 1,
            "bytes": recorded["bytes"],
            "hits": 2,
            "misses": 4,
        }
    finally:
        requested.stop()
        native.stop()
