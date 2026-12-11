"""Cross-batch state reuse in the native Decision 3.0 serving path."""

from __future__ import annotations

import pytest
import torch
from vllm_srun.config import EngineArgs, ModelConfig, ServeConfig
from vllm_srun.engines.native import engine
from vllm_srun.engines.native.models import branch_cache
from vllm_srun.families.decision3 import package as pkg
from vllm_srun.plugins.base import BranchBatch
from vllm_srun.runtime import Runtime
from vllm_srun.testing.decision3 import write_fixture, write_quantized_fixture

from .test_state_once import FP32_TOLERANCE, QUESTIONS, STATE, call


def start(package, budget, *, device="cpu", dtype="float32"):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(package),
                    device=device,
                    options={"state_cache_bytes": budget},
                ),
            ),
            engine_args=EngineArgs(dtype=dtype),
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

        def count_path(module, name):
            observed = []
            run = getattr(module, name)

            def record(*args, **kwargs):
                observed.append(1)
                return run(*args, **kwargs)

            monkeypatch.setattr(module, name, record)
            return observed

        baseline = count_path(native_model(uncached).backbone, "forward_branches")
        encodes = count_path(branch_cache, "encode_state")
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
        assert len(encodes) == 1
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
        torch.testing.assert_close(warm, cold, atol=0, rtol=0)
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


def test_state_cache_enforces_bytes_and_is_empty_after_reload(tmp_path):
    package = write_fixture(tmp_path / "fixture", "prefix_bidir", seed=31)
    a = BranchBatch([[1, 2, 3, 4]], [[5, 6]], [0])
    b = BranchBatch([[4, 3, 2, 1]], [[5, 6]], [0])
    probe = start(package, 4 << 20)
    try:
        model = native_model(probe)
        model.branch(a)
        entry_bytes = model.receipt()["state_cache"]["bytes"]
        assert entry_bytes > 0
    finally:
        probe.stop()

    cached = start(package, entry_bytes)
    try:
        model = native_model(cached)
        first = model.branch(a)
        model.branch(b)
        torch.testing.assert_close(model.branch(a), first)
        stats = model.receipt()["state_cache"]
        assert stats == {"entries": 1, "bytes": entry_bytes, "hits": 0, "misses": 3}
        # An oversized snapshot can serve this call without evicting the retained one.
        large = BranchBatch([[4, 3, 2, 1, 7]], [[5, 6]], [0])
        model.branch(large)
        model.branch(a)
        assert model.receipt()["state_cache"] == {
            "entries": 1,
            "bytes": entry_bytes,
            "hits": 1,
            "misses": 4,
        }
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

        monkeypatch.setattr(branch_cache, "encode_state", fail_encode)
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
