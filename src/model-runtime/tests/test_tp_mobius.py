"""End-to-end text checks against a full-width model, including native NPU."""

import asyncio
import os
from types import SimpleNamespace

import pytest
import torch
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.distributed.npu import NPUDevices
from vllm_srun.engines.native.models.branch import Context
from vllm_srun.engines.native.parallel.devices import CPUBackend
from vllm_srun.engines.native.parallel.muse_forward import MuseForward, MuseState
from vllm_srun.engines.native.parallel.npu import NPUBackend
from vllm_srun.execution.coordinator import ReservationError
from vllm_srun.execution.protocol import Access, Phase, RankStep
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.parallel.mobius import _Runner, text_binding
from vllm_srun.plugins.base import PackageRef, SurfaceRequest
from vllm_srun.plugins.execution import BatchInput
from vllm_srun.runtime import Runtime
from vllm_srun.supervision.readiness import GoldenResult
from vllm_srun.testing.mobius import write_extensions, write_fixture

from .test_mobius_extensions import QUESTIONS, ROLES, SPAN_QUESTIONS, SPAN_STATE, STATE

CORE = {"state": SPAN_STATE, "questions": {"topic": QUESTIONS["topic"]}}
MIXED = {"state": STATE, "roles": ROLES, "questions": QUESTIONS}
SPAN = {"state": SPAN_STATE, "questions": SPAN_QUESTIONS}
REPEATED_SPAN = {
    "state": SPAN_STATE,
    "questions": {f"who{i}": SPAN_QUESTIONS["who"] for i in range(3)},
}


def _call(runtime, body):
    status, reply = asyncio.run(runtime.call("decisions", body, size=1))
    assert status == 200, reply
    return {k: v for k, v in reply.items() if k not in ("model", "meta")}


def _close(actual, expected, path=()):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            if key in ("usage", "thresholds"):
                assert actual[key] == value, (*path, key)
            else:
                _close(actual[key], value, (*path, key))
    elif isinstance(expected, (list, tuple)):
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            _close(a, b, (*path, index))
    elif isinstance(expected, float):
        # Splitting the reduction can change which side of a BF16 rounding
        # boundary a row lands on. Labels, spans and usage remain exact.
        assert actual == pytest.approx(expected, abs=0.02), path
    else:
        assert actual == expected, path


@pytest.fixture(
    scope="module",
    params=[
        "cpu",
        pytest.param(
            "npu:0",
            marks=[
                pytest.mark.npu,
                pytest.mark.skipif(
                    os.environ.get("SR_TEST_NPU") != "1",
                    reason="requires assigned NPUs",
                ),
            ],
        ),
    ],
)
def models(request, tmp_path_factory):
    npu = request.param != "cpu"
    size = int(os.environ.get("SR_TEST_TP_SIZE", "2")) if npu else 2
    assert size in (2, 4)
    backend = (
        NPUBackend(NPUDevices(tuple(reversed(range(size))))) if npu else CPUBackend()
    )
    root = write_extensions(
        write_fixture(tmp_path_factory.mktemp("text")),
        kinds=("extract", "verify", "span", "relation"),
        fork_kinds=("extract", "span"),
        fork=2,
    )
    config = ServeConfig(
        models=(
            ModelConfig(
                model=str(root), name="fixture", device=request.param, dtype="bfloat16"
            ),
        ),
        offline=True,
        result_cache_entries=0,
        exit_on_device_error=False,
    )
    direct = Runtime(config)
    direct.start(background=False)
    try:
        # Also check the replay request's decoded answer against the original
        # single-device runtime before installing the CPU arithmetic oracle.
        expected = [
            (body, direct.lookup(None).answer_alone("decisions", body))
            for body in (CORE, REPEATED_SPAN)
        ]

        def verify(reference):
            for body, answer in expected:
                _close(reference("decisions", body), answer)
            return GoldenResult("matched", 2, 2, "single-device-mobius")

        def factory():
            package = MobiusFamily().verify(PackageRef(root))
            return text_binding(
                package,
                backend,
                limits=((32 if npu else 2) << 30,) * size,
                reserve_bytes=1 << 20,
                output_rank=1,
                verify=verify,
            )

        group = Runtime(config, group_bindings={"fixture": factory})
        try:
            group.start(background=False)
            if not npu:
                _wide_reference(direct.lookup(None).model.engine_model.backbone)
            yield direct, group
        finally:
            assert not group.stop()
    finally:
        assert not direct.stop()


@pytest.mark.parametrize("body", [CORE, MIXED, SPAN, REPEATED_SPAN])
def test_text_answers_and_usage(models, body):
    direct, group = models
    expected = _call(direct, body)
    actual = _call(group, body)
    assert "answers" in actual or "spans" in actual
    _close(actual, expected)


def test_text_only_image_error_explains_the_execution_mode(models, png_url):
    direct, group = models
    body = {**CORE, "images": [png_url(64, 64)]}
    for runtime, reason in (
        (direct, "its package has no vision pack, or PyTorch is older than 2.12"),
        (group, "MOBIUS tensor parallel execution supports text only"),
    ):
        status, reply = asyncio.run(runtime.call("decisions", body, size=1))
        assert status == 400 and reply["error"]["reason"] == "image_unsupported"
        assert reply["error"]["message"].endswith(reason)


class _FullRow(torch.nn.Module):
    """Independent, unsharded dot product with one final BF16 rounding."""

    def __init__(self, base):
        super().__init__()
        assert base.bias is None and base.weight.dtype == torch.bfloat16
        self.weight = base.weight

    def forward(self, x):
        return torch.nn.functional.linear(x.double(), self.weight.double()).to(x.dtype)


def _wide_reference(backbone):
    # CPU BF16 kernels can round a full-width dot differently across ISAs.
    # Give the unsharded CPU oracle the same accumulator precision as Gloo,
    # without sharing its slicing, route code, summation order or collectives.
    # Startup above and all NPU checks use the unmodified native runtime.
    for layer in backbone.layers:
        for row in (layer.self_attn.o_proj, layer.mlp.down_proj):
            row.base = _FullRow(row.base)
            row.factors = {
                k: (a.double(), b.double(), scale)
                for k, (a, b, scale) in row.factors.items()
            }


def test_cached_text_replay(models, monkeypatch):
    direct, group = models
    executor = group.lookup(None).binding.executor
    model = executor.frontend
    original = direct.lookup(None).model
    request = SurfaceRequest("decisions", REPEATED_SPAN, None, False, 0.0)
    items = model.plan_surface("decisions", request).items
    assert len(items) >= 3
    expected = original.run(original.plan_surface("decisions", request).items)
    batch = BatchInput(items, False, 0, "text", False)
    control_args = SimpleNamespace(nested=False, wrap=lambda f: f)
    whole = executor.run(batch, control_args)
    _close(whole, expected)
    monkeypatch.setattr(model, "limit", max(len(item.ids) for item in items))
    cached = executor.run(batch, control_args)
    _close(cached, expected)
    _close(cached, whole)
    control = executor._control
    exchange = control._exchange
    steps, probes = [], []

    def inspect(phase, controls=None, payload=b""):
        if phase == Phase.PROBE and not probes:
            # Lose the output member's copy before resuming. Only the first
            # two words are the state reference, the rest describe its identity.
            drops = [(999, 1)] * len(controls)
            drops[1] = controls[1][:2]
            exchange(Phase.DROP, drops)
            control.seq += 1
        replies = exchange(phase, controls, payload)
        if phase == Phase.PROBE:
            probes.append(replies)
        if phase == Phase.PREPARE:
            spec, _ = RankStep.unpack(controls[0], payload)
            steps.append((spec.access, spec.version))
        return replies

    monkeypatch.setattr(control, "_exchange", inspect)
    actual = executor.run(batch, control_args)
    # A replay includes the prefix in its matmuls. Its BF16 roundoff can
    # differ from a cache hit even though the logical rows are identical.
    _close(actual, cached)
    _close(actual, expected)
    assert probes[0] == [(0,) if i == 1 else (1,) for i in range(len(probes[0]))]
    assert probes[-1] == [(1,)] * len(probes[0])
    assert steps[:2] == [(Access.SAVE, 1), (Access.SAVE, 2)]
    assert steps[-1] == (Access.RELEASE, 2)
    assert all(not report.live_kv_bytes for report in executor.memory_stats())


def test_overflow_does_not_dispatch_or_retire_the_group(models, monkeypatch):
    _, group = models
    executor = group.lookup(None).binding.executor
    model = executor.frontend
    request = SurfaceRequest("decisions", CORE, None, False, 0.0)
    items = model.plan_surface("decisions", request).items
    batch = BatchInput(items, False, 0, "text", False)
    control = SimpleNamespace(nested=False, wrap=lambda f: f)
    pids = executor._group.pids
    with monkeypatch.context() as patch:
        patch.setattr(model, "limit", 1)
        with pytest.raises(ReservationError):
            executor.run(batch, control)
    assert executor.run(batch, control)
    assert executor._group.pids == pids


def test_output_probe_requires_the_right_state_and_all_pointer_rows():
    engine = SimpleNamespace(
        shard=SimpleNamespace(
            model=SimpleNamespace(layers=[None]),
            device=SimpleNamespace(device=torch.device("cpu")),
        ),
        workspace=SimpleNamespace(kv_heads=1, dim=4, hidden=8),
        dtype=torch.bfloat16,
        output=True,
    )
    engine.complete = lambda value: MuseForward.complete(engine, value)
    runner = _Runner(None, engine, None, 32)
    kv = torch.zeros((1, 3, 1, 4), dtype=engine.dtype)
    ctx = Context(kv, kv.clone(), 3)
    state = MuseState(ctx, 3, (0, 2), None, b"x" * 32)
    probe = tuple(state.digest)
    assert not runner.complete(state, probe)
    ctx.reads = torch.zeros((1, 8), dtype=engine.dtype)
    assert not runner.complete(state, probe)
    ctx.reads = torch.zeros((2, 8), dtype=engine.dtype)
    assert runner.complete(state, probe)
    assert not runner.complete(state, tuple(reversed(range(32))))
    engine.output = False
    ctx.reads = None
    assert runner.complete(state, probe)
    ctx.values = kv[:, :2]
    assert not runner.complete(state, probe)
