"""CPU encoder compilation, precision and eager reference isolation with tiny weights."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.engines.native.engine import NativeEngineModel
from vllm_srun.engines.native.models.ultrabert import UltraBertBackbone
from vllm_srun.plugins.base import (
    BackboneSpec,
    DtypePolicy,
    EncoderBatch,
    EngineOptions,
    ModelSpec,
)
from vllm_srun.plugins.execution import is_reference, run_reference
from vllm_srun.testing.vela3 import ultrabert_config


def model(
    extra=None,
    reduced_kind=None,
    adapter=False,
    bf16=None,
    spec_changes=None,
):
    config = ultrabert_config(300)
    backbone = UltraBertBackbone(config).eval()
    router = UltraBertBackbone(config).eval()
    if adapter:
        from vllm_srun.engines.native.models.lora import attach

        for stack in (backbone, router):
            targets = [
                name
                for name, layer in stack.named_modules()
                if isinstance(layer, torch.nn.Linear)
            ]
            attach(stack, targets, rank=4, scaling=2.0)
    accelerator = CPUAccelerator()
    spec = ModelSpec(
        "tiny",
        BackboneSpec("ultrabert", config, (), ""),
        DtypePolicy(reduced_cpu=reduced_kind),
        max_input_tokens=1024,
        encoder=True,
    )
    device = accelerator.devices()[0]
    spec = replace(spec, **(spec_changes or {}))
    if bf16 is not None:
        device = replace(device, bf16=bf16)
    return NativeEngineModel(
        backbone,
        accelerator,
        device,
        spec,
        EngineOptions(threads=1, **(extra or {})),
        None,
        branches={"router": router},
        reduced_kind=reduced_kind,
    )


def batch(branch=None):
    ids = torch.tensor([[1, 2, 3, 4]])
    return EncoderBatch(ids, torch.ones_like(ids), branch=branch)


def test_disabled_never_compiles(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("disabled encoder must not compile")

    monkeypatch.setattr(torch, "compile", forbidden)
    engine = model()
    engine.begin_traffic()
    assert engine.encode(batch()).hidden
    assert "encoder_compile" not in engine.receipt()
    assert engine.encoder_compilation() is None
    assert "encoder_bf16_autocast" not in engine.receipt()
    assert not engine.encoder_bf16_autocast
    engine.close()


def test_enabled_compiles_once_per_stack_but_references_stay_eager(monkeypatch):
    compiled = []

    def compiler(fn, **options):
        compiled.append((fn, options))

        def forward(*args):
            # Deliberate drift proves which path ran, unlike an identity mock.
            return {key: value + 0.125 for key, value in fn(*args).items()}

        return forward

    monkeypatch.setattr(torch, "compile", compiler)
    engine = model({"encoder_compile": True})
    with torch.inference_mode():
        reference = engine.encode(batch()).hidden
        assert not compiled  # Startup is eager even without a scheduler scope.
        engine.begin_traffic()
        for branch in (None, "router"):
            eager = run_reference(
                lambda branch=branch: engine.encode(batch(branch))
            ).hidden
            for _ in range(2):
                actual = engine.encode(batch(branch)).hidden
                for key in eager:
                    torch.testing.assert_close(actual[key], eager[key] + 0.125)
            after = run_reference(
                lambda branch=branch: engine.encode(batch(branch))
            ).hidden
            assert all(torch.equal(eager[k], after[k]) for k in eager)
        after = run_reference(lambda: engine.encode(batch())).hidden
        assert all(torch.equal(reference[k], after[k]) for k in reference)
    assert len(compiled) == 2
    assert all(
        options["fullgraph"] and options["dynamic"] is True for _, options in compiled
    )
    assert engine.approximate_kernels
    receipt = engine.receipt()["encoder_compile"]
    assert receipt["dynamic"] is True
    assert receipt["reference"] == "eager"
    assert {key: value["calls"] for key, value in receipt["stacks"].items()} == {
        "backbone": 2,
        "router": 2,
    }
    engine.close()
    assert not engine.compiled_encoder.functions


def test_missing_compiled_layer_exits_are_rejected(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda *args, **options: lambda *inputs: {})
    engine = model({"encoder_compile": True})
    engine.begin_traffic()
    with pytest.raises(RuntimeError, match="incorrect layer exits"):
        engine.encode(batch())
    assert engine.compiled_encoder.stats["backbone"]["failures"] == 1
    engine.close()


def test_dynamo_recompile_limit_error_propagates_without_retry_or_eager(monkeypatch):
    from torch._dynamo.exc import FailOnRecompileLimitHit

    captures = []

    def compiler(fn, **options):
        captures.append(fn)

        def forward(*args):
            raise FailOnRecompileLimitHit("recompile limit")

        return forward

    monkeypatch.setattr(torch, "compile", compiler)
    engine = model({"encoder_compile": True})
    engine.begin_traffic()
    try:
        with pytest.raises(FailOnRecompileLimitHit, match="recompile limit"):
            engine.encode(batch())
        assert len(captures) == 1
        assert not engine.compiled_encoder.functions[id(engine.backbone)]
        assert engine.compiled_encoder.stats["backbone"]["failures"] == 1
    finally:
        engine.close()


def test_regions_are_bounded_and_evict_only_the_least_recent_variant(monkeypatch):
    from vllm_srun.engines.native import compiled

    entries = []

    def compiler(fn, **options):
        entries.append(fn)
        return fn

    monkeypatch.setattr(torch, "compile", compiler)
    monkeypatch.setattr(compiled, "_REGION_LIMIT", 2)
    engine = model({"encoder_compile": True})
    engine.begin_traffic()
    try:
        for width, exits in ((4, (1,)), (5, (2,)), (6, (1,)), (7, (3,))):
            ids = torch.ones(1, width, dtype=torch.long)
            engine.encode(EncoderBatch(ids, torch.ones_like(ids), layers=exits))
        cache = engine.compiled_encoder
        assert len(entries) == 3  # Dynamic widths reuse the same exit variant.
        variants = next(iter(cache.functions.values()))
        assert [signature[1] for signature in variants] == [(1,), (3,)]
        assert len(cache.functions) == 1
        assert cache.stats["backbone"]["evictions"] == 1
        assert cache.stats["backbone"]["entries"] == 2
        ids = torch.ones(1, 8, dtype=torch.long)
        engine.encode(EncoderBatch(ids, torch.ones_like(ids), layers=(2,)))
        assert len(entries) == 4  # Only the evicted variant is captured again.
        assert cache.stats["backbone"]["evictions"] == 2
    finally:
        engine.close()


def test_real_dynamo_neighboring_lengths_do_not_churn_after_eight_regions(
    monkeypatch, dynamo_capture
):
    from torch._dynamo import config
    from vllm_srun.engines.native.models import ultrabert

    monkeypatch.setattr(ultrabert, "LOCAL_QUERIES", 64)
    monkeypatch.setattr(ultrabert, "SDPA_QUERY_BLOCKS", 48)
    graphs = dynamo_capture.graphs
    engine = model({"encoder_compile": True})
    engine.begin_traffic()

    def check(width):
        ids = torch.ones(1, width, dtype=torch.long)
        request = EncoderBatch(ids, torch.ones_like(ids))
        expected = run_reference(lambda: engine.encode(request)).hidden
        actual = engine.encode(request).hidden
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[k], expected[k]) for k in expected)

    try:
        engine.encode(batch("router"))
        sibling_graphs = len(graphs)
        with config.patch(recompile_limit=8):
            for width in (32, 112, 176, 240, 304, 368, 432, 496):
                check(width)
            assert len(graphs) == sibling_graphs + 8
            for _ in range(2):
                # More lengths than the cache's entry limit must reuse the
                # ninth chunk region rather than consume an entry per shape.
                for width in range(560, 593):
                    check(width)
                assert len(graphs) == sibling_graphs + 9
            for width in (32, 112, 176, 240, 304, 368, 432, 496):
                check(width)
            engine.encode(batch("router"))
            assert len(graphs) == sibling_graphs + 9
        stats = engine.compiled_encoder.stats["backbone"]
        assert stats["entries"] == 9 and stats["evictions"] == 0
    finally:
        engine.close()


def test_real_dynamo_semantic_variants_have_independent_region_budgets(dynamo_capture):
    from torch._dynamo import config

    graphs = dynamo_capture.graphs
    engine = model({"encoder_compile": True})
    engine.begin_traffic()
    try:
        captured = []
        with config.patch(recompile_limit=8):
            for _ in range(2):
                for rows in (1, 2, 3):
                    for exits in ((0,), (1,), (1, 3)):
                        for normalize in (False, True):
                            for width in (32, 48):
                                ids = torch.ones(rows, width, dtype=torch.long)
                                layout = engine.backbone.padded(
                                    torch.ones_like(ids), rows, width, "cpu"
                                )
                                with torch.inference_mode():
                                    expected = engine.backbone.encode(
                                        ids, layout, exits, normalize
                                    )
                                    actual = engine.compiled_encoder.encode(
                                        engine.backbone,
                                        None,
                                        ids,
                                        layout,
                                        exits,
                                        normalize,
                                    )
                                assert actual.keys() == expected.keys() == set(exits)
                                assert all(
                                    torch.equal(actual[k], expected[k]) for k in exits
                                )
                captured.append(len(graphs))
        assert captured[0] == captured[1]
        assert engine.compiled_encoder.stats["backbone"]["entries"] == 12
        assert engine.compiled_encoder.stats["backbone"]["evictions"] == 0
    finally:
        engine.close()


@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
def test_real_inductor_matches_eager_and_preserves_references(autocast):
    from torch._dynamo import reset
    from vllm_srun.accel.cpu import native_bf16

    if autocast and not native_bf16():
        pytest.skip("native CPU BF16 required")
    reset()
    torch.manual_seed(7)
    engine = model(
        {"encoder_compile": True, "encoder_bf16_autocast": autocast}, adapter=True
    )
    weights = {
        name: parameter.detach().clone()
        for name, parameter in engine.backbone.named_parameters()
    }
    previous = {}
    try:
        engine.begin_traffic()
        for width in (32, 48, 32):
            ids = torch.arange(1, width + 1).unsqueeze(0)
            mask = torch.ones_like(ids)
            mask[:, -3:] = 0
            exits = (1, engine.backbone.num_layers)
            request = EncoderBatch(ids, mask, layers=exits)
            reference = run_reference(
                lambda request=request: engine.encode(request)
            ).hidden
            with (
                torch.inference_mode(),
                torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
            ):
                expected = engine.backbone.encode(
                    ids, engine.backbone.padded(mask, 1, width, "cpu"), exits, False
                )
            actual = engine.encode(request).hidden
            assert actual.keys() == expected.keys() == reference.keys() == set(exits)
            for key in exits:
                # BF16 fusion moves rounding points across the three layers.
                torch.testing.assert_close(
                    actual[key],
                    expected[key],
                    rtol=1e-2 if autocast else 1e-4,
                    atol=3e-2 if autocast else 1e-5,
                )
                if autocast:
                    assert torch.linalg.vector_norm(actual[key] - expected[key]) <= (
                        0.01 * torch.linalg.vector_norm(expected[key])
                    )
                if width in previous:
                    assert torch.equal(actual[key], previous[width][key])
            previous[width] = {key: value.clone() for key, value in actual.items()}
            after = run_reference(lambda request=request: engine.encode(request)).hidden
            assert all(torch.equal(reference[key], after[key]) for key in exits)
        assert len(engine.compiled_encoder.functions) == 1
        stats = engine.compiled_encoder.stats["backbone"]
        assert stats["calls"] == 3 and stats["failures"] == 0
        assert all(
            parameter.dtype == torch.float32 and torch.equal(parameter, weights[name])
            for name, parameter in engine.backbone.named_parameters()
        )
    finally:
        engine.close()
        reset()


@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
def test_real_inductor_chunk_dispatch_matches_plain_compilation(monkeypatch, autocast):
    from torch._dynamo import config as dynamo_config
    from torch._dynamo import reset
    from torch._inductor import config
    from vllm_srun.accel.cpu import native_bf16
    from vllm_srun.engines.native.models import ultrabert

    if autocast and not native_bf16():
        pytest.skip("native CPU BF16 required")
    monkeypatch.setattr(ultrabert, "LOCAL_QUERIES", 64)
    monkeypatch.setattr(ultrabert, "SDPA_QUERY_BLOCKS", 48)
    reset()
    torch.manual_seed(7)
    engine = model(
        {"encoder_compile": True, "encoder_bf16_autocast": autocast}, adapter=True
    )
    engine.begin_traffic()
    # Control: one dynamic callable, with ordinary Dynamo guards and no region
    # dispatch. Two chunk topologies fit within its default guard budget.
    direct = engine.compiled_encoder._compile(engine.backbone)
    exits = (1, engine.backbone.num_layers)
    try:
        for width in (32, 48, 176, 180, 176, 32):
            ids = torch.arange(1, width + 1).unsqueeze(0)
            mask = torch.ones_like(ids)
            mask[:, -3:] = 0
            request = EncoderBatch(ids, mask, layers=exits)
            layout = engine.backbone.padded(mask, 1, width, "cpu")
            reference = run_reference(
                lambda request=request: engine.encode(request)
            ).hidden
            with (
                torch.inference_mode(),
                torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
                dynamo_config.patch(specialize_float=True),
                config.patch(freezing=True, freezing_discard_parameters=False),
            ):
                eager = engine.backbone.encode(ids, layout, exits, False)
                expected = direct(ids, layout, exits, False)
            actual = engine.encode(request).hidden

            assert actual.keys() == expected.keys() == set(exits)
            assert all(torch.equal(actual[k], expected[k]) for k in exits)

            for key in exits:
                assert torch.linalg.vector_norm(actual[key] - eager[key]) <= (
                    0.01 * torch.linalg.vector_norm(eager[key])
                )
            after = run_reference(lambda request=request: engine.encode(request)).hidden
            assert all(torch.equal(reference[k], after[k]) for k in exits)
        assert len(engine.compiled_encoder.functions[id(engine.backbone)]) == 2
        assert engine.compiled_encoder.stats["backbone"]["evictions"] == 0
    finally:
        engine.close()
        reset()


@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("encoder_compile", [False, True])
def test_autocasts_eager_or_compiled_but_not_references(
    monkeypatch, adapter, encoder_compile
):
    compiled = []
    dtype = torch.bfloat16

    def compiler(fn, **options):
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == dtype
        assert not torch.is_grad_enabled()
        compiled.append(fn)

        def forward(*args):
            assert torch.is_autocast_enabled("cpu")
            assert not torch.is_grad_enabled()
            return fn(*args)

        return forward

    monkeypatch.setattr(torch, "compile", compiler)
    engine = model(
        {"encoder_compile": encoder_compile, "encoder_bf16_autocast": True},
        adapter=adapter,
        bf16=True,
    )
    state = {
        branch: {key: value.clone() for key, value in stack.state_dict().items()}
        for branch, stack in engine.stacks().items()
    }
    observed = []
    hooks = [
        layer.register_forward_hook(lambda _, args, out: observed.append(out.dtype))
        for stack in engine.stacks().values()
        for layer in stack.modules()
        if isinstance(layer, torch.nn.Linear)
    ]
    try:
        before = engine.encode(batch()).hidden
        assert not compiled and set(observed) == {torch.float32}
        assert not engine.receipt()["encoder_bf16_autocast"]["started"]
        engine.begin_traffic()
        for branch in (None, "router"):
            eager = run_reference(
                lambda branch=branch: engine.encode(batch(branch))
            ).hidden
            observed.clear()
            actual = engine.encode(batch(branch)).hidden
            assert set(observed) == {dtype}
            for key in eager:
                torch.testing.assert_close(
                    actual[key].float(), eager[key], rtol=0, atol=0.1
                )
            after = run_reference(
                lambda branch=branch: engine.encode(batch(branch))
            ).hidden
            assert all(torch.equal(eager[key], after[key]) for key in eager)
        assert len(compiled) == (2 if encoder_compile else 0)
        if encoder_compile:
            assert engine.receipt()["encoder_compile"]["autocast"] == "bfloat16"
        else:
            assert engine.compiled_encoder is None
        assert engine.receipt()["encoder_bf16_autocast"] == {
            "dtype": "bfloat16",
            "started": True,
            "scope": "encoder",
            "reference": "original",
        }
        assert engine.approximate_kernels
        assert all(
            torch.equal(engine.stacks()[branch].state_dict()[key], value)
            for branch, weights in state.items()
            for key, value in weights.items()
        )
        assert all(value.dtype == torch.float32 for value in before.values())
        assert not torch.is_autocast_enabled("cpu")
    finally:
        for hook in hooks:
            hook.remove()
        engine.close()


@pytest.mark.parametrize("name", ["encoder_compile", "encoder_bf16_autocast"])
@pytest.mark.parametrize("value", ["true", 1, None])
def test_encoder_options_require_booleans(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a boolean"):
        model({name: value})


def test_autocast_requires_native_bf16():
    with pytest.raises(ValueError, match="native CPU BF16"):
        model({"encoder_bf16_autocast": True}, bf16=False)


@pytest.mark.parametrize("name", ["encoder_compile", "encoder_bf16_autocast"])
def test_direct_engine_uses_shared_encoder_eligibility(name):
    with pytest.raises(ValueError, match=f"{name} requires unpacked, unreduced"):
        model(
            {name: True},
            spec_changes={"kernel_variants": {"linear": "float32-packed"}},
            bf16=True,
        )


@pytest.mark.parametrize("name", ["encoder_compile", "encoder_bf16_autocast"])
def test_direct_engine_checks_actual_device(monkeypatch, name):
    monkeypatch.setattr(
        CPUAccelerator, "torch_device", lambda *args: torch.device("cuda")
    )
    with pytest.raises(ValueError, match=f"{name} requires a native CPU encoder"):
        model({name: True}, bf16=True)


@pytest.mark.parametrize("name", ["encoder_compile", "encoder_bf16_autocast"])
def test_direct_engine_checks_actual_reduced_copy(name):
    with pytest.raises(ValueError, match=f"{name} requires unpacked, unreduced"):
        model(
            {name: True},
            reduced_kind="bfloat16",
            spec_changes={"dtype": DtypePolicy()},
            bf16=True,
        )


def test_direct_engine_checks_compiler_features(monkeypatch):
    from vllm_srun.engines.native import engine

    monkeypatch.setattr(engine, "unavailable_reason", lambda: "missing compiler API")
    with pytest.raises(
        ValueError, match="encoder_compile requires torch compiler features"
    ):
        model({"encoder_compile": True})


def test_effective_autocast_requires_fp32_weights():
    with pytest.raises(ValueError, match="encoder_bf16_autocast requires FP32"):
        model(
            {"encoder_bf16_autocast": True},
            spec_changes={"dtype": DtypePolicy(cpu_weights="bfloat16")},
            bf16=True,
        )


def test_eager_autocast_is_entered_on_device_thread_and_unwinds_on_failure(monkeypatch):
    import threading

    engine = model({"encoder_bf16_autocast": True}, bf16=True)
    caller = threading.get_ident()
    encode = engine.backbone.encode
    seen = []

    def forward(*args):
        assert threading.get_ident() != caller
        seen.append(torch.is_autocast_enabled("cpu"))
        assert not torch.is_grad_enabled()
        if not is_reference():
            raise RuntimeError("failed encoder")
        return encode(*args)

    monkeypatch.setattr(engine.backbone, "encode", forward)
    engine.begin_traffic()

    def execute(work):
        return engine.accelerator.execute(engine.device_info, work)

    try:
        reference = execute(
            lambda: run_reference(lambda: engine.encode(batch()))
        ).hidden
        with pytest.raises(RuntimeError, match="failed encoder"):
            execute(lambda: engine.encode(batch()))
        assert not execute(lambda: torch.is_autocast_enabled("cpu"))
        after = execute(lambda: run_reference(lambda: engine.encode(batch()))).hidden
        assert all(torch.equal(after[key], reference[key]) for key in reference)
        assert seen == [False, True, False]
        assert not torch.is_autocast_enabled("cpu")
    finally:
        engine.close()


@pytest.mark.parametrize("autocast", [False, True], ids=["fp32", "bf16"])
def test_real_dynamo_reuses_dynamic_lengths_and_preserves_layer_exits(
    dynamo_capture, autocast
):
    from vllm_srun.accel.cpu import native_bf16

    if autocast and not native_bf16():
        pytest.skip("native CPU BF16 required")
    graphs = dynamo_capture.graphs
    engine = model({"encoder_compile": True, "encoder_bf16_autocast": autocast})
    try:
        engine.begin_traffic()
        for width in (32, 64, 128, 48, 80, 96, 112, 144, 160, 176, 192, 208):
            ids = torch.ones(1, width, dtype=torch.long)
            request = EncoderBatch(
                ids, torch.ones_like(ids), layers=(1, engine.backbone.num_layers)
            )
            with torch.inference_mode():
                reference = run_reference(
                    lambda request=request: engine.encode(request)
                ).hidden
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    expected = engine.backbone.encode(
                        ids,
                        engine.backbone.padded(request.attention_mask, 1, width, "cpu"),
                        tuple(request.layers),
                        False,
                    )
                actual = engine.encode(request).hidden
            assert actual.keys() == expected.keys() == reference.keys()
            assert all(torch.equal(actual[key], expected[key]) for key in expected)
        assert len(graphs) == 1  # Dynamic from the first capture.
    finally:
        engine.close()


def test_reference_scope_restores_after_nested_call_and_failure():
    assert not is_reference()

    def work():
        assert is_reference()
        assert run_reference(is_reference)
        assert is_reference()
        raise RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        run_reference(work)
    assert not is_reference()


@pytest.mark.parametrize("freezing", [False, True])
def test_freezing_is_set_before_dynamo_not_only_in_backend_options(
    monkeypatch, freezing
):
    from torch._inductor import config

    def compiler(fn, **options):
        assert config.freezing is True
        assert config.freezing_discard_parameters is False
        assert "freezing" not in options.get("options", {})

        def forward(*args):
            assert config.freezing is True
            assert config.freezing_discard_parameters is False
            assert not torch.is_grad_enabled()
            return fn(*args)

        return forward

    monkeypatch.setattr(torch, "compile", compiler)
    with config.patch(freezing=freezing, freezing_discard_parameters=True):
        engine = model({"encoder_compile": True})
        engine.begin_traffic()
        assert engine.encode(batch()).hidden
        assert config.freezing is freezing
        assert config.freezing_discard_parameters is True
        assert engine.receipt()["encoder_compile"]["freezing"] is True
        engine.close()


@pytest.mark.parametrize("ambient", [False, True])
@pytest.mark.parametrize("failure", [None, "capture", "execution"])
def test_fixed_floats_are_scoped_to_compiled_calls_on_device_thread(
    monkeypatch, ambient, failure
):
    import threading

    from torch._dynamo import config

    caller = threading.get_ident()
    engine = model({"encoder_compile": True, "encoder_bf16_autocast": False})
    original = engine.backbone.encode
    observed = []

    def forward(*args):
        observed.append((is_reference(), config.specialize_float))
        return original(*args)

    def compiler(fn, **options):
        assert threading.get_ident() != caller
        assert config.specialize_float is True
        if failure == "capture":
            raise RuntimeError("failed capture")

        def compiled(*args):
            assert threading.get_ident() != caller
            assert config.specialize_float is True
            if failure == "execution":
                raise RuntimeError("failed execution")
            return fn(*args)

        return compiled

    monkeypatch.setattr(engine.backbone, "encode", forward)
    monkeypatch.setattr(torch, "compile", compiler)

    def work():
        with config.patch(specialize_float=ambient):
            before = engine.encode(batch()).hidden  # Startup stays eager.
            assert observed == [(False, ambient)]
            observed.clear()
            engine.begin_traffic()
            if failure is None:
                for _ in range(2):
                    actual = engine.encode(batch()).hidden
                    assert all(torch.equal(actual[k], before[k]) for k in before)
                assert observed == [(False, True), (False, True)]
            else:
                with pytest.raises(RuntimeError, match=f"failed {failure}"):
                    engine.encode(batch())
                assert engine.compiled_encoder.stats["backbone"]["failures"] == 1
                assert not observed
            assert config.specialize_float is ambient
            observed.clear()
            after = run_reference(lambda: engine.encode(batch())).hidden
            assert observed == [(True, ambient)]
            assert all(torch.equal(after[k], before[k]) for k in before)
            assert config.specialize_float is ambient

    previous = config.specialize_float
    try:
        engine.accelerator.execute(engine.device_info, work)
        assert config.specialize_float is previous
    finally:
        engine.close()


def test_real_dynamo_guards_changed_model_floats_and_reuses_dynamic_lengths(
    dynamo_capture,
):
    from torch._dynamo import config
    from vllm_srun.engines.native.compiled import CompiledEncoders

    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 0.125

        def encode(self, ids, layout, exits, normalize):
            return {exits[0]: ids.float() * self.scale}

    graphs = dynamo_capture.graphs
    stack = Stack().eval()
    compiled = CompiledEncoders()
    compiled.started = True
    try:
        with config.patch(specialize_float=False):
            for scale, count in ((0.125, 1), (0.25, 2), (0.125, 2)):
                stack.scale = scale
                for width in (7, 11):
                    ids = torch.ones(1, width, dtype=torch.long)
                    actual = compiled.encode(stack, None, ids, None, (1,), False)
                    assert torch.equal(
                        actual[1], stack.encode(ids, None, (1,), False)[1]
                    )
                    assert config.specialize_float is False
                    assert len(graphs) == count
                    assert all(dynamo_capture.specialize_float)
    finally:
        compiled.close()


def test_real_dynamo_isolates_stack_budgets_and_guard_chains(dynamo_capture):
    from torch._dynamo import config
    from vllm_srun.engines.native.compiled import CompiledEncoders

    class Stack(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def encode(self, ids, layout, exits, normalize):
            return {exits[0]: ids.float() * self.scale}

    entries, graphs = dynamo_capture.entries, dynamo_capture.graphs
    stacks = [Stack(float(i)).eval() for i in range(4)]
    # Two separately served models, two adapters each, all sharing Stack.encode.
    models = [CompiledEncoders(), CompiledEncoders()]
    for model in models:
        model.started = True
    try:
        with config.patch(cache_size_limit=2):
            for delta in (0.125, 0.25, 0.125):
                for index, stack in enumerate(stacks):
                    stack.scale = index + delta
                    for width in (7, 11):
                        ids = torch.ones(1, width, dtype=torch.long)
                        actual = models[index // 2].encode(
                            stack, str(index), ids, None, (1,), False
                        )
                        assert torch.equal(
                            actual[1], stack.encode(ids, None, (1,), False)[1]
                        )
        assert len(graphs) == 8  # Two specializations per independent entry.
        assert len(entries) == len(set(entries)) == 4
        assert all(stack.encode.__func__ is Stack.encode for stack in stacks)
    finally:
        for model in models:
            model.close()
