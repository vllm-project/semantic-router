"""Gated LoRA (Vela 3.0 d3 sizes): one adapter on per forward, on some rows only, base(x) bit for bit elsewhere."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.engines.native.models.gated_lora import Gate, GatedLinear
from vllm_srun.families.decision3.family import Decision3Family
from vllm_srun.plugins.base import (
    AdapterGate,
    EngineOptions,
    ForwardBatch,
    GatedAdapterSpec,
    PackageRef,
)
from vllm_srun.testing import vela3_d3 as fixture

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def reference(base: torch.nn.Linear, x, a, b, scaling):
    """The released ``MultiLoRA`` with that adapter on: base(x) + ((x.float() @ A.T) @ B.T * s).to(y.dtype)."""
    y = base(x)
    return y + ((x.float() @ a.T) @ b.T * scaling).to(y.dtype)


@pytest.fixture
def linear():
    torch.manual_seed(0)
    base = torch.nn.Linear(8, 6).to(torch.bfloat16)
    gate = Gate()
    layer = GatedLinear(base, gate)
    a, b = torch.randn(2, 8), torch.randn(6, 2)
    layer.add("one", a, b, 1.5)
    layer.add("two", torch.randn(2, 8), torch.randn(6, 2), 0.5)
    x = torch.randn(3, 4, 8).to(torch.bfloat16)
    return base, gate, layer, a, b, x


def test_off_is_the_base_bit_for_bit(linear) -> None:
    base, _gate, layer, _a, _b, x = linear
    assert torch.equal(layer(x), base(x))


def test_on_is_the_released_adapter_math(linear) -> None:
    base, gate, layer, a, b, x = linear
    with gate.on(AdapterGate("one")):
        out = layer(x)
    expected = reference(base, x, a, b, 1.5)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)
    assert not torch.equal(out, base(x))
    assert torch.equal(layer(x), base(x))  # the gate closes after the block


def test_rows_off_the_gate_keep_the_base(linear) -> None:
    base, gate, layer, a, b, x = linear
    with gate.on(AdapterGate("one", (True, False, True))):
        out = layer(x)
    expected = reference(base, x, a, b, 1.5)
    assert torch.equal(out[0], expected[0]) and torch.equal(out[2], expected[2])
    assert torch.equal(out[1], base(x)[1])


def test_a_layer_without_that_adapter_is_the_base(linear) -> None:
    base, gate, layer, _a, _b, x = linear
    with gate.on(AdapterGate("absent")):
        assert torch.equal(layer(x), base(x))


def test_a_row_gate_must_cover_the_batch(linear) -> None:
    _base, gate, layer, _a, _b, x = linear
    with gate.on(AdapterGate("one", (True, False))), pytest.raises(ValueError):
        layer(x)


def test_held_buffers_gate_their_rows(linear) -> None:
    """A graphed forward reads the gated rows from buffers its replays rewrite."""
    base, gate, layer, a, b, x = linear
    expected = reference(base, x, a, b, 1.5)
    with gate.on(AdapterGate("one")):
        ((name, every),) = gate.indices(3, x.device)
        assert (name, every.tolist()) == ("one", [0, 1, 2])
        with gate.holding(((name, every),)):
            assert torch.equal(layer(x), expected)
        held = torch.tensor([1])
        with gate.holding(((name, held),)):
            out = layer(x)
            held.copy_(torch.tensor([2]))
            again = layer(x)
            # Also verify prepared 2D mm path invalidates cached rows when held buffer mutates.
            held.copy_(torch.tensor([1]))
            prep_1 = layer._apply_prepared(x, base(x), gate.active_groups(3, x.device))
            held.copy_(torch.tensor([2]))
            prep_2 = layer._apply_prepared(x, base(x), gate.active_groups(3, x.device))
    assert gate._cached_x is None and gate._cached_rows_2d is None
    assert torch.equal(out[1], expected[1]) and torch.equal(out[2], base(x)[2])
    assert torch.equal(again[2], expected[2]) and torch.equal(again[1], base(x)[1])
    torch.testing.assert_close(prep_1[1], expected[1], atol=2e-2, rtol=1e-2)
    assert torch.equal(prep_1[2], base(x)[2])
    torch.testing.assert_close(prep_2[2], expected[2], atol=2e-2, rtol=1e-2)
    assert torch.equal(prep_2[1], base(x)[1])
    with gate.on(AdapterGate(per_row=("two", None, "one"))):
        groups = gate.indices(3, x.device)
    assert [(name, rows.tolist()) for name, rows in groups] == [
        ("one", [2]),
        ("two", [0]),
    ]


def test_gate_caches_fp32_inputs_for_siblings_and_clears_on_exit() -> None:
    torch.manual_seed(0)
    gate = Gate()
    x = torch.randn(4, 3, 8, dtype=torch.bfloat16)
    idx_noncontig = torch.tensor([0, 2], dtype=torch.long)

    with gate.on(AdapterGate("one")):
        full_1 = gate.float_full(x)
        full_2 = gate.float_full(x)
        assert full_1 is full_2
        assert full_1.dtype == torch.float32

        all_1 = gate.float_rows_2d(x, "one", None)
        all_2 = gate.float_rows_2d(x, "one", None)
        assert all_1 is all_2
        assert all_1.shape == (12, 8)

        slc_1 = gate.float_rows_2d(x, "one", slice(1, 3))
        slc_2 = gate.float_rows_2d(x, "one", slice(1, 3))
        assert slc_1 is slc_2
        assert slc_1.shape == (6, 8)
        assert torch.equal(slc_1, x[1:3].reshape(-1, 8).float())

        idx_1 = gate.float_rows_2d(x, "one", idx_noncontig)
        idx_2 = gate.float_rows_2d(x, "one", idx_noncontig)
        assert idx_1 is idx_2
        assert torch.equal(
            idx_1, x.index_select(0, idx_noncontig).reshape(-1, 8).float()
        )

        # In-place mutation of x invalidates the cache via tensor version.
        x.add_(1.0)
        slc_after_mutate = gate.float_rows_2d(x, "one", slice(1, 3))
        assert slc_after_mutate is not slc_1
        assert torch.equal(slc_after_mutate, x[1:3].reshape(-1, 8).float())

        # A distinct tensor replaces the cache.
        other = torch.randn(4, 3, 8, dtype=torch.bfloat16)
        other_all = gate.float_rows_2d(other, "one", None)
        assert other_all is not all_1
        assert torch.equal(other_all, other.reshape(-1, 8).float())

    # Exiting gate.on() releases all activation references.
    assert gate._cached_x is None
    assert gate._cached_full is None
    assert gate._cached_rows_2d is None

    # Inference tensors (under torch.inference_mode) do not track _version and must cache cleanly.
    with torch.inference_mode(), gate.on(AdapterGate("one")):
        inf_x = torch.randn(4, 3, 8, dtype=torch.bfloat16)
        assert gate.float_full(inf_x) is gate.float_full(inf_x)
        assert gate.float_rows_2d(inf_x, "one", None) is gate.float_rows_2d(
            inf_x, "one", None
        )
    assert gate._cached_x is None


def test_prepared_2d_mm_path_matches_reference_across_selectors() -> None:
    torch.manual_seed(0)
    base1 = torch.nn.Linear(8, 6).to(torch.bfloat16)
    base2 = torch.nn.Linear(8, 6).to(torch.bfloat16)
    solo_base = torch.nn.Linear(6, 8).to(torch.bfloat16)
    gate = Gate()
    sib1 = GatedLinear(base1, gate, share_input=True)
    sib2 = GatedLinear(base2, gate, share_input=True)
    solo = GatedLinear(solo_base, gate, share_input=False)
    a1, b1 = torch.randn(2, 8), torch.randn(6, 2)
    a2, b2 = torch.randn(2, 8), torch.randn(6, 2)
    a3, b3 = torch.randn(2, 6), torch.randn(8, 2)
    for layer in (sib1, sib2):
        layer.add("one", a1, b1, 1.5)
        layer.add("two", a2, b2, 0.5)
    solo.add("one", a3, b3, 1.0)

    x_3d = torch.randn(4, 3, 8, dtype=torch.bfloat16)
    x_2d = torch.randn(4, 8, dtype=torch.bfloat16)
    cases = (
        AdapterGate("one"),
        AdapterGate("one", (False, True, True, False)),
        AdapterGate("one", (True, False, True, False)),
        AdapterGate(per_row=("one", "two", None, "one")),
    )
    for x in (x_3d, x_2d):
        for adapter in cases:
            with gate.on(adapter):
                groups = gate.active_groups(x.shape[0], x.device)
                got1 = sib1._apply_prepared(x, base1(x), groups)
                cached_after_sib1 = gate._cached_rows_2d
                assert cached_after_sib1 is not None and len(cached_after_sib1) > 0
                got2 = sib2._apply_prepared(x, base2(x), groups)
                assert gate._cached_rows_2d is cached_after_sib1

                want1 = sib1(x)
                want2 = sib2(x)
                torch.testing.assert_close(got1, want1, atol=2e-2, rtol=1e-2)
                torch.testing.assert_close(got2, want2, atol=2e-2, rtol=1e-2)

                # Solo projection clears sibling cache and never pins its own input.
                solo(got1)
                assert gate._cached_x is None
                assert gate._cached_rows_2d is None


def test_attach_gated_marks_only_sibling_projections_share_input(engines) -> None:
    _plain, gated = engines
    mlp_layers = [
        module
        for name, module in gated.backbone.named_modules()
        if isinstance(module, GatedLinear) and name.endswith((".gate_proj", ".up_proj"))
    ]
    down_layers = [
        module
        for name, module in gated.backbone.named_modules()
        if isinstance(module, GatedLinear) and name.endswith(".down_proj")
    ]
    assert mlp_layers and all(layer._share_input for layer in mlp_layers)
    assert down_layers and all(not layer._share_input for layer in down_layers)


@pytest.fixture(scope="module")
def written(tmp_path_factory) -> Path:
    return fixture.write_fixture(tmp_path_factory.mktemp("gated") / "pkg", "text", 5)


def load(written: Path, gated: bool):
    base = written.parent / f"{written.name}-base"
    family = Decision3Family()
    verified = family.verify(PackageRef(base))
    spec = family.describe(verified)
    if gated:
        adapters = {
            name: GatedAdapterSpec(written / file, rank, alpha)
            for name, (file, rank, alpha, _first) in fixture.ADAPTERS.items()
        }
        spec = replace(spec, backbone=replace(spec.backbone, gated=adapters))
    accelerator = CPUAccelerator()
    return NativeEngine().load(
        spec, accelerator, accelerator.devices()[0], EngineOptions()
    )


def batch(adapter: AdapterGate | None = None) -> ForwardBatch:
    ids = torch.tensor([[5, 9, 12, 7, 3, 4], [0, 0, 8, 11, 6, 2]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])
    return ForwardBatch(
        input_ids=ids,
        attention_mask=mask,
        gather=torch.tensor([[1, 5], [3, 5]]),
        query=torch.tensor([5, 5]),
        lengths=[6, 4],
        adapter=adapter,
    )


@pytest.fixture(scope="module")
def engines(written):
    return load(written, gated=False), load(written, gated=True)


def test_engine_keeps_the_base_with_every_adapter_off(engines) -> None:
    plain, gated = engines
    assert gated.parameter_count() == plain.parameter_count()
    want, got = plain.forward(batch()), gated.forward(batch())
    assert torch.equal(got.query, want.query)
    assert torch.equal(got.gathered, want.gathered)


def test_engine_gates_rows(engines) -> None:
    plain, gated = engines
    base = plain.forward(batch()).query
    every = gated.forward(batch(AdapterGate("decision"))).query
    some = gated.forward(batch(AdapterGate("decision", (False, True)))).query
    assert not torch.equal(every[0], base[0]) and not torch.equal(every[1], base[1])
    assert torch.equal(some[0], base[0])
    assert torch.equal(some[1], every[1])
    other = gated.forward(batch(AdapterGate("decision_df"))).query
    assert not torch.equal(other, every)


def test_engine_refuses_an_unknown_adapter_and_packed_gates(engines) -> None:
    _plain, gated = engines
    with pytest.raises(ValueError, match="adapter"):
        gated.forward(batch(AdapterGate("missing")))
    packed = batch(AdapterGate("decision", (True, False)))
    packed.packed = True
    with pytest.raises(ValueError, match="adapter"):
        gated.forward(packed)
