"""Full-width KV math with rank-local attention, adapters and cache storage."""

import pytest
import torch
from vllm_srun.engines.native.parallel.devices import RankDevice
from vllm_srun.engines.native.parallel.layout import compile_layout
from vllm_srun.engines.native.parallel.muse import load_muse, muse_layout
from vllm_srun.engines.native.parallel.muse_checkpoint import plan_muse
from vllm_srun.engines.native.parallel.muse_forward import MuseForward
from vllm_srun.engines.native.parallel.muse_memory import MuseWorkspace
from vllm_srun.engines.native.parallel.muse_staging import MuseShard
from vllm_srun.engines.native.parallel.weights import verify_receipts
from vllm_srun.families.mobius import tp_weights
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.plugins.base import PackageRef
from vllm_srun.testing.mobius import write_extensions, write_fixture

from .test_tp_muse import CONFIG, CPU, _checkpoint, _trace
from .tp_simulation import simulate


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("gather", [False, True])
@torch.no_grad()
def test_full_kv_matches_native_and_caches_only_local_heads(tmp_path, size, gather):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        native, route, index, sources, adapters = _checkpoint(tmp_path, True)
    layout = muse_layout(CONFIG, sources, adapters, full_kv=True, gather_rows=gather)
    plan = compile_layout(layout, index, size, output_rank=size - 1)
    expected, context = _trace(native, route)
    x = torch.arange(64, dtype=torch.float32).view(1, 64) / 64
    rows = {"a": torch.tensor([0])}
    reference = native.layers[0].self_attn.v_proj
    with torch.autocast("cpu", dtype=torch.bfloat16):
        base = reference.base(x)
    # The base uses BF16 while both products of the adapter stay in FP32.
    with route.on(rows, 1):
        projected = reference.adapt(x, base)

    @torch.no_grad()
    def run(group):
        rank = plan.for_rank(group.rank)
        workspace = MuseWorkspace.from_plan(CONFIG, rank)
        assert workspace.gather_width == (96 if gather else 0)
        assert workspace.kv_projection_width == 32
        loaded = load_muse(CONFIG, index, rank, CPU, group)
        # The tiny GQA fixture has two KV heads. TP4 assigns each to two ranks.
        head = group.rank * 2 // size
        with torch.autocast("cpu", dtype=torch.bfloat16), loaded.route.on(rows, 1):
            local = loaded.model.layers[0].self_attn.v_proj(x)
        assert torch.equal(local, projected.chunk(2, dim=-1)[head])
        assert local.untyped_storage().nbytes() == local.numel() * local.element_size()
        actual, cache = _trace(loaded.model, loaded.route)
        if gather:
            assert group.calls[:2] == [
                "layers.0.self_attn.o_proj.input",
                "layers.0.self_attn.o_proj.output",
            ]
        else:
            assert group.calls[0] == "layers.0.self_attn.o_proj"
        assert actual.keys() == expected.keys()
        for name, values in actual.items():
            torch.testing.assert_close(values, expected[name], atol=1e-5, rtol=1e-5)
        for shard, full in ((cache.keys, context.keys), (cache.values, context.values)):
            torch.testing.assert_close(shard, full.chunk(2, dim=2)[head])
        return loaded.receipt

    verify_receipts(plan, simulate(size, run))


@pytest.fixture
def package(tmp_path):
    root = write_extensions(
        write_fixture(tmp_path / "model"),
        kinds=("extract", "verify", "span", "relation"),
        fork=2,
    )
    return tp_weights.describe(MobiusFamily().verify(PackageRef(root)))


def test_full_kv_accounts_for_bf16_base_and_fp32_lora(package):
    sharded = plan_muse(package, 4, 1).plan
    full = plan_muse(package, 4, 1, full_kv=True).plan
    assert sharded.digest != full.digest
    # One extra head per K and V on each rank. Only B grows, A was replicated.
    config = package.config
    row_bytes = config["hidden_size"] * 2 + sum(a.rank for a in package.adapters) * 4
    extra = config["num_hidden_layers"] * 2 * config["head_dim"] * row_bytes
    for narrow, wide in zip(sharded.ranks, full.ranks, strict=True):
        assert wide.heads == narrow.heads
        assert wide.budget().resident_bytes == narrow.budget().resident_bytes + extra


def test_bf16_full_kv_still_reduces_row_and_adapter_in_fp32(package):
    # Exercise the device layout even on CPU-only CI. Both ranks contribute
    # to the base product, but only the selected input receives a LoRA delta.
    checkpoint = plan_muse(package, 2, 1, full_kv=True)
    path = "layers.0.mlp.down_proj"

    @torch.no_grad()
    def run(group):
        rank = checkpoint.plan.for_rank(group.rank)
        loaded = load_muse(package.config, checkpoint.index, rank, CPU, group)
        device = RankDevice(CPU, group, lambda: 1 << 30)
        shard = MuseShard(rank, device, loaded.model, loaded.route, loaded.outputs)
        engine = MuseForward(shard, 1 << 30, 0)
        layer = loaded.model.get_submodule(path)
        assert engine.dtype == torch.bfloat16 and layer.base.fp32_sum
        name = next(iter(layer.factors))
        a, b, scale = layer.factors[name]
        weight = layer.base.weight
        x = weight.new_zeros(2, weight.shape[1])
        x[:, 0] = 1
        with loaded.route.on({name: torch.tensor([1])}, 2):
            y = layer(x)
        assert group.calls == [path, f"{path}.lora.{name}"]
        return y, weight[:, 0].float(), a[:, 0], b, scale

    left, right = simulate(2, run)
    base = (left[1] + right[1]).bfloat16()
    delta = (left[3] @ (left[2] + right[2]) * left[4]).bfloat16()
    for result in (left, right):
        assert torch.equal(result[0], torch.stack([base, base + delta]))
