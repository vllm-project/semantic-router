"""Compare native packed Muse execution against checkpoint-backed local ranks."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.engines.native.models.branch import PREFIX_BIDIR, Branches
from vllm_srun.engines.native.models.branch_lora import BranchLinear, Route
from vllm_srun.engines.native.models.muse_glimmer import MuseGlimmerBackbone
from vllm_srun.engines.native.parallel.adapters import BranchAdapter
from vllm_srun.engines.native.parallel.index import inspect_headers
from vllm_srun.engines.native.parallel.layout import compile_layout
from vllm_srun.engines.native.parallel.muse import build_muse, muse_layout
from vllm_srun.engines.native.parallel.weights import (
    allocate,
    load_into,
    verify_receipts,
)
from vllm_srun.registry.artifacts import sha256_file
from vllm_srun.testing.fixtures import save

from .tp_simulation import simulate

CPU = torch.device("cpu")
CONFIG = {
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "layer_rope_theta": [10000.0, 0],
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "sliding_window": 4,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "qk_scale_factor": 3.87,
    "attention_mode": PREFIX_BIDIR,
    "attention_bias": True,
}


def _checkpoint(tmp_path, routed):
    """Wrap the unsharded reference independently of the partition/loader code."""
    native = MuseGlimmerBackbone(dict(CONFIG))
    native.computed_buffers()
    route = Route()
    files = {}

    def store(name, tensors):
        path = tmp_path / f"{name}.safetensors"
        save(tensors, path)
        files[name] = (path, sha256_file(path))

    store("base", native.state_dict())
    paths = {}
    if routed:
        paths = {"a": {}, "b": {}}
        for name, layer in list(native.named_modules()):
            if not name.endswith((".q_proj", ".v_proj", ".o_proj", ".down_proj")):
                continue
            wrapped = BranchLinear(layer, route, int(name.split(".")[1]))
            for adapter, tensors in paths.items():
                a = torch.randn(3, layer.in_features) * 0.05
                b = torch.randn(layer.out_features, 3) * 0.05
                tensors[f"{name}.a"] = a
                tensors[f"{name}.b"] = b
                wrapped.add(adapter, a, b, 2.0)
            parent, _, field = name.rpartition(".")
            setattr(native.get_submodule(parent), field, wrapped)
        for adapter, tensors in paths.items():
            store(adapter, tensors)
    index = inspect_headers(files)
    sources = {item.key: item for item in index.tensors if item.file == "base"}
    adapters = []
    for name in paths:
        tensors = {item.key: item for item in index.tensors if item.file == name}
        pairs = {
            key[:-2]: (a, tensors[key[:-2] + ".b"])
            for key, a in tensors.items()
            if key.endswith(".a")
        }
        adapters.append(BranchAdapter(name, 3, 6.0, pairs))
    return native.eval(), route, index, sources, adapters


def _trace(model, route):
    """Record both sides of the residual boundaries on both passes."""
    trace = {}
    hooks = []

    def observe(name, module, read):
        def record(_module, args, result):
            trace.setdefault(name, []).append(read(args, result).clone())

        hooks.append(module.register_forward_hook(record))

    for i, layer in enumerate(model.layers):
        observe(f"{i}.attention", layer.self_attn.o_proj, lambda _, y: y)
        observe(
            f"{i}.residual", layer.pre_feedforward_layernorm, lambda args, _: args[0]
        )
        observe(f"{i}.down", layer.mlp.down_proj, lambda _, y: y)
        observe(f"{i}.layer", layer, lambda _, y: y.x)
    context = model.new_context(5, 0, torch.float32)
    packed = Branches([5], [2, 3], [0, 0], PREFIX_BIDIR, CPU)
    positions = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 5, 6, 7]])
    rows = {"b": torch.arange(7, 10), "a": torch.arange(5, 7)}
    # From layer 1, the first adapter also acts on the shared state.
    with route.on(rows, 10, {"a": (torch.arange(7), 1)}):
        selected = model.forward_branches(
            model.embed(torch.arange(10)[None]),
            positions,
            packed,
            rows=torch.tensor([9, 6, 9]),
            keep=[context],
        )
    # Reuse the local cache with no active adapters.
    follow = Branches([], [2], [0], PREFIX_BIDIR, CPU, contexts=[5])
    resumed = model.forward_branches(
        model.embed(torch.tensor([[12, 13]])),
        torch.tensor([[5, 6]]),
        follow,
        contexts=[context],
    )
    for hook in hooks:
        hook.remove()
    trace["reads"] = [selected, resumed]
    return trace, context


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("last_rank_reads", [False, True])
@torch.no_grad()
def test_muse_matches_native_layer_by_layer(tmp_path, size, routed, last_rank_reads):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        native, route, index, sources, adapters = _checkpoint(tmp_path, routed)
    layout = muse_layout(CONFIG, sources, adapters)
    owner = size - 1 if last_rank_reads else 0
    plan = compile_layout(layout, index, size, output_rank=owner)
    expected, context = _trace(native, route)
    base_calls = [
        f"layers.{i}.{projection}"
        for i in range(2)
        for projection in ("self_attn.o_proj", "mlp.down_proj")
    ]
    calls = []
    for tag in base_calls:
        calls.append(tag)
        if routed:
            calls.extend([f"{tag}.lora.a", f"{tag}.lora.b"])

    @torch.no_grad()
    def run(group):
        local = plan.for_rank(group.rank)
        targets = allocate(local, CPU)
        receipt = load_into(targets, index, local)
        routing = Route()
        model = build_muse(CONFIG, local, targets, group, routing)
        assert model.head_dim == 16
        assert model.config["intermediate_size"] == 96 // size
        storage = {p.data_ptr() for p in model.parameters()}
        for binding in local.branches:
            a, b, _ = model.get_submodule(binding.projection).factors[binding.adapter]
            storage.update([a.data_ptr(), b.data_ptr()])
        assert storage == {t.data_ptr() for t in targets.values()}
        actual, cache = _trace(model, routing)
        assert group.calls == calls + base_calls
        assert actual.keys() == expected.keys()
        for name, values in actual.items():
            torch.testing.assert_close(
                values,
                expected[name],
                atol=1e-5,
                rtol=1e-5,
                msg=lambda error, key=name: f"{key}: {error}",
            )
        for shard, full in ((cache.keys, context.keys), (cache.values, context.values)):
            torch.testing.assert_close(
                shard, full.chunk(2, dim=2)[group.rank * 2 // size]
            )
        return receipt, actual["reads"] if group.rank == local.output_rank else None

    results = simulate(size, run)
    verify_receipts(plan, [receipt for receipt, _ in results])
    assert [i for i, (_, reads) in enumerate(results) if reads is not None] == [owner]
    torch.testing.assert_close(
        results[owner][1], expected["reads"], atol=1e-5, rtol=1e-5
    )
    assert "head_dim" not in CONFIG


def test_muse_rejects_configuration_and_adapter_drift(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        _, _, index, sources, adapters = _checkpoint(tmp_path, True)
    with pytest.raises(ValueError, match="unique"):
        muse_layout(CONFIG, sources, adapters * 2)
    layout = muse_layout(CONFIG, sources, adapters)
    plan = compile_layout(layout, index, 2)
    changed = [replace(a, alpha=3.0) for a in adapters]
    assert (
        plan.digest
        != compile_layout(muse_layout(CONFIG, sources, changed), index, 2).digest
    )

    def run(group):
        local = plan.for_rank(group.rank)
        targets = allocate(local, CPU)
        load_into(targets, index, local)
        with pytest.raises(ValueError, match="route"):
            build_muse(CONFIG, local, targets, group)
        with pytest.raises(ValueError, match="wrong TP group"):
            build_muse(CONFIG, plan.for_rank(1 - group.rank), targets, group, Route())
        with pytest.raises(ValueError, match="parameter set"):
            build_muse(
                dict(CONFIG, attention_bias=False), local, targets, group, Route()
            )
        branch = local.branches[0]
        # The factors still multiply, but no longer have the planned LoRA rank.
        narrowed = {
            **targets,
            branch.a: targets[branch.a][:-1].clone(),
            branch.b: targets[branch.b][:, :-1].contiguous(),
        }
        with pytest.raises(ValueError, match="destination storage"):
            build_muse(CONFIG, local, narrowed, group, Route())
        other = next(
            b
            for b in local.branches
            if b.projection == branch.projection and b.adapter != branch.adapter
        )
        aliased = {**targets, branch.b: targets[other.b]}
        with pytest.raises(ValueError, match="overlapping"):
            build_muse(CONFIG, local, aliased, group, Route())
        del targets[branch.b]
        with pytest.raises(ValueError, match="branch factors"):
            build_muse(CONFIG, local, targets, group, Route())

    simulate(2, run)
