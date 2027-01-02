"""A second attention layout exercises the same rank bindings as Muse."""

import pytest
import torch
from vllm_srun.accel.kernels import reference_kernels
from vllm_srun.engines.native.models.qwen3_5 import GatedAttention, Qwen3_5Rotary
from vllm_srun.engines.native.parallel.index import inspect_headers
from vllm_srun.engines.native.parallel.layout import compile_layout
from vllm_srun.engines.native.parallel.qwen3_5 import attention_layout, build_attention
from vllm_srun.engines.native.parallel.weights import (
    allocate,
    load_into,
    verify_receipts,
)
from vllm_srun.registry.artifacts import sha256_file
from vllm_srun.testing.fixtures import qwen3_5_config, save

from .tp_simulation import simulate


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("explicit_dim", [True, False])
@torch.no_grad()
def test_gated_attention_matches_native(tmp_path, size, explicit_dim):
    config = qwen3_5_config(64, attention_bias=explicit_dim)
    if not explicit_dim:
        del config["head_dim"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        native = GatedAttention(config).eval()
        native.q_norm.weight.normal_(std=0.05)
        native.k_norm.weight.normal_(std=0.05)
        hidden = torch.randn(2, 6, config["hidden_size"])
    path = tmp_path / "attention.safetensors"
    save(native.state_dict(), path)
    index = inspect_headers({"attention": (path, sha256_file(path))})
    layout = attention_layout(config, {t.key: t for t in index.tensors})
    plan = compile_layout(layout, index, size)

    # A nontrivial mask forces the explicit grouped-KV path. The last token
    # then attends to the cached prefix, including its rotary positions.
    x, token = hidden[:, :-1], hidden[:, -1:]
    cos, sin = Qwen3_5Rotary(config).forward_range(hidden, 2, 6)
    prefix = cos[:, :-1], sin[:, :-1]
    last = cos[:, -1:], sin[:, -1:]
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    mask[3:, 1] = False
    kernels = reference_kernels("cpu")
    expected = native(x, prefix, mask, kernels)
    _, past = native.forward_cached(x, prefix, mask, kernels, None)
    decoded, _ = native.forward_cached(token, last, None, kernels, past)
    packed = native.q_proj(x).unflatten(-1, (4, 2, native.head_dim))

    @torch.no_grad()
    def run(group):
        rank = group.rank
        local = plan.for_rank(rank)
        targets = allocate(local, torch.device("cpu"))
        receipt = load_into(targets, index, local)
        layer = build_attention(config, local, targets, group)
        assert layer.head_dim == (32 if explicit_dim else 16)
        assert layer.groups == 4 // size
        assert {p.data_ptr() for p in layer.parameters()} == {
            t.data_ptr() for t in targets.values()
        }
        # Split the reference by whole [query, gate] pairs, never by halves.
        torch.testing.assert_close(
            layer.q_proj(x), packed.chunk(size, dim=2)[rank].flatten(2)
        )
        backend = reference_kernels("cpu")
        torch.testing.assert_close(layer(x, prefix, mask, backend), expected)
        out, cached = layer.forward_cached(x, prefix, mask, backend, None)
        torch.testing.assert_close(out, expected)
        for shard, full in zip(cached, past, strict=True):
            torch.testing.assert_close(shard, full.chunk(2, dim=1)[rank * 2 // size])
        result, _ = layer.forward_cached(token, last, None, backend, cached)
        torch.testing.assert_close(result, decoded)
        assert group.calls == ["o_proj"] * 3
        return receipt

    verify_receipts(plan, simulate(size, run))
    assert config["num_attention_heads"] == 4
    assert config["num_key_value_heads"] == 2
    assert ("head_dim" in config) == explicit_dim
