"""A split backbone: its Qwen3.5 decoder layers in stages on several devices answer as on one device."""

from __future__ import annotations

import copy

import pytest
import torch
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.accel.kernels import reference_kernels
from vllm_srun.engines.native import fast, models
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.engines.native.models.common import ALL_KEYS
from vllm_srun.engines.native.models.forest import Forest, ForestShape
from vllm_srun.engines.native.models.packed import Packed
from vllm_srun.engines.native.models.qwen3_5 import to_device
from vllm_srun.engines.native.models.qwen3_5_decode import greedy, pad_batch
from vllm_srun.engines.native.models.tree import Tree
from vllm_srun.families.decision2.family import Decision2Family
from vllm_srun.families.decision3.family import Decision3Family
from vllm_srun.plugins.base import (
    BranchBatch,
    EngineOptions,
    ForwardBatch,
    ModelFamily,
    PackageRef,
)
from vllm_srun.split import Split
from vllm_srun.testing.decision3 import write_fixture
from vllm_srun.testing.fixtures import qwen3_5_config, random_backbone, write_package

CPU = torch.device("cpu")
META = torch.device("meta")
VOCAB = 384


def backbone(layers: int = 8, **overrides) -> torch.nn.Module:
    kinds = ["linear_attention"] * 3 + ["full_attention"]
    config = qwen3_5_config(
        VOCAB,
        num_hidden_layers=layers,
        layer_types=[kinds[i % 4] for i in range(layers)],
        **overrides,
    )
    module = models.build(config["model_type"], config)
    state = random_backbone("qwen3_5", config, 0)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.copy_(state[name].float())
    module.kernels = reference_kernels("cpu")
    return module.eval()


def answers(module: torch.nn.Module, device: torch.device) -> list[torch.Tensor]:
    """The final hidden states of padded, packed, forest and tree forwards."""
    generator = torch.Generator().manual_seed(1)

    def ids(*shape: int) -> torch.Tensor:
        return torch.randint(1, VOCAB, shape, generator=generator).to(device)

    mask = torch.ones(3, 12, dtype=torch.long)
    mask[0, :4] = 0
    mask[2, :7] = 0
    lengths = [5, 9, 3]
    prefix_mask = torch.ones(2, 6, dtype=torch.long)
    prefix_mask[1, :2] = 0
    block_mask = torch.ones(3, 4, dtype=torch.long)
    block_mask[1, 3:] = 0
    shape = ForestShape((0, 2), (4, 3, 4), (0, 1, 1))
    with torch.inference_mode():
        padded = module(ids(3, 12), mask.to(device))
        packed = module.forward_packed(ids(1, sum(lengths)), Packed(lengths, device))
        forest = module.forward_forest(
            ids(2, 6),
            prefix_mask.to(device),
            ids(3, 4),
            block_mask.to(device),
            torch.tensor([0, 1, 1], device=device),
            shape,
        )
        tree = module.forward_tree(ids(1, 12), Tree(4, [3, 5], 5, device, False))
    return [padded, packed, *forest, tree]


def test_a_split_backbone_answers_like_one_device():
    whole = backbone()
    split = copy.deepcopy(whole)
    split.kernels = whole.kernels
    split.split_across(Split((CPU, CPU), (0, 0, 0, 0, 1, 1, 1, 1)))
    for want, got in zip(answers(whole, CPU), answers(split, CPU), strict=True):
        assert torch.equal(want, got)


def test_stage_graphs_run_each_stage_like_one_device():
    whole = backbone()
    split = copy.deepcopy(whole)
    split.kernels = whole.kernels
    split.split_across(Split((CPU, CPU), (0, 0, 0, 1, 1, 1, 1, 1)))
    graphs = fast.StageGraphs(split, fast.causal_masks)
    assert [len(layers) for _, layers, _ in graphs.stages] == [3, 5]
    ids = torch.randint(1, VOCAB, (3, 12), generator=torch.Generator().manual_seed(1))
    for lengths in ([12, 9, 5], [12, 12, 12]):
        mask = torch.zeros_like(ids)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(whole(ids, mask), graphs(ids, mask, lengths))
    assert [stage["eager"] for stage in graphs.receipt()] == [2, 2]


def test_a_split_names_every_layer_in_order():
    module = backbone(layers=4)
    with pytest.raises(ValueError, match="places 3 layers; the backbone has 4"):
        module.split_across(Split((CPU, CPU), (0, 0, 1)))
    with pytest.raises(ValueError, match="in order"):
        module.split_across(Split((CPU, CPU), (0, 1, 0, 1)))


def test_masks_move_with_their_device_tensors():
    packed = Packed([2, 3], CPU)
    packed.gapped(torch.zeros(1, 5, 1), 4)
    moved = to_device(packed, CPU, META)
    assert moved is not packed and moved.is_packed
    assert moved.device == META and packed.device == CPU
    assert moved.cu_seqlens.is_meta and moved.positions.is_meta
    assert all(index.is_meta for index in moved._gaps.values())
    assert not packed.cu_seqlens.is_meta and moved.lengths == [2, 3]
    shape = ForestShape((0,), (2,), (0,))
    forest = Forest(torch.ones(1, 2), torch.ones(1, 2), torch.zeros(1), shape)
    moved_forest = to_device(forest, CPU, META)
    assert moved_forest.prefix_mask.is_meta and moved_forest.shape is shape
    assert to_device(ALL_KEYS, CPU, META) is ALL_KEYS
    assert to_device(None, CPU, META) is None
    cos, sin = to_device((torch.ones(2), torch.ones(2)), CPU, META)
    assert cos.is_meta and sin.is_meta


def load(root, options: EngineOptions, family: ModelFamily | None = None):
    family = family or Decision2Family()
    package = family.verify(PackageRef(root))
    accelerator = CPUAccelerator()
    return NativeEngine().load(
        family.describe(package), accelerator, accelerator.devices()[0], options
    )


def test_the_engine_runs_a_split_decision_model_like_one_device(tmp_path):
    root = write_package(tmp_path / "qwen3_5", backbone="qwen3_5", seed=2)
    whole = load(root, EngineOptions())
    split = load(root, EngineOptions(split=Split((CPU, CPU), (0, 0, 1, 1))))
    assert split.backbone.split == Split((CPU, CPU), (0, 0, 1, 1))
    ids = torch.randint(1, 100, (2, 9), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[1, :3] = 0
    batch = ForwardBatch(
        input_ids=ids,
        attention_mask=mask,
        gather=torch.tensor([[7, 8], [6, 8]]),
        query=torch.tensor([8, 8]),
        lengths=[9, 6],
    )
    want, got = whole.forward(batch), split.forward(batch)
    assert torch.equal(want.gathered, got.gathered)
    assert torch.equal(want.query, got.query)


def state_once_answers(model) -> list[torch.Tensor]:
    """A state-once model's branched blocks (last tokens, then readouts), its rows alone and greedy tokens."""
    generator = torch.Generator().manual_seed(5)

    def ids(length: int) -> list[int]:
        return torch.randint(1, 100, (length,), generator=generator).tolist()

    states, blocks, owners = [ids(9), ids(4)], [ids(5), ids(3), ids(6)], [0, 0, 1]
    rows = [states[owner] + block for owner, block in zip(owners, blocks, strict=True)]
    width = max(map(len, rows))
    input_ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for index, row in enumerate(rows):
        input_ids[index, width - len(row) :] = torch.tensor(row)
        mask[index, width - len(row) :] = 1
    alone = model.forward(
        ForwardBatch(
            input_ids=input_ids,
            attention_mask=mask,
            gather=torch.tensor([[width - 2, width - 1]] * len(rows)),
            query=torch.tensor([width - 1] * len(rows)),
            lengths=[len(row) for row in rows],
            states=[len(states[owner]) for owner in owners],
        )
    )
    branched = model.branch(BranchBatch(states, blocks, owners))
    read = model.branch(
        BranchBatch(states, blocks, owners, readouts=[(0, 2), (1,), (0, 3)])
    )
    backbone = model.backbone
    prompt, prompt_mask = pad_batch(rows, 0, model.device)
    with torch.inference_mode():
        tokens = greedy(
            backbone, backbone.embed_tokens.weight, prompt, prompt_mask, 4, None, 0
        )
    return [branched, read, alone.gathered, alone.query, torch.tensor(tokens)]


def test_a_split_state_once_model_answers_like_one_device(tmp_path):
    root = write_fixture(tmp_path / "turbo", "turbo", seed=31)
    whole = load(root, EngineOptions(), Decision3Family())
    layers = len(whole.backbone.layers)
    stages = tuple(int(index >= layers // 2) for index in range(layers))
    split = load(
        root, EngineOptions(split=Split((CPU, CPU), stages)), Decision3Family()
    )
    assert split.backbone.state_once
    for want, got in zip(
        state_once_answers(whole), state_once_answers(split), strict=True
    ):
        assert torch.equal(want, got)


def test_a_split_refuses_other_backbones_and_a_tower_device_it_does_not_run_on(
    tmp_path,
):
    root = write_package(tmp_path / "qwen3", backbone="qwen3", seed=1)
    with pytest.raises(ValueError, match=r"Qwen3\.5 decoder layers only, not 'qwen3'"):
        load(root, EngineOptions(split=Split((CPU, CPU), (0, 0, 1, 1))))
    root = write_package(tmp_path / "qwen3_5", backbone="qwen3_5", seed=2)
    with pytest.raises(ValueError, match="towers run on its device cpu, not meta"):
        load(root, EngineOptions(split=Split((META, CPU), (0, 0, 1, 1))))
