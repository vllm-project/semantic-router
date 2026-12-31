"""Recurrent depth (``models/recurrence.py``): looped layers of the Qwen3.5 backbone, state-once.

A branched forward must compute what each question computes alone as a row,
with states and questions looped or questions only, in the dynamic layout and
in the static one. A small random FP32 backbone on the CPU: the two paths
differ only by the order of FP32 sums, and the scopes differ from each other
and from the plain model by far more than that.
"""

from __future__ import annotations

import pytest
import torch
from vllm_srun.accel.kernels import reference_kernels
from vllm_srun.engines.native import models
from vllm_srun.engines.native.models.branch import (
    PREFIX_BIDIR,
    Branches,
    StaticBranches,
    pack_layout,
    static_layout,
)
from vllm_srun.engines.native.models.branch_lora import Route
from vllm_srun.engines.native.models.recurrence import damped
from vllm_srun.recurrence import Recurrence

BLOCKS = [[1, 4], [4, 6]]
LOOPS = {
    "plain": None,
    "all": {"blocks": BLOCKS, "steps": [0.5, 0.5], "scope": "all"},
    "questions": {"blocks": BLOCKS, "steps": [0.5, 0.5], "scope": "questions"},
    "all-three": {"blocks": [[2, 5]], "steps": [1.0, 0.5, 0.25], "scope": "all"},
    "questions-last": {
        "blocks": [[0, 1], [6, 8]],
        "steps": [1.0, 0.5, 0.5],
        "scope": "questions",
    },
}
# States of one to seventy tokens (one shorter than the convolution's window), blocks of one to seventy.
STATES = [70, 2, 9]
BLOCKS_OF = [[5, 70, 1], [3], [66, 4]]
# FP32 rounding moves these random weights' hidden states by about 1e-4; the loops differ from each other by
# more than 1, and so does a question that starts from zeros instead of from its state.
TOLERANCE = 1e-3
DIFFERENT = 0.5


def config(loop) -> dict:
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 48,
        "intermediate_size": 96,
        "num_hidden_layers": 8,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": 200,
        "hidden_act": "silu",
        "attention_bias": False,
        "rope_parameters": {
            "rope_theta": 10000,
            "rope_type": "default",
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        "attention_mode": PREFIX_BIDIR,
        "recurrence": loop,
    }


def build(loop):
    torch.manual_seed(5)
    backbone = models.build("qwen3_5_text", config(loop))
    with torch.no_grad():
        for name, parameter in backbone.named_parameters():
            noise = torch.randn(parameter.shape)
            if name.endswith("A_log"):
                parameter.copy_(torch.log(torch.rand(parameter.shape) * 15 + 1))
            elif "norm" in name or name.endswith("dt_bias"):
                parameter.copy_(
                    0.1 * noise + float(name.endswith("linear_attn.norm.weight"))
                )
            else:
                parameter.copy_(noise * (1.0 if "embed" in name else 0.2))
    backbone.kernels = reference_kernels("cpu")
    return backbone.eval()


@pytest.fixture(scope="module")
def backbones():
    return {name: build(loop) for name, loop in LOOPS.items()}


@pytest.fixture(scope="module")
def tokens():
    generator = torch.Generator().manual_seed(3)

    def draw(length: int) -> list[int]:
        return torch.randint(0, 200, (length,), generator=generator).tolist()

    states = [draw(n) for n in STATES]
    blocks, owners = [], []
    for owner, lengths in enumerate(BLOCKS_OF):
        blocks += [draw(n) for n in lengths]
        owners += [owner] * len(lengths)
    return states, blocks, owners


def rows_alone(backbone, tokens) -> torch.Tensor:
    """Every question alone as its row: the hidden state of its last token."""
    states, blocks, owners = tokens
    out = []
    with torch.inference_mode():
        for owner, block in zip(owners, blocks, strict=True):
            ids = torch.tensor([states[owner] + block])
            place = torch.arange(ids.shape[1])[None, None].expand(3, 1, -1)
            out.append(
                backbone.forward_rows(
                    backbone.embed(ids),
                    torch.ones_like(ids),
                    [len(states[owner])],
                    place,
                    False,
                )[0, -1]
            )
    return torch.stack(out)


def branched(backbone, tokens) -> tuple[torch.Tensor, torch.Tensor]:
    """The blocks' last hidden states of one packed forward, and every state row's."""
    states, blocks, owners = tokens
    layout = Branches(
        [len(s) for s in states],
        [len(b) for b in blocks],
        owners,
        PREFIX_BIDIR,
        torch.device("cpu"),
    )
    ids = torch.tensor([[t for part in (*states, *blocks) for t in part]])
    place = [torch.arange(len(s)) for s in states]
    place += [
        len(states[o]) + torch.arange(len(b))
        for o, b in zip(owners, blocks, strict=True)
    ]
    with torch.inference_mode():
        hidden = backbone.forward_branches(
            backbone.embed(ids), torch.cat(place).expand(3, -1), layout
        )[0]
    return hidden[layout.last], hidden[: layout.state_tokens]


def gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


@pytest.mark.parametrize("name", LOOPS)
def test_a_looped_branch_equals_its_row(backbones, tokens, name):
    assert (
        gap(branched(backbones[name], tokens)[0], rows_alone(backbones[name], tokens))
        < TOLERANCE
    )


@pytest.mark.parametrize("exact", [False, True], ids=["bucket", "exact"])
@pytest.mark.parametrize("name", LOOPS)
def test_a_static_layout_loops_as_the_dynamic_one(backbones, tokens, name, exact):
    backbone = backbones[name]
    states, blocks, owners = tokens
    questions = backbone.recurrence is not None and backbone.recurrence.questions_only
    shape, values = static_layout(
        states,
        blocks,
        owners,
        4,
        exact=exact,
        merged=not questions,
        questions=questions,
    )
    view = StaticBranches(shape, PREFIX_BIDIR, *pack_layout(shape, values), values)
    with torch.inference_mode():
        hidden = backbone.forward_branches(
            backbone.embed(view.ids[None]),
            view.positions.expand(3, -1),
            view,
            view.last,
        )[0, : len(blocks)]
    assert gap(hidden, branched(backbone, tokens)[0]) < TOLERANCE


def test_the_loops_are_different_models(backbones, tokens):
    answers = [branched(backbone, tokens)[0] for backbone in backbones.values()]
    for i, left in enumerate(answers):
        for right in answers[i + 1 :]:
            assert gap(left, right) > DIFFERENT


def test_a_question_only_loop_leaves_the_state_as_the_plain_model_has_it(
    backbones, tokens
):
    plain = branched(backbones["plain"], tokens)[1]
    assert torch.equal(branched(backbones["questions"], tokens)[1], plain)
    assert gap(branched(backbones["all"], tokens)[1], plain) > DIFFERENT


@pytest.mark.parametrize("scope", ["all", "questions"])
def test_one_full_step_is_the_plain_model(backbones, tokens, scope):
    once = build({"blocks": BLOCKS, "steps": [1.0], "scope": scope})
    assert torch.equal(
        branched(once, tokens)[0], branched(backbones["plain"], tokens)[0]
    )


@pytest.mark.parametrize("name", ["all", "questions"])
def test_a_question_answers_the_same_whatever_else_is_asked(backbones, tokens, name):
    states, blocks, _ = tokens
    alone = branched(backbones[name], ([states[0]], [blocks[1]], [0]))[0][0]
    assert gap(branched(backbones[name], tokens)[0][1], alone) < TOLERANCE


def test_padded_rows_loop_as_each_row_alone(backbones, tokens):
    states, blocks, owners = tokens
    for name in ("all", "questions"):
        backbone = backbones[name]
        rows = [states[o] + b for o, b in zip(owners, blocks, strict=True)]
        width = max(map(len, rows))
        ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])
        place = (mask.cumsum(1) - 1).clamp(min=0)[None].expand(3, -1, -1)
        with torch.inference_mode():
            hidden = backbone.forward_rows(
                backbone.embed(ids), mask, [len(states[o]) for o in owners], place, True
            )[:, -1]
        assert gap(hidden, rows_alone(backbone, tokens)) < TOLERANCE


def test_question_passes_route_an_adapter_to_the_block_rows():
    route = Route()
    rows = {"a": torch.tensor([10, 11]), "b": torch.tensor([14])}
    with route.on(rows, 16, {"a": (torch.tensor([10, 11, 0, 1]), 3)}):
        assert route.at("a", 5).tolist() == [10, 11, 0, 1]
        with route.after(10):
            assert route.total == 6
            assert route.at("a", 5).tolist() == [0, 1]
            assert route.at("b", 5).tolist() == [4]
        assert route.total == 16 and route.at("a", 5).tolist() == [10, 11, 0, 1]


@pytest.mark.parametrize("fork", [None, 5], ids=["blocks", "forked"])
@pytest.mark.parametrize("name", LOOPS)
def test_an_adapter_acts_on_its_blocks_in_every_pass(tokens, tmp_path, name, fork):
    """A branch adapter routed to one block (and, forked, to its state from layer 5 up) gives that block what the
    whole row gives it under the same routes; every other block reads the backbone alone.
    """
    from safetensors.torch import save_file
    from vllm_srun.engines.native.models.branch_lora import attach_branch
    from vllm_srun.plugins.base import BranchAdapterSpec

    backbone = build(LOOPS[name])
    plain = branched(backbone, tokens)[0]
    generator = torch.Generator().manual_seed(9)
    factors = {}
    for module, layer in list(backbone.named_modules()):
        if isinstance(layer, torch.nn.Linear):
            factors[f"{module}.lora_a"] = 0.2 * torch.randn(
                2, layer.in_features, generator=generator
            )
            factors[f"{module}.lora_b"] = 0.2 * torch.randn(
                layer.out_features, 2, generator=generator
            )
    save_file(factors, str(tmp_path / "adapter.safetensors"))
    route = Route()
    spec = BranchAdapterSpec(tmp_path / "adapter.safetensors", 2, 2.0, prefix="")
    attach_branch(backbone, {"a": spec}, route, torch.device("cpu"))

    states, blocks, owners = tokens
    adapted = 4  # a block of the last state
    owner = owners[adapted]
    layout = Branches(
        [len(s) for s in states],
        [len(b) for b in blocks],
        owners,
        PREFIX_BIDIR,
        torch.device("cpu"),
    )
    base = layout.state_tokens
    own = torch.arange(
        base + layout.cu_blocks_host[adapted], base + layout.cu_blocks_host[adapted + 1]
    )
    state = torch.arange(layout.cu_states_host[owner], layout.cu_states_host[owner + 1])
    layout.question_pass = lambda: route.after(base)
    ids = torch.tensor([[t for part in (*states, *blocks) for t in part]])
    place = [torch.arange(len(s)) for s in states]
    place += [
        len(states[o]) + torch.arange(len(b))
        for o, b in zip(owners, blocks, strict=True)
    ]
    # A fork changes its state for every block that reads it, so only that state's blocks may differ from it.
    forks = {"a": (torch.cat([own, state]), fork)} if fork else {}
    with torch.inference_mode(), route.on({"a": own}, layout.total, forks):
        hidden = backbone.forward_branches(
            backbone.embed(ids), torch.cat(place).expand(3, -1), layout
        )[0, layout.last]

    row = torch.tensor([states[owner] + blocks[adapted]])
    length, split = row.shape[1], len(states[owner])
    mine = torch.arange(split, length)
    forks = {"a": (torch.arange(length), fork)} if fork else {}
    with torch.inference_mode(), route.on({"a": mine}, length, forks):
        want = backbone.forward_rows(
            backbone.embed(row),
            torch.ones_like(row),
            [split],
            torch.arange(length)[None, None].expand(3, 1, -1),
            False,
        )[0, -1]
    assert gap(hidden[adapted], want) < TOLERANCE
    assert gap(hidden[adapted], plain[adapted]) > 0.05
    others = [i for i, o in enumerate(owners) if o != owner]
    assert gap(hidden[others], plain[others]) < TOLERANCE


def test_the_step_is_taken_in_fp32():
    x = torch.tensor([1.0, 256.0, -3.0], dtype=torch.bfloat16)
    y = torch.tensor([1.0078125, 258.0, 5.0], dtype=torch.bfloat16)
    want = (x.double() + 0.5 * (y.double() - x.double())).to(torch.bfloat16)
    assert torch.equal(damped(x, y, 0.5), want)
    assert damped(x, y, 1.0) is y


@pytest.mark.parametrize(
    "value",
    [
        {"blocks": [[1, 4]], "steps": [0.5, 0.5]},
        {"blocks": [[1, 4], [3, 6]], "steps": [0.5], "scope": "all"},
        {"blocks": [[4, 9]], "steps": [0.5], "scope": "all"},
        {"blocks": [[4, 4]], "steps": [0.5], "scope": "all"},
        {"blocks": [[1, 4]], "steps": [], "scope": "all"},
        {"blocks": [[1, 4]], "steps": [0.0], "scope": "all"},
        {"blocks": [[1, 4]], "steps": [0.5], "scope": "states"},
    ],
)
def test_a_malformed_loop_is_refused(value):
    with pytest.raises(ValueError, match="recurrence"):
        Recurrence.read(value, 8)


def test_paths_without_a_loop_refuse_one(backbones):
    ids = torch.zeros((1, 4), dtype=torch.long)
    with pytest.raises(ValueError, match="state block"):
        backbones["questions"](ids, torch.ones_like(ids))
