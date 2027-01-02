"""The vLLM plugin for MOBIUS-1 Flash, without vLLM: what it adopts, how its stack loops, and what it asks and answers.

Against vLLM itself: ``docs/records/rocm-mobius-1-flash-vllm.md``.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm_srun import vllm_plugin
from vllm_srun.families.mobius.qwen_prompt import QwenPromptEncoder
from vllm_srun.recurrence import Recurrence
from vllm_srun.testing.mobius import write_qwen_fixture
from vllm_srun.vllm_plugin.passes import fill_readout, run_layers, share_weights

FLASH = {
    "blocks": [[4, 8], [8, 12], [12, 16]],
    "steps": [0.5, 0.5],
    "scope": "all",
}
DECISION = {
    "format_id": "d4-code-readout-v1",
    "layout": "mobius-qwen/1",
    "mode": "prefix_bidir",
    "header": "light",
    "readout_dtype": "float32",
    "logit_transform": {"multiplier": 1.0, "softcap": None},
    "recurrence": FLASH,
}


def config(layers: int = 32) -> SimpleNamespace:
    kinds = ["linear_attention"] * 3 + ["full_attention"]
    text = SimpleNamespace(
        num_hidden_layers=layers, layer_types=(kinds * layers)[:layers]
    )
    return SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        name_or_path="package",
        text_config=text,
    )


def test_a_block_that_runs_twice_stands_in_the_stack_twice():
    sources, passes = vllm_plugin.layer_plan(Recurrence.read(FLASH, 32), 32)
    middle = [*range(4, 8)] * 2 + [*range(8, 12)] * 2 + [*range(12, 16)] * 2
    assert sources == [*range(4), *middle, *range(16, 32)]
    assert passes == [(start, start + 4, 0.5) for start in range(4, 28, 4)]
    assert vllm_plugin.layer_plan(None, 3) == ([0, 1, 2], [])
    alone = Recurrence.read({**FLASH, "scope": "questions"}, 32)
    with pytest.raises(ValueError, match="questions alone"):
        vllm_plugin.layer_plan(alone, 32)


def test_a_package_is_adopted_once_with_its_looped_layers():
    adopted = config()
    vllm_plugin.adopt(adopted, DECISION)
    vllm_plugin.adopt(adopted, DECISION)
    text = adopted.text_config
    assert adopted.architectures == ["MobiusFlashForDecision"]
    assert text.num_hidden_layers == len(text.layer_types) == 44
    assert [text.layer_types[i] for i in (7, 11, 15, 43)] == ["full_attention"] * 4
    assert text.layer_types.count("full_attention") == 11


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format_id": "d4-code-readout-v2"}, "format_id"),
        ({"layout": "mobius-qwen/2"}, "layout"),
        ({"mode": "causal"}, "mode"),
        ({"logit_transform": {"multiplier": 0.5, "softcap": None}}, "scale"),
        ({"final_logit_softcap": 30.0}, "cap"),
        ({"recurrence": {**FLASH, "blocks": [[4, 40]]}}, "within 32 layers"),
    ],
)
def test_a_package_the_plugin_cannot_run_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        vllm_plugin.adopt(config(), {**DECISION, **change})


class Layer(nn.Module):
    """A decoder layer in vLLM's form: it takes and returns the stream as (update, residual)."""

    def __init__(self, seed: int):
        super().__init__()
        self.mix = nn.Linear(16, 16, bias=False)
        torch.manual_seed(seed)
        nn.init.normal_(self.mix.weight, std=0.2)
        self.cache = object()

    def update(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mix(x))

    def forward(self, positions, hidden_states, residual):
        stream = hidden_states if residual is None else residual + hidden_states
        return self.update(stream), stream


def norm(hidden, residual=None):
    stream = hidden if residual is None else residual + hidden
    return 2 * stream if residual is None else (2 * stream, None)


@pytest.mark.parametrize("last", [6, 8])
@torch.inference_mode()
def test_each_pass_moves_the_stream_half_way(last):
    """``last`` 6 ends the stack in a pass, 8 has plain layers behind it."""
    layers = [Layer(seed) for seed in range(last)]
    x = torch.randn(5, 16)
    want = layers[1].update(y := x + layers[0].update(x)) + y
    for start in (2, 4):
        inside = want
        for layer in layers[start : start + 2]:
            inside = inside + layer.update(inside)
        want = want + 0.5 * (inside - want)
    for layer in layers[6:]:
        want = want + layer.update(want)
    got = run_layers(layers, norm, [(2, 4, 0.5), (4, 6, 0.5)], None, x)
    assert torch.allclose(got, 2 * want, atol=1e-6)


def test_a_repeated_layer_shares_weights_and_keeps_its_own_cache():
    first, again = Layer(1), Layer(2)
    for layer in (first, again):
        layer.bias = nn.Parameter(torch.zeros(1))
    share_weights(again, first)
    # One module, so a conversion after loading runs once and both layers see it.
    assert again.mix is first.mix and again.bias is first.bias
    assert again.cache is not first.cache
    assert len({id(p) for layer in (first, again) for p in layer.parameters()}) == 2


def test_a_readout_of_another_shape_is_refused(tmp_path):
    path = str(tmp_path / "readout.safetensors")
    readout = nn.Parameter(torch.zeros(5, 4))
    whole = torch.arange(20.0).reshape(5, 4)
    save_file({"readout": whole}, path)
    fill_readout(readout, path)
    assert torch.equal(readout, whole)
    # Each of these broadcasts to (5, 4).
    for shape in ((1, 4), (5, 1), (4,), (1, 1)):
        save_file({"readout": torch.ones(shape)}, path)
        with pytest.raises(ValueError, match=r"the readout is .*, not \(5, 4\)"):
            fill_readout(readout, path)
    assert torch.equal(readout, whole)


@pytest.fixture
def vllm(monkeypatch):
    """The parts of vLLM the plugin touches."""

    class ArchConfig:
        def __init__(self, hf_config, hf_text_config, revision=None):
            self.hf_config = hf_config

    class ReadStrategy:
        def __init__(self, context):
            self.context = context

    class SlotLMStrategy(ReadStrategy):
        @staticmethod
        def _question_read(result, groups, logprobs):
            weights = torch.tensor(logprobs).double().softmax(0).tolist()
            return SimpleNamespace(probs=weights, label_mass=0.3, argmax_is_label=False)

    decisions: dict[str, dict] = {}
    names = {
        "vllm": {
            "ModelRegistry": SimpleNamespace(
                register_model=lambda name, path: registered.update({name: path})
            )
        },
        "vllm.entrypoints.openai.decisions": {},
        "vllm.entrypoints.openai.decisions.strategies": {
            "READ_STRATEGIES": {},
            "ReadStrategy": ReadStrategy,
            "SlotLMStrategy": SlotLMStrategy,
            "StructuredDecisionError": ValueError,
            "PREFIX_LM_LEN": "prefix_len",
            "prefix_lm_salt": lambda prefix, salt: salt,
            "tokens_input": lambda tokens, cache_salt: tokens,
        },
        "vllm.sampling_params": {"SamplingParams": SimpleNamespace},
        "vllm.model_executor.models": {},
        "vllm.model_executor.models.config": {
            "MODELS_CONFIG_MAP": {},
            "Qwen3_5ForSlotDecisionConfig": type("Slots", (), {}),
        },
        "vllm.transformers_utils": {},
        "vllm.transformers_utils.model_arch_config_convertor": {
            "Qwen3_5ModelArchConfigConvertor": ArchConfig,
            "MODEL_ARCH_CONFIG_CONVERTORS": {"qwen3_5": ArchConfig},
        },
        "vllm.transformers_utils.repo_utils": {
            "file_or_path_exists": lambda path, name, revision: path in decisions,
            "get_hf_file_to_dict": lambda name, path, revision: decisions[path],
        },
    }
    registered: dict[str, str] = {}
    for name, members in names.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, leaf = name.rpartition(".")
        if parent in names:
            setattr(sys.modules[parent], leaf, module)
    monkeypatch.delitem(sys.modules, "vllm_srun.vllm_plugin.strategy", raising=False)
    yield SimpleNamespace(modules=sys.modules, decisions=decisions, models=registered)
    sys.modules.pop("vllm_srun.vllm_plugin.strategy", None)


def test_only_a_mobius_package_gets_the_plugin_s_model(vllm):
    vllm_plugin.register()
    vllm_plugin.register()
    name = "vllm.transformers_utils.model_arch_config_convertor"
    make = vllm.modules[name].MODEL_ARCH_CONFIG_CONVERTORS["qwen3_5"]
    plain = make(config(), None).hf_config
    assert plain.architectures == ["Qwen3_5ForConditionalGeneration"]
    vllm.decisions["package"] = {"format_version": 1}
    other = make(config(), None).hf_config
    assert other.architectures == ["Qwen3_5ForConditionalGeneration"]
    vllm.decisions["package"] = DECISION
    ours = make(config(), None).hf_config
    assert ours.architectures == [*vllm.models] == ["MobiusFlashForDecision"]
    checks = vllm.modules["vllm.model_executor.models.config"].MODELS_CONFIG_MAP
    media = SimpleNamespace(language_model_only=False)
    model_config = SimpleNamespace(multimodal_config=media)
    checks["MobiusFlashForDecision"].verify_and_update_model_config(model_config)
    assert media.language_model_only
    vllm.decisions["package"] = {**DECISION, "format_id": "d4-code-readout-v2"}
    with pytest.raises(ValueError, match="d4-code-readout-v2"):
        make(config(), None)


def test_an_older_vllm_loads_without_the_plugin(vllm, caplog):
    del vllm.modules["vllm.model_executor.models.config"].Qwen3_5ForSlotDecisionConfig
    vllm_plugin.register()
    assert not vllm.models and "needs vLLM 0.36" in caplog.text


def question(kind, options, instructions="Which one?", raw=None):
    return SimpleNamespace(
        id="q",
        type=SimpleNamespace(name=kind),
        instructions=instructions,
        options=[
            SimpleNamespace(name=name, description=text, text=name)
            for name, text in options
        ],
        raw=raw,
    )


def strategy_of(root, max_model_len=512):
    module = importlib.import_module("vllm_srun.vllm_plugin.strategy")
    decision = json.loads((root / "decision_config.json").read_text())
    model = SimpleNamespace(
        hf_config=SimpleNamespace(mobius_decision=decision),
        max_model_len=max_model_len,
        model=str(root),
        tokenizer=None,
        tokenizer_revision=None,
    )
    context = SimpleNamespace(engine_client=SimpleNamespace(model_config=model))
    return module, module.MobiusStrategy(context), decision


def test_the_prompt_and_the_answers_are_the_runtime_s(vllm, tmp_path):
    root = write_qwen_fixture(tmp_path / "flash")
    module, strategy, decision = strategy_of(root, 4096)
    asked = [
        module.asked(question("choice", [("a", None), ("b", "The second")])),
        module.asked(question("noul", [("yes", "Fits"), ("no", None)])),
        module.asked(question("score", [("low", None), ("high", None)])),
    ]
    encoder = QwenPromptEncoder(root, decision["codes"])
    rows = encoder.rows("Some text", asked, encoder.listed(asked))
    assert strategy.prompts("Some text", asked) == (list(rows.state), rows.blocks)
    # Past what the package lists, no question is listed.
    many = asked * (strategy.listed.most // len(asked) + 1)
    bare = encoder.rows("Some text", many, [])
    assert strategy.prompts("Some text", many) == (list(bare.state), bare.blocks)
    # The layout lists no before yes, and vLLM answers yes first.
    strategy.temperatures = {"noul": 2.0, "choice": {"2": 1.0}}
    read = SimpleNamespace(result=None, logprobs=[0.0, 4.0])
    yes = torch.tensor([0.0, 4.0]).div(2).softmax(0)[1].item()
    assert strategy.answer("noul", 2, read).probs == pytest.approx([yes, 1 - yes])
    choice = strategy.answer("choice", 2, read)
    assert choice.probs[1] > yes
    assert choice.label_mass == 1.0 and choice.argmax_is_label
    with pytest.raises(ValueError, match="does not answer 'box'"):
        module.asked(question("box", []))


def test_a_list_that_makes_a_request_too_long_is_left_out(vllm, tmp_path):
    root = write_qwen_fixture(tmp_path / "flash")
    questions = [question("noul", [("yes", None), ("no", None)])] * 4
    module, _, decision = strategy_of(root)
    asked = [module.asked(one) for one in questions]
    encoder = QwenPromptEncoder(root, decision["codes"])
    listed = encoder.rows("Some text", asked, encoder.listed(asked))
    bare = encoder.rows("Some text", asked, [])
    # Every prompt with the list, and without it, and the token its read samples.
    long, short = (
        len(rows.state) + max(map(len, rows.blocks)) + 1 for rows in (listed, bare)
    )
    assert short < long

    def prompts(max_model_len):
        _, strategy, _ = strategy_of(root, max_model_len)
        sent = []

        async def warm(*_, **__): ...

        async def reads(client, inputs, params, request_id, **_):
            sent.extend(inputs)
            read = SimpleNamespace(result=None, logprobs=[0.0, 1.0])
            return [read] * len(inputs)

        strategy._warm_shared_prefix = warm
        module.strategies.next_token_label_reads = reads
        answers = asyncio.run(
            strategy.read(
                questions,
                None,
                "Some text",
                request_id="r",
                chat_template_kwargs=None,
                lora_request=None,
                priority=0,
            )
        )
        assert len(answers) == len(questions)
        return sent

    assert prompts(long) == [[*listed.state, *block] for block in listed.blocks]
    for limit in (long - 1, short):
        assert prompts(limit) == [[*bare.state, *block] for block in bare.blocks]
    with pytest.raises(ValueError, match=f"exceeds max_model_len={short - 1}"):
        prompts(short - 1)
