"""The vLLM plugin for MOBIUS-1 and Flash, without vLLM: what it adopts, how Flash loops, and what it asks and answers.

Against vLLM itself: ``test_gpu_vllm_plugin.py`` and the ``mobius-1*-vllm.md`` files of ``docs/records``.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from threading import get_ident
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from vllm_srun import vllm_plugin
from vllm_srun.families.mobius.bases import BASES
from vllm_srun.families.mobius.family import fits
from vllm_srun.recurrence import Recurrence
from vllm_srun.testing.mobius import write_fixture, write_qwen_fixture
from vllm_srun.vllm_plugin.passes import run_layers, share_weights

FLASH = {
    "blocks": [[4, 8], [8, 12], [12, 16]],
    "steps": [0.5, 0.5],
    "scope": "all",
}
DECISION = {
    "format_id": "d4-code-readout-v1",
    "base_family": "qwen3_5",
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
    vllm_plugin.adopt_flash(adopted, DECISION)
    vllm_plugin.adopt_flash(adopted, DECISION)
    text = adopted.text_config
    assert text.num_hidden_layers == len(text.layer_types) == 44
    assert [text.layer_types[i] for i in (7, 11, 15, 43)] == ["full_attention"] * 4
    assert text.layer_types.count("full_attention") == 11


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format_id": "d4-code-readout-v2"}, "format_id"),
        ({"layout": "mobius-qwen/2"}, "layout"),
        ({"mode": "causal"}, "mode"),
        ({"header": "full"}, "header"),
        ({"readout_dtype": "bfloat16"}, "readout_dtype"),
        ({"base_family": "muse_glimmer"}, "base_family"),
        ({"recurrence": {**FLASH, "blocks": [[4, 40]]}}, "within 32 layers"),
    ],
)
def test_a_package_the_plugin_cannot_run_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        vllm_plugin.adopt_flash(config(), {**DECISION, **change})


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

        async def _warm_shared_prefix(self, prompts, request_id, **sent):
            engine.warmed.append((prompts, request_id, sent))

    async def label_reads(client, prompts, params, request_id, **sent):
        engine.reads.append((prompts, params, request_id, sent))
        # A question's first option gets its number, so that a mixed-up order shows.
        return [
            SimpleNamespace(
                result=None,
                logprobs=[prompt["ids"][-1] / 100, *[0.0] * (len(p.codes) - 1)],
            )
            for prompt, p in zip(prompts, params, strict=True)
        ]

    engine = SimpleNamespace(warmed=[], reads=[], verified=[])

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
            "DecisionLimits": SimpleNamespace,
            "PREFIX_LM_LEN": "prefix_lm_len",
            "prefix_lm_salt": lambda state, salt: (tuple(state), salt),
            "tokens_input": lambda ids, cache_salt: {"ids": ids, "salt": cache_salt},
            "next_token_label_reads": label_reads,
        },
        "vllm.sampling_params": {
            "SamplingParams": lambda logprob_token_ids, extra_args, **_: (
                SimpleNamespace(codes=logprob_token_ids, extra=extra_args)
            )
        },
        "vllm.model_executor.models": {},
        "vllm.model_executor.models.muse_glimmer": {},
        "vllm.model_executor.models.config": {
            "MODELS_CONFIG_MAP": {},
            "Qwen3_5ForSlotDecisionConfig": type("Slots", (), {}),
            "VerifyAndUpdateConfig": object,
            "_verify_prefix_lm_serving": lambda *sent: engine.verified.append(sent),
            "_doc_segments_backend": lambda _: "segments",
        },
        "vllm.transformers_utils": {},
        "vllm.transformers_utils.model_arch_config_convertor": {
            "ModelArchConfigConvertorBase": ArchConfig,
            "MODEL_ARCH_CONFIG_CONVERTORS": {"qwen3_5": ArchConfig},
        },
        "vllm.transformers_utils.repo_utils": {
            "file_or_path_exists": lambda path, name, revision: (
                (path if revision is None else (path, revision)) in decisions
            ),
            "get_hf_file_to_dict": lambda name, path, revision: (
                decisions[path if revision is None else (path, revision)]
            ),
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
    yield SimpleNamespace(
        modules=sys.modules, decisions=decisions, models=registered, engine=engine
    )
    sys.modules.pop("vllm_srun.vllm_plugin.strategy", None)


MOBIUS_1 = {
    "format_id": "d4-code-readout-v1",
    "base_family": "muse_glimmer",
    "mode": "prefix_bidir",
    "header": "light",
    "readout_dtype": "float32",
    "logit_transform": {"multiplier": 0.196, "softcap": 20.0},
}


def muse_glimmer() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["MuseGlimmerForConditionalGeneration"],
        name_or_path="package",
        text_config=SimpleNamespace(sliding_window=2048),
    )


@pytest.mark.parametrize(
    ("kind", "plain", "decision", "architecture"),
    [
        ("qwen3_5", config, DECISION, "MobiusFlashForDecision"),
        ("muse_glimmer", muse_glimmer, MOBIUS_1, "MobiusForDecision"),
    ],
)
def test_only_a_mobius_package_gets_the_plugin_s_model(
    vllm, kind, plain, decision, architecture
):
    vllm_plugin.register()
    vllm_plugin.register()
    name = "vllm.transformers_utils.model_arch_config_convertor"
    make = vllm.modules[name].MODEL_ARCH_CONFIG_CONVERTORS[kind]
    assert make(plain(), None).hf_config.architectures == plain().architectures
    vllm.decisions["package"] = {"format_version": 1}
    assert make(plain(), None).hf_config.architectures == plain().architectures
    vllm.decisions["package"] = decision
    ours = make(plain(), None).hf_config
    assert ours.architectures == [architecture] and architecture in vllm.models
    assert ours.mobius_decision == decision
    vllm.decisions["package"] = {**decision, "format_id": "d4-code-readout-v2"}
    with pytest.raises(ValueError, match="d4-code-readout-v2"):
        make(plain(), None)
    # The file of the served revision, and a package whose class an override names.
    vllm.decisions["package", "abc"] = decision
    named = plain()
    named.architectures = [architecture]
    assert make(named, None, "abc").hf_config.mobius_decision == decision


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"logit_transform": None}, "logit_transform"),
        ({"recurrence": FLASH}, "recurrence"),
        ({"base_family": "qwen3_5"}, "base_family"),
        ({"mask": {"window": 1024}}, "window"),
    ],
)
def test_a_mobius_1_package_the_plugin_cannot_run_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        vllm_plugin.adopt_mobius_1(muse_glimmer(), {**MOBIUS_1, **change})


def write(name, root):
    if name == "muse_glimmer":
        return write_fixture(root)
    path = write_qwen_fixture(root) / "decision_config.json"
    # As the published packages have it.
    listed = {"question_list": {"most": 64, "beyond": "none"}}
    path.write_text(json.dumps({**json.loads(path.read_text()), **listed}))
    return root


def model_config(root, **fields):
    decision = json.loads((root / "decision_config.json").read_text())
    return SimpleNamespace(
        **{
            "hf_config": SimpleNamespace(mobius_decision=decision),
            "multimodal_config": SimpleNamespace(language_model_only=False),
            "max_model_len": 1 << 20,
            "model": str(root),
            "tokenizer": None,
            "tokenizer_revision": None,
            "dtype": torch.bfloat16,
            "quantization": None,
            **fields,
        }
    )


@pytest.mark.parametrize("name", ["qwen3_5", "muse_glimmer"])
def test_a_package_is_checked_before_it_is_served(vllm, tmp_path, name):
    """An error in the read strategy would only turn vLLM's decision endpoints off."""
    vllm_plugin.register()
    checks = vllm.modules["vllm.model_executor.models.config"].MODELS_CONFIG_MAP
    hook = checks[
        "MobiusFlashForDecision" if name == "qwen3_5" else "MobiusForDecision"
    ].verify_and_update_model_config
    model = model_config(write(name, tmp_path))
    hook(model)
    assert model.multimodal_config.language_model_only
    assert model.max_model_len == 65_536
    decision = model.hf_config.mobius_decision
    decision["question_list"] = {"most": 8, "beyond": "groups"}
    with pytest.raises(ValueError, match="groups"):
        hook(model)
    # Flash's runtime reads a package without the field in groups.
    del decision["question_list"]
    if name == "qwen3_5":
        with pytest.raises(ValueError, match="groups"):
            hook(model)
        decision["question_list"] = {"most": 64, "beyond": "none"}
    hook(model)
    decision["temperature"] = {"noul": -1}
    with pytest.raises(ValueError, match="positive number"):
        hook(model)
    decision["temperature"] = 1.0
    decision["code_token_ids"] = decision["code_token_ids"][::-1]
    with pytest.raises(ValueError, match="answer codes"):
        hook(model)
    (tmp_path / "chat_template.jinja").write_text("other")
    with pytest.raises(ValueError, match=r"chat_template\.jinja"):
        hook(model)


def test_a_length_past_the_model_s_is_lowered_aloud(vllm, tmp_path, caplog):
    model = model_config(write_fixture(tmp_path), max_model_len=131_072)
    vllm_plugin.prepare(model)
    assert model.max_model_len == 65_536 and "65,536" in caplog.text


def test_the_prompt_s_files_come_from_the_served_tokenizer(monkeypatch):
    asked = []

    def download(model, name, revision):
        asked.append((model, name, revision))
        return f"/hub/{model}/{revision}/{name}"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    model = SimpleNamespace(
        model="org/model", tokenizer=None, tokenizer_revision="abc", revision="abc"
    )
    assert str(vllm_plugin.prompt_folder(model)) == "/hub/org/model/abc"
    model.tokenizer = "org/other"
    assert str(vllm_plugin.prompt_folder(model)) == "/hub/org/other/abc"
    assert {name for _, name, _ in asked} == {"chat_template.jinja", "tokenizer.json"}


def test_a_tokenizer_folder_without_a_template_is_named(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    model = SimpleNamespace(model="m", tokenizer=str(tmp_path), tokenizer_revision=None)
    with pytest.raises(ValueError, match=r"has no chat_template\.jinja"):
        vllm_plugin.prompt_folder(model)


def test_mobius_1_is_set_up_for_its_two_way_mask(vllm):
    vllm_plugin.register()
    checks = vllm.modules["vllm.model_executor.models.config"].MODELS_CONFIG_MAP
    hook = checks["MobiusForDecision"].verify_and_update_config
    scheduler = SimpleNamespace(disable_hybrid_kv_cache_manager=None)
    config = SimpleNamespace(
        scheduler_config=scheduler, parallel_config=SimpleNamespace(world_size=1)
    )
    hook(config)
    refused = {"--disable-hybrid-kv-cache-manager": None}
    assert vllm.engine.verified == [(config, refused, "segments")]
    assert scheduler.disable_hybrid_kv_cache_manager is False
    config.parallel_config.world_size = 2
    with pytest.raises(ValueError, match="one GPU"):
        hook(config)


def test_mobius_1_is_served_in_bf16_only(vllm, tmp_path):
    vllm_plugin.register()
    checks = vllm.modules["vllm.model_executor.models.config"].MODELS_CONFIG_MAP
    hook = checks["MobiusForDecision"].verify_and_update_model_config
    root = write_fixture(tmp_path)
    model = model_config(root)
    model.hf_config.quantization_config = {"bits": 4}
    with pytest.raises(ValueError, match="BF16 only"):
        hook(model)
    for fields in ({"dtype": torch.float32}, {"quantization": "fp8"}):
        with pytest.raises(ValueError, match="BF16 only"):
            hook(model_config(root, **fields))


def refused(vllm, plain, decision, message):
    """vLLM would load the package as the plain model it is built on, and answer with text."""
    name = "vllm.transformers_utils.model_arch_config_convertor"
    readers = vllm.modules[name].MODEL_ARCH_CONFIG_CONVERTORS
    make = readers["qwen3_5" if plain is config else "muse_glimmer"]
    vllm.decisions.clear()
    assert make(plain(), None).hf_config.architectures == plain().architectures
    vllm.decisions["package"] = decision
    with pytest.raises(ValueError, match=message):
        make(plain(), None)


def test_an_older_vllm_refuses_the_packages(vllm, caplog):
    configs = vllm.modules["vllm.model_executor.models.config"]
    del configs.Qwen3_5ForSlotDecisionConfig, configs._verify_prefix_lm_serving
    vllm_plugin.register()
    assert not vllm.models and "needs vLLM 0.36" in caplog.text
    refused(vllm, config, DECISION, "MOBIUS-1 Flash needs vLLM 0.36 or later")
    refused(vllm, muse_glimmer, MOBIUS_1, r"MOBIUS-1 needs vLLM 0\.36\.0")


def test_a_vllm_without_these_tables_is_left_alone(vllm, caplog):
    name = "vllm.transformers_utils.model_arch_config_convertor"
    del vllm.modules[name].MODEL_ARCH_CONFIG_CONVERTORS
    vllm_plugin.register()
    assert not vllm.models and "need vLLM 0.36.0" in caplog.text


def test_flash_is_served_where_vllm_s_muse_glimmer_has_moved(vllm, caplog):
    name = "vllm.model_executor.models.muse_glimmer"
    vllm.modules[name] = None  # what Python keeps for a module that is not there
    vllm_plugin.register()
    assert [*vllm.models] == ["MobiusFlashForDecision"]
    assert "MOBIUS-1 needs vLLM 0.36.0" in caplog.text
    refused(vllm, muse_glimmer, MOBIUS_1, r"MOBIUS-1 needs vLLM 0\.36\.0")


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


@pytest.fixture(params=["qwen3_5", "muse_glimmer"])
def served(request, vllm, tmp_path):
    root = write(request.param, tmp_path / "package")
    module = importlib.import_module("vllm_srun.vllm_plugin.strategy")
    model = model_config(root)
    client = SimpleNamespace(model_config=model)
    strategy = module.MobiusStrategy(SimpleNamespace(engine_client=client))
    codes = model.hf_config.mobius_decision["codes"]
    return module, strategy, BASES[request.param].encoder(root, codes)


def test_the_prompt_is_the_runtime_s(served):
    module, strategy, encoder = served
    questions = [
        question("choice", [('"a"', None), ('"b"', "The second"), ("true", "")]),
        question("noul", [("yes", "Fits"), ("no", None)]),
        question("score", [("low", None), ("high", None)]),
    ]
    plain, rows = strategy.rows("Some text", questions)
    # /v1/decisions names an option by its value's JSON; the prompt has the value.
    assert plain[0]["criteria"] == {"a": None, "b": "The second", "true": None}
    assert rows == encoder.rows("Some text", plain, encoder.listed(plain))
    # Past what the package lists, no question is listed.
    most = strategy.prompt.listed.most
    many = [question("noul", [("yes", None), ("no", None)])] * (most + 1)
    plain, rows = strategy.rows("Some text", many)
    assert rows == encoder.rows("Some text", plain, [])
    assert rows.state != strategy.rows("Some text", many[:-1])[1].state
    with pytest.raises(ValueError, match="does not answer 'box'"):
        module.asked(question("box", []))
    with pytest.raises(ValueError, match="two options"):
        module.asked(question("choice", [("true", None), ('"true"', None)]))


def test_a_question_is_read_as_it_was_sent(served):
    module, _, _ = served
    noul = question("noul", [("yes", "It fits"), ("no", "It does not")])
    assert module.asked(noul)["criteria"] == {"true": "It fits", "false": "It does not"}
    raw = ({"ask": 1}, {"a": {"k": 1}})
    sent = module.asked(question("choice", [("a", "text")], raw=raw))
    assert (sent["instructions"], sent["criteria"]) == raw


def ask(strategy, questions, state="Some text", instructions=None, **sent):
    sent = {"chat_template_kwargs": None, "lora_request": None, "priority": 0, **sent}
    read = strategy.read(questions, instructions, state, request_id="r", **sent)
    return asyncio.run(read)


def test_every_question_is_read_behind_one_marked_state(vllm, served):
    _, strategy, _ = served
    assert strategy.limits().max_questions == 4096
    two, three = ([(str(i), None) for i in range(n)] for n in (2, 3))
    questions = [
        question("score", three if i % 3 else two, f"Rate {i}") for i in range(600)
    ]
    sent = {
        "lora_request": "lora",
        "priority": 3,
        "trace_headers": {"t": "1"},
        "data_parallel_rank": 2,
    }
    answers = ask(strategy, questions, cache_salt="tenant", **sent)
    plain, rows = strategy.rows("Some text", questions)
    state = list(rows.state)
    reads = vllm.engine.reads
    assert [len(prompts) for prompts, *_ in reads] == [256, 256, 88]
    assert len({request_id for _, _, request_id, _ in reads}) == 3
    assert all(engine == sent for *_, engine in reads)
    prompts = [prompt for prompts, *_ in reads for prompt in prompts]
    params = [p for _, params, *_ in reads for p in params]
    assert [p["ids"] for p in prompts] == [state + block for block in rows.blocks]
    assert {p["salt"] for p in prompts} == {(rows.state, "tenant")}
    assert all(p.extra == {"prefix_lm_len": len(state)} for p in params)
    counts = [len(q["criteria"]) for q in plain]
    assert [p.codes for p in params] == [strategy.slot_ids[:n] for n in counts]
    assert [len(answer.probs) for answer in answers] == counts
    # vLLM's warm-up reads the state first where a model needs it.
    ((shared, _, warmed),) = vllm.engine.warmed
    # vLLM compares the copies token by token on the event loop, and two tell it all.
    assert shared == [state, state]
    assert warmed["extra_args"] == {"prefix_lm_len": len(state)}
    assert warmed["cache_salt"] == (rows.state, "tenant")
    vllm.engine.warmed.clear()
    ask(strategy, questions[:1])
    # vLLM warms nothing up for one question.
    ((shared, *_),) = vllm.engine.warmed
    assert len(shared) == 1


def test_a_prompt_is_written_off_the_event_loop(served, monkeypatch):
    _, strategy, _ = served
    threads, rows = [], strategy.rows
    monkeypatch.setattr(
        strategy, "rows", lambda *sent: threads.append(get_ident()) or rows(*sent)
    )
    ask(strategy, [question("noul", [("yes", None), ("no", None)])])
    assert len(threads) == 1 and get_ident() not in threads


@pytest.mark.parametrize(
    "sent",
    [
        {"instructions": "Be brief."},
        {"chat_template_kwargs": {"enable_thinking": True}},
    ],
)
def test_what_the_fixed_prompt_has_no_place_for_is_refused(served, sent):
    _, strategy, _ = served
    with pytest.raises(ValueError, match="fixed prompt"):
        ask(strategy, [question("noul", [("yes", None), ("no", None)])], **sent)


def test_a_prompt_leaves_room_for_the_answer_s_token(served):
    _, strategy, _ = served
    yes_no = [("yes", None), ("no", None)]
    questions = [question("noul", yes_no), question("noul", yes_no, "A longer one?")]
    questions[1].id = "longer"
    strategy.max_model_len = 1  # The state lists no questions.
    _, rows = strategy.rows("Some text", questions)
    tokens = len(rows.state) + max(map(len, rows.blocks))
    strategy.max_model_len = tokens + 1
    assert len(ask(strategy, questions)) == 2
    strategy.max_model_len = tokens
    with pytest.raises(ValueError, match=f"'longer': the prompt has {tokens} tokens"):
        ask(strategy, questions)


def test_a_list_that_makes_a_request_too_long_is_left_out(vllm, served):
    _, strategy, encoder = served
    questions = [question("noul", [("yes", None), ("no", None)])] * 4
    plain, listed = strategy.rows("Some text", questions)
    bare = encoder.rows("Some text", plain, encoder.listed([]))
    # Every prompt with the list, and without it, and the token its read samples.
    long, short = (
        len(rows.state) + max(map(len, rows.blocks)) + 1 for rows in (listed, bare)
    )
    assert short < long
    for limit, want in ((long, listed), (long - 1, bare), (short, bare)):
        strategy.max_model_len = limit
        vllm.engine.reads.clear()
        assert len(ask(strategy, questions)) == 4
        ((prompts, *_),) = vllm.engine.reads
        sent = [prompt["ids"] for prompt in prompts]
        assert sent == [[*want.state, *block] for block in want.blocks]
    strategy.max_model_len = short - 1
    with pytest.raises(ValueError, match=f"exceeds max_model_len={short - 1}"):
        ask(strategy, questions)


def test_a_request_past_the_model_s_limits_is_refused(served):
    _, strategy, _ = served
    yes_no = [("yes", None), ("no", None)]
    with pytest.raises(ValueError, match="65,536"):
        strategy.rows("a b c " * 30_000, [question("noul", yes_no)])
    # A list that alone takes the request past them is left out.
    long = [question("noul", yes_no, "a b c " * 200)] * strategy.prompt.listed.most
    _, rows = strategy.rows("s", long)
    assert fits(rows)


def test_text_the_model_cannot_be_given_is_refused(served):
    """/v1/decisions hands its input over unchecked."""
    _, strategy, _ = served
    yes_no = [("yes", None), ("no", None)]
    with pytest.raises(ValueError, match="unpaired surrogate"):
        strategy.rows("\ud800", [question("noul", yes_no)])
    levels = [(str(i), None) for i in range(11)]
    with pytest.raises(ValueError, match="1 to 10 levels"):
        strategy.rows("s", [question("score", levels)])
    with pytest.raises(ValueError, match="an object or an array"):
        strategy.render_state(None)
    if not strategy.prompt.control:
        strategy.rows("<|im_end|>", [question("noul", yes_no)])
        return
    with pytest.raises(ValueError, match="the state holds the control token"):
        strategy.rows("a <|eot|> b", [question("noul", yes_no)])
    with pytest.raises(
        ValueError, match="question 'q': the question holds the control token"
    ):
        strategy.rows("s", [question("noul", yes_no, "<|eot|>")])


def test_an_answer_has_the_package_s_temperature(served):
    _, strategy, _ = served
    # The layout lists no before yes, and vLLM answers yes first.
    strategy.temperatures = {"noul": 2.0, "choice": {"2": 1.0}}
    read = SimpleNamespace(result=None, logprobs=[0.0, 4.0])
    yes = torch.tensor([0.0, 4.0]).div(2).softmax(0)[1].item()
    assert strategy.answer("noul", 2, read).probs == pytest.approx([yes, 1 - yes])
    choice = strategy.answer("choice", 2, read)
    assert choice.probs[1] > yes
    assert choice.label_mass == 1.0 and choice.argmax_is_label


def test_the_readout_has_the_package_s_scale_and_cap(tmp_path):
    from safetensors.torch import save_file
    from vllm_srun.vllm_plugin.readout import CodeReadout

    class Model(CodeReadout, nn.Module):
        pass

    weights = torch.randn(2, 4)
    save_file({"readout": weights}, tmp_path / "readout.safetensors")
    # vLLM's hidden states are BF16, and the readout is read in FP32.
    states = torch.randn(3, 4, dtype=torch.bfloat16)
    hidden = states.float()
    package = SimpleNamespace(model=str(tmp_path), revision=None)
    for scale, want in (
        ({"multiplier": 1.0, "softcap": None}, hidden @ weights.T),
        (
            {"multiplier": 0.5, "softcap": 2.0},
            2 * torch.tanh(hidden @ weights.T * 0.25),
        ),
    ):
        model = Model()
        decision = {"code_token_ids": [5, 1], "logit_transform": scale}
        model.init_readout(package, decision, 4, 7)
        assert model.load_readout() == {"readout"}
        logits = model.compute_logits(states)
        assert logits.dtype == torch.float32
        assert torch.allclose(logits[:, [5, 1]], want)
        assert logits.isneginf().sum() == 3 * 5


def test_mobius_1_reads_both_ways_on_its_full_attention_layers(vllm, tmp_path):
    """The model class on stand-ins for vLLM's; ``test_gpu_vllm_plugin.py`` has the real ones."""

    class Attention(nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx, self.attn = layer_idx, nn.Module()

    class Model(nn.Module):
        def __init__(self, vllm_config, prefix):
            super().__init__()
            self.text_config = vllm_config.model_config.hf_config.text_config
            self.layers = nn.ModuleList(map(Attention, range(6)))
            self.lm_head = nn.Linear(2, 2)

        def load_weights(self, weights):
            return {name for name, _ in weights}

    mixin = type("PrefixLMMixin", (), {})
    models = vllm.modules["vllm.model_executor.models.muse_glimmer"]
    models.MuseGlimmerAttention, models.MuseGlimmerForCausalLM = Attention, Model
    utils = ModuleType("vllm.model_executor.models.prefix_lm_utils")
    utils.PrefixLMMixin = mixin
    vllm.modules[utils.__name__] = utils
    name = "vllm_srun.vllm_plugin.muse_glimmer"
    vllm.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
        root = write_fixture(tmp_path)
        package = model_config(root, revision=None)
        text = json.loads((root / "config.json").read_text())["text_config"]
        kinds = ["sliding_attention", "full_attention"] * 3
        package.hf_config.text_config = SimpleNamespace(
            **{**text, "layer_types": kinds}
        )
        model = module.MobiusForDecision(
            vllm_config=SimpleNamespace(model_config=package)
        )
        flags = [
            (
                getattr(layer.attn, "doc_range_segments", False),
                getattr(layer.attn, "use_mm_prefix", False),
            )
            for layer in model.layers
        ]
        assert flags == [(False, False), (True, True)] * 3
        assert issubclass(model.get_model_state_cls(), mixin)
        assert not hasattr(model, "lm_head")
        index = json.loads((root / "model.safetensors.index.json").read_text())
        names = sorted(index["weight_map"])
        assert model.load_weights((n, 0) for n in names) == {*names, "readout"}
        with pytest.raises(ValueError, match=f"1 of .* not in its files: {names[3]}"):
            model.load_weights((n, 0) for n in names if n != names[3])
    finally:
        vllm.modules.pop(name, None)
        vllm.modules.pop(utils.__name__, None)
