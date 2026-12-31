"""MOBIUS packages on Qwen3.5: the ``mobius-qwen/1`` layout, recurrent depth, and the extension packages on that base."""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import shutil
import time
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PackageError
from vllm_srun.families.mobius import family, qwen_layout
from vllm_srun.families.mobius.bases import QuestionList
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.families.mobius.prompt import header
from vllm_srun.plugins.base import PackageRef, SurfaceRequest
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_qwen_fixture, write_segment_extensions

from .test_mobius_extensions import QUESTIONS as EXTENSION_QUESTIONS
from .test_mobius_extensions import ROLES
from .test_mobius_extensions import STATE as EXTENSION_STATE
from .test_mobius_family import QUESTIONS, STATE

BLOCKS = [[1, 4], [4, 6]]
LOOPS = {
    "plain": None,
    "all": {"blocks": BLOCKS, "steps": [0.5, 0.5], "scope": "all"},
    "questions": {"blocks": BLOCKS, "steps": [0.5, 0.5], "scope": "questions"},
}


def start(package: Path) -> Runtime:
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    return runtime


@pytest.fixture(scope="module")
def packages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("qwen")
    return {
        name: write_segment_extensions(write_qwen_fixture(root / name, loop))
        for name, loop in LOOPS.items()
    }


@pytest.fixture(scope="module")
def runtimes(packages: dict[str, Path]):
    started = {name: start(package) for name, package in packages.items()}
    yield started
    for runtime in started.values():
        runtime.stop()


def call(runtime: Runtime, body: dict) -> dict:
    status, answer = asyncio.run(runtime.call("decisions", body))
    assert status == 200, answer
    return answer


def numbers(value) -> list[float]:
    if isinstance(value, dict):
        return [n for v in value.values() for n in numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in numbers(v)]
    return [value] if isinstance(value, float) else []


def close(left, right, tolerance: float = 1e-5) -> bool:
    a, b = numbers(left), numbers(right)
    return len(a) == len(b) and all(
        math.isclose(x, y, abs_tol=tolerance) for x, y in zip(a, b, strict=True)
    )


def test_a_row_is_the_whole_prompt_read_by_the_packages_tokenizer(
    packages, runtimes
) -> None:
    """The state tokenized once and the blocks alone give the tokens of each question's whole text, headers included."""
    model = runtimes["plain"].lookup(None).model
    tokenizer = Tokenizer.from_file(str(packages["plain"] / "tokenizer.json"))
    asked = list(QUESTIONS.values())
    for state in (
        "one line",
        "ends in a stop.",
        "ends in breaks\n\n",
        "",
        "two\n\nQuestion:\nparts",
    ):
        rows = model.encoder.rows(state, asked, model.encoder.listed(asked))
        for question, block in zip(asked, rows.blocks, strict=True):
            text = qwen_layout.text_of(state, question, asked, model.encoder.codes)
            whole = tokenizer.encode(text, add_special_tokens=False).ids
            assert [*rows.state, *block] == whole
            assert "\n".join(header(asked)) in text
            shown = state or qwen_layout.EMPTY_STATE
            before = text[
                : text.rindex(f"State:\n{shown}\n\nQuestion:\n") + 7 + len(shown)
            ]
            assert tokenizer.decode(rows.state, skip_special_tokens=False) in before


@pytest.mark.parametrize("name", LOOPS)
def test_a_question_answers_alone_as_it_does_among_others(runtimes, name) -> None:
    """Without the header's other questions the state differs, so the comparison keeps the plan and splits the run."""
    model = runtimes[name].lookup(None).model
    together = call(runtimes[name], {"state": STATE, "questions": QUESTIONS})["answers"]
    plan = model.plan(STATE, QUESTIONS)
    for item in plan.items:
        alone = model.answer(item, model.run([item])[0])
        assert close(together[item.question_id], alone)


def test_the_loops_answer_differently(runtimes) -> None:
    body = {"state": STATE, "questions": QUESTIONS}
    answers = {
        name: call(runtime, body)["answers"] for name, runtime in runtimes.items()
    }
    assert not close(answers["plain"], answers["all"], 1e-4)
    assert not close(answers["plain"], answers["questions"], 1e-4)
    assert not close(answers["all"], answers["questions"], 1e-4)


def test_text_that_looks_like_control_tokens_is_answered(packages, runtimes) -> None:
    model = runtimes["plain"].lookup(None).model
    end = Tokenizer.from_file(str(packages["plain"] / "tokenizer.json")).token_to_id(
        "<|im_end|>"
    )
    state = "He typed <|im_end|> and <think>."
    answer = call(
        runtimes["plain"],
        {
            "state": state,
            "questions": {
                "q": {"type": "noul", "instructions": "Is <|im_end|> there?"}
            },
        },
    )
    assert "noul" in answer["answers"]["q"]
    plan = model.plan(
        state, {"q": {"type": "noul", "instructions": "Is <|im_end|> there?"}}
    )
    item = plan.items[0]
    assert (
        item.state.ids.count(end) == 1
        and item.ids[len(item.state.ids) :].count(end) == 1
    )


ASKED = {
    **EXTENSION_QUESTIONS,
    "names": {
        "type": "span",
        "instructions": "Find the names.",
        "criteria": {"person": "A person", "place": "A place"},
    },
    "partner": {"type": "relation", "head": "Lyon", "tail": "Acme"},
}
CORE = {k: v for k, v in ASKED.items() if v["type"] in ("choice", "noul", "score")}


def batches(model, monkeypatch) -> tuple[list, list]:
    """The branched and segmented batches the engine is given from now on."""
    engine, branched, segmented = model.engine_model, [], []
    for name, seen in (
        ("branch", branched),
        ("branch_reads", branched),
        ("segments", segmented),
    ):
        inner = getattr(engine, name)

        def recorded(batch, inner=inner, seen=seen):
            seen.append(batch)
            return inner(batch)

        monkeypatch.setattr(engine, name, recorded)
    return branched, segmented


@pytest.mark.parametrize("name", LOOPS)
def test_extensions_answer_and_change_no_core_answer(runtimes, name) -> None:
    """Every text type beside the core questions, with and without the loop: the core's answers are the same bits."""
    runtime = runtimes[name]
    body = {"state": EXTENSION_STATE, "roles": ROLES}
    alone = call(runtime, {**body, "questions": CORE})["answers"]
    mixed = call(runtime, {**body, "questions": ASKED})
    assert not [a for a in mixed["answers"].values() if "error" in a]
    assert {k: mixed["answers"][k] for k in CORE} == alone
    # Behind the core's state a question answers alone as beside its kind's others; a shared read lists all it is asked.
    single = call(runtime, {**body, "questions": {**CORE, "link": ASKED["link"]}})
    assert close(single["answers"]["link"], mixed["answers"]["link"], 1e-4)
    single = call(
        runtime, {**body, "questions": {**CORE, "grounded": ASKED["grounded"]}}
    )
    assert close(single["answers"]["grounded"], mixed["answers"]["grounded"], 1e-4)


def test_the_core_reads_its_state_once_for_every_type(runtimes, monkeypatch) -> None:
    """Verify and relation continue from the core's own read, extract and span share one more."""
    model = runtimes["all"].lookup(None).model
    branched, segmented = batches(model, monkeypatch)
    body = {"state": EXTENSION_STATE, "roles": ROLES}
    usage = call(runtimes["all"], {**body, "questions": ASKED})["usage"]
    (core,), (tree,) = branched, segmented
    assert len(core.states) == 1 and core.keys[0] is not None
    read, own = (i for i, parent in enumerate(tree.parents) if parent is None)
    # The core's state is named as the core's forward named it, so it takes no rows a second time.
    assert tree.keys[read] == core.keys[0] and tree.ids[read] == core.states[0]
    assert tree.adapters[read] is None and tree.adapters[own][1] == 0
    assert tree.keys[own] is None
    # Nothing is held once its last question ran.
    assert model.engine_model.contexts.get(core.keys[0]) is None
    kinds = {name: model.extensions[name].package for name in model.extensions}
    assert kinds["extract"].adapter == kinds["span"].adapter
    assert len({package.adapter for package in kinds.values()}) == 3
    # Two preambles stand behind the core's state, the types' and the judged part's; the pairs and verify behind them.
    fronts = [i for i, parent in enumerate(tree.parents) if parent == read]
    assert len(fronts) == 2
    assert sorted(tree.parents.count(i) for i in fronts) == [2, 2]
    assert usage["input_tokens"] == sum(map(len, (*core.blocks, *tree.ids)))
    # Asked alone, they continue from one plain read of the state, and the core has nothing to run.
    branched.clear(), segmented.clear()
    kept = {k: v for k, v in ASKED.items() if v["type"] in ("verify", "relation")}
    call(runtimes["all"], {**body, "questions": kept})
    assert not branched
    assert [i for i, p in enumerate(segmented[0].parents) if p is None] == [0]
    assert segmented[0].adapters[0] is None and segmented[0].keys[0] is None


def test_a_shared_read_lists_its_types_questions_in_request_order(
    packages, runtimes, monkeypatch
) -> None:
    model = runtimes["plain"].lookup(None).model
    _, segmented = batches(model, monkeypatch)
    decode = Tokenizer.from_file(str(packages["plain"] / "tokenizer.json")).decode
    asked = {k: ASKED[k] for k in ("names", "staff", "grounded", "founded")}
    call(
        runtimes["plain"],
        {"state": EXTENSION_STATE, "roles": ROLES, "questions": asked},
    )
    (tree,) = segmented
    (own,) = [i for i, a in enumerate(tree.adapters) if a and tree.parents[i] is None]
    header = decode(tree.ids[own]).split("State:")[0]
    places = [
        header.index(text)
        for text in ("Label: person", "Label: place", "employ?", "founded?")
    ]
    assert places == sorted(places)
    assert "supported" not in header


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"layout": "mobius-qwen/0"}, "layout"),
        ({"layout": None}, "layout"),
        (
            {"recurrence": {"blocks": [[1, 9]], "steps": [0.5], "scope": "all"}},
            "recurrence",
        ),
        ({"recurrence": {"blocks": [[1, 4]], "steps": [0.5]}}, "recurrence"),
        ({"base_family": "llama"}, "checkpoint"),
        ({"base_family": "muse_glimmer"}, "recurrent|checkpoint"),
    ],
)
def test_a_package_that_misstates_its_base_is_refused(
    packages, tmp_path, change, match
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(packages["plain"], copy)
    path = copy / "decision_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    reader = MobiusFamily()
    with pytest.raises(PackageError, match=match):
        reader.describe(reader.verify(PackageRef(root=copy)))


def test_an_extension_of_another_core_is_refused(packages, tmp_path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(packages["plain"], copy)
    path = copy / "FINGERPRINT.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "core": "1" * 64}))
    with pytest.raises(PackageError, match="another core"):
        MobiusFamily().verify(PackageRef(root=copy))


def test_the_state_is_encoded_once(runtimes, monkeypatch) -> None:
    model = runtimes["questions"].lookup(None).model
    seen = []
    branch = model.engine_model.branch

    def counting(batch):
        seen.append((len(batch.states), len(batch.blocks)))
        return branch(batch)

    monkeypatch.setattr(model.engine_model, "branch", counting)
    usage = call(runtimes["questions"], {"state": STATE, "questions": QUESTIONS})[
        "usage"
    ]
    assert seen == [(1, len(QUESTIONS))]
    plan = model.plan(STATE, QUESTIONS)
    state = len(plan.items[0].state.ids)
    assert usage["input_tokens"] == state + sum(len(i.ids) - state for i in plan.items)
    assert torch.is_grad_enabled()


MANY = {
    f"q{index}": {"type": "noul", "instructions": f"Does line {index} say {word}?"}
    for index, word in enumerate(["cat", "dog", "Lyon", "bank", "rain", "tea"] * 5)
}


@pytest.mark.parametrize("name", LOOPS)
def test_a_long_request_runs_in_several_forwards_that_read_its_state_once(
    runtimes, name, monkeypatch
) -> None:
    runtime = runtimes[name]
    model = runtime.lookup(None).model
    body = {"state": STATE, "questions": MANY}
    whole = call(runtime, body)["answers"]
    branched, _ = batches(model, monkeypatch)
    items = model.plan(STATE, MANY).items
    size = len(items[0].state.ids) + sum(len(item.block) for item in items)
    monkeypatch.setattr(family, "RUN_TOKENS", size // 3)
    split = model.run(items)
    assert len(branched) > 2
    assert len({batch.keys[0] for batch in branched}) == 1
    # The first forward reads the state, and the others run their blocks behind it.
    assert all(
        close(model.answer(item, read), whole[item.question_id], 1e-4)
        for item, read in zip(items, split, strict=True)
    )
    again = model.run(model.plan(STATE, MANY).items)
    assert again == split


def test_a_long_request_with_every_type(runtimes, monkeypatch) -> None:
    runtime = runtimes["all"]
    model = runtime.lookup(None).model
    body = {"state": EXTENSION_STATE, "roles": ROLES, "questions": {**ASKED, **MANY}}
    whole = call(runtime, body)["answers"]
    branched, segmented = batches(model, monkeypatch)
    monkeypatch.setattr(family, "RUN_TOKENS", 900)
    split = call(runtime, body)["answers"]
    assert len(branched) + len(segmented) > 3
    assert not [a for a in split.values() if "error" in a]
    assert close(split, whole, 1e-4)


def test_more_questions_than_a_header_lists_are_read_in_groups(
    packages, runtimes, monkeypatch
) -> None:
    """The packages never saw a request without its list, so a long one is several with a list each."""
    model = runtimes["plain"].lookup(None).model
    monkeypatch.setattr(model, "question_list", QuestionList(12, groups=True))
    plan = model.plan(STATE, MANY)
    states = {item.state.ids: item.state.blocks for item in plan.items}
    assert list(states.values()) == [12, 12, 6]
    decode = Tokenizer.from_file(str(packages["plain"] / "tokenizer.json")).decode
    names = list(MANY)
    for group, state in enumerate(states):
        header = decode(state).split("State:")[0]
        mine = names[12 * group : 12 * (group + 1)]
        assert f"{len(mine)}. {MANY[mine[-1]]['instructions']}" in header
        assert f"{len(mine) + 1}. " not in header
    assert plan.input_tokens == sum(map(len, states)) + sum(
        len(item.block) for item in plan.items
    )
    # A group answers as a request of its questions alone; the extensions stand behind the first one's state.
    whole = call(runtimes["plain"], {"state": STATE, "questions": MANY})["answers"]
    part = {name: MANY[name] for name in names[12:24]}
    alone = call(runtimes["plain"], {"state": STATE, "questions": part})["answers"]
    assert close({name: whole[name] for name in part}, alone, 1e-4)
    body = {"state": EXTENSION_STATE, "roles": ROLES, "questions": {**ASKED, **MANY}}
    answers = call(runtimes["plain"], body)["answers"]
    assert not [a for a in answers.values() if "error" in a]
    # Or without a list past a number of questions, where the package says so; up to it the list stays.
    monkeypatch.setattr(model, "question_list", QuestionList(4))
    (bare,) = {item.state.ids for item in model.plan(STATE, MANY).items}
    assert MANY["q0"]["instructions"] not in decode(bare)
    few = {name: MANY[name] for name in names[:4]}
    (listed,) = {item.state.ids for item in model.plan(STATE, few).items}
    assert MANY["q3"]["instructions"] in decode(listed)
    answers = call(runtimes["plain"], body)["answers"]
    assert not [a for a in answers.values() if "error" in a]


def test_a_list_that_does_not_fit_is_left_out(runtimes, monkeypatch) -> None:
    """A long list must not get a request refused that is answered without one."""
    model = runtimes["plain"].lookup(None).model
    body = {"state": STATE, "questions": MANY}
    monkeypatch.setattr(model, "question_list", QuestionList(0))
    bare = call(runtimes["plain"], body)
    monkeypatch.setattr(model, "question_list", QuestionList(64))
    listed = call(runtimes["plain"], body)
    assert listed["answers"] != bare["answers"]
    room = bare["usage"]["input_tokens"]
    assert listed["usage"]["input_tokens"] > room
    monkeypatch.setattr(family, "MAX_TOKENS", room)
    assert call(runtimes["plain"], body) == bare
    # The rows behind the state's read, too, see the state without the list.
    asked = {**CORE, **MANY, "names": ASKED["names"]}
    more = {"state": EXTENSION_STATE, "roles": ROLES, "questions": asked}
    monkeypatch.setattr(family, "MAX_TOKENS", 1 << 19)
    monkeypatch.setattr(model, "question_list", QuestionList(0))
    want = call(runtimes["plain"], more)
    monkeypatch.setattr(model, "question_list", QuestionList(64))
    monkeypatch.setattr(family, "MAX_TOKENS", want["usage"]["input_tokens"])
    assert call(runtimes["plain"], more) == want
    monkeypatch.setattr(family, "MAX_TOKENS", room - 1)
    status, refused = asyncio.run(runtimes["plain"].call("decisions", body))
    assert status == 400 and refused["error"]["reason"] == "request_tokens"


@pytest.mark.parametrize(
    ("value", "rule"),
    [
        (None, QuestionList(128, groups=True)),
        ({"most": 4, "beyond": "none"}, QuestionList(4)),
        ({"most": 16, "beyond": "groups"}, QuestionList(16, groups=True)),
        ({"most": 0, "beyond": "none"}, QuestionList(0)),
        ({"most": 0, "beyond": "groups"}, None),
        ({"most": 129, "beyond": "none"}, None),
        ({"most": 4}, None),
    ],
)
def test_a_package_says_how_it_lists_questions(value, rule) -> None:
    if rule is None:
        with pytest.raises(PackageError, match="question_list"):
            QuestionList.of(value, groups=True)
    else:
        assert QuestionList.of(value, groups=True) == rule


KINDS = {
    "core": CORE,
    "branches": {k: v for k, v in ASKED.items() if v["type"] in ("verify", "relation")},
    "both": ASKED,
}


def plain(read):
    """A read's numbers, its tensors as lists."""
    if isinstance(read, torch.Tensor):
        return read.tolist()
    return [plain(part) for part in read] if isinstance(read, list | tuple) else read


def test_a_state_kept_for_one_request_is_shared_with_no_other(
    runtimes, monkeypatch
) -> None:
    """Requests about the same text in one batch: those the engine keeps a state for read it by themselves, find it
    again for their extension branches and leave nothing behind; the others share one encoding.
    """
    model = runtimes["all"].lookup(None).model
    contexts = model.engine_model.contexts
    body = {"state": EXTENSION_STATE, "roles": ROLES}

    def planned(questions):
        request = SurfaceRequest(
            "decisions", {**body, "questions": questions}, None, False, time.monotonic()
        )
        return model.plan_surface("decisions", request).items

    alone = {name: model.run(planned(asked)) for name, asked in KINDS.items()}
    held = len(contexts)
    branched, segmented = batches(model, monkeypatch)
    for first, second in itertools.product(KINDS, repeat=2):
        branched.clear(), segmented.clear()
        one, two = planned(KINDS[first]), planned(KINDS[second])
        reads = model.run([*one, *two])
        assert close(plain(reads), plain([*alone[first], *alone[second]]), 1e-4)
        assert len(contexts) == held, (first, second)
        mixed = [name for name in (first, second) if name == "both"]
        texts = [state for batch in branched for state in batch.states]
        assert len(texts) == len(mixed) + ("core" in (first, second)), (first, second)
        # Behind a state its core questions left with the engine, a request's branches take none of its rows again.
        named = [key for tree in segmented for key in tree.keys if key is not None]
        assert len(named) == len(set(named)) == len(mixed)


def test_segments_are_for_a_core_that_reads_in_both_directions(
    packages, tmp_path
) -> None:
    package = tmp_path / "causal"
    shutil.copytree(packages["plain"], package)
    path = package / "decision_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "mode": "causal"}))
    with pytest.raises(PackageError, match="read in both directions"):
        MobiusFamily().verify(PackageRef(root=package))
    shutil.rmtree(package / "extensions")
    runtime = start(package)
    try:
        engine = runtime.lookup(None).model.engine_model
        assert engine.backbone.layout == "causal" and not engine.supports_segments
        assert call(runtime, {"state": STATE, "questions": QUESTIONS})["answers"]
    finally:
        runtime.stop()
