"""MOBIUS extension packages on the mobius family: the vendored release code, branch adapters, packages, answers."""

from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.engines.native.models.branch_lora import BranchLinear, Route
from vllm_srun.errors import PackageError
from vllm_srun.families.mobius import extensions as ext
from vllm_srun.families.mobius import mobius_ext_release, mobius_media, mobius_values
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.families.mobius.prompt import describe
from vllm_srun.plugins.base import PackageRef
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_extensions, write_fixture

from .test_mobius_images import pdf

# The release's remote code at vllm-sr/mobius-1@ab55407e: three files whole, and each definition copied from the others
# (answers_of and MobiusModel._span_part from the six-package code that adds span answers, which changes no other;
# mobius_ext_valuedecode.py and _value from extract v2's decode; in_target from the code that keeps verify's
# spans to the answer).
VENDORED_FILES = {
    "mobius_values.py": "35a5cb934ce6713d7f3bdbc611813fce487466aad0a6da47c0669d4aa4c2be3d",
    "mobius_ext_spandecode.py": "2b6ccd5e2bb56c45e62ae192de1e59b57edeb52066517180f52ca13c45390bc4",
    "mobius_ext_valuedecode.py": "eef3bc546af8b9b96b7014ac465332e33e15d1b183e93e84f81ffdf0c95df2e5",
}
VENDORED_DEFINITIONS = {
    "LABEL_LINE": "e3f54d79a9fffabc2bfd67e6440efdf0dd9c5e193d2b1404dc8415c202f80b82",
    "SPAN_DEFAULT": "04ce76f735bb370e5884407af4873aa19538a95839b560fdbf780f3e19a8ece3",
    "describe": "185c565d6453dc90b11412e141d76b28625ba1255fa97e686c01f05a0cd3dd0a",
    "span_labels": "ddd8938d35dad4db534444f3817a80f9f5127311d3746edffb38960f2a9ca267",
    "label_question": "bd6ab5ca5c5674d54ab9eaad3e257ba6060613c88978ffe266ba144cdc8066ec",
    "char_spans": "43b6ef79688df987a4561c0422f7ddda56ec9fd6e7ccfecfc3beaff8f8552015",
    "best_run": "f2fe58b2d2479d90c4be94bb79c188210ce715b57333734f4583f2095e227834",
    "WS": "4499fae1127b0cbe3817b9333b8d209b638d337a4b9681416b00c2fbdd91045d",
    "trim": "0bfedf80bb02182456d5c58f23c5c4f25fff1fa7126638651c5fe0ad603b3bce",
    "hysteresis": "b5d575a1c47eb0c47e9696a19e614ef7c89380375e0a08a6eb4db5cc6dea5976",
    "_spans": "54c781eff25315a469f483b2804ab135453e9fa550c788ed5a80390ecf8c0368",
    "span_decode": "92b31ed1958df5603e6bda7b39096484938dd34df8d7c759e069b9e322ba8851",
    "_value": "49a24975d9b6c3842149b8f3ff3f9b8cb2013529919bfddff71ce81a36f4e638",
    "SUPPORTED_PROMPT": "09570acaac0fa8bd0c0ad86b6bb1cebdcbe5cc347c3875e00c23b7a2bd8f0baf",
    "UNSUPPORTED_ASK": "531ba1742a165c1b5ecced238849c477f59f2bb1a45ed3aaaf214c14ed19bd11",
    "RELATION_PROMPT": "e96c21ac63c4b67ad7e6a5addf1304d71853a8bc2051e6aaa35327cd390c32a9",
    "target_offsets": "3793988fc2eb007384b4a5d2ab147e5ba7069e9c0b6180046c4e8df2a590e6c4",
    "branches": "f67216468cd9e4a791b1231ec490ffb79427bf58729e20325fa181640ce03c6d",
    "in_target": "b112147eafb083b2aecc07af272792c5a903f19ac3ccf6803863b8debe7d3c92",
    "_where": "6b7fd7756104550e5500e5af04e30d1bf2853024a38fb46eec5fdf4b42b2bde2",
    "answers_of": "88accbf8b75f97f835e220ae297c8d9bcffbd2513c915fc40633adaa7f690f26",
    "word_units": "8934820442bd77b2ca2bf9c72d0b0d97ca9235df11f53d51f488bf281dffe169",
    "_span_part": "ef2c5aec7a2d4d84fa88df830dcd641fb1c1f2060e3ec3617e0b14e743283592",
}
STATE = {
    "question": "Who founded Acme, and when?",
    "context": "Acme was founded in Lyon on 3 March 1999 by Jane Roe. It employs 1,250 people.",
    "answer": "Jane Roe founded Acme in 2001.",
}
ROLES = {"question": "user", "context": "context", "answer": "answer"}
QUESTIONS: dict[str, Any] = {
    "topic": {
        "type": "choice",
        "instructions": "What is the message about?",
        "criteria": {"company history": None, "sports": None},
    },
    "grounded": {"type": "verify", "threshold": 0.4},
    "founded": {
        "type": "extract",
        "instructions": "When was Acme founded?",
        "value": "date",
    },
    "staff": {
        "type": "extract",
        "instructions": "How many people does Acme employ?",
        "value": "number",
        "locale": "en",
    },
    "link": {"type": "relation", "head": "Acme", "tail": "Jane Roe"},
    "urgent": {"type": "noul", "instructions": "Does this need an answer today?"},
}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_extensions(
        write_fixture(tmp_path_factory.mktemp("mobius") / "mobius-tiny")
    )


@pytest.fixture(scope="module")
def runtime(package: Path):
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


def call(runtime: Runtime, body: dict) -> tuple[int, dict]:
    return asyncio.run(runtime.call("decisions", body))


def test_the_vendored_files_are_the_releases() -> None:
    folder = Path(mobius_media.__file__).parent
    for name, digest in VENDORED_FILES.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_the_vendored_definitions_are_the_releases() -> None:
    source = Path(mobius_ext_release.__file__).read_text()
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = node
    for name, digest in VENDORED_DEFINITIONS.items():
        segment = ast.get_source_segment(source, found[name])
        assert segment is not None
        assert hashlib.sha256(segment.encode()).hexdigest() == digest, name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_branch_linear_adds_each_adapter_at_its_rows_only(dtype: torch.dtype) -> None:
    """``MultiBranchLoRALinear``'s arithmetic: ``base(x)`` itself with nothing routed, every unrouted row
    ``base(x)`` bit for bit, and each routed adapter's FP32 delta added at its rows."""
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 12, bias=False).to(dtype)
    route = Route()
    layer = BranchLinear(base, route, 3)
    factors = {
        n: (torch.randn(4, 16), torch.randn(12, 4)) for n in ("verify", "extract")
    }
    for name, (a, b) in factors.items():
        layer.add(name, a, b, 2.0)
    x = torch.randn(10, 16).to(dtype)
    plain = base(x)
    assert torch.equal(layer(x), plain)
    rows = {"verify": torch.tensor([2, 3, 4]), "extract": torch.tensor([7, 8])}
    with route.on(rows, 10):
        got = layer(x)
    expected = plain
    for name, picked in rows.items():
        a, b = factors[name]
        delta = F.linear(F.linear(x.index_select(0, picked).to(a.dtype), a), b) * 2.0
        expected = expected.index_add(0, picked, delta.to(expected.dtype))
    assert torch.equal(got, expected)
    untouched = [0, 1, 5, 6, 9]
    assert torch.equal(got[untouched], plain[untouched])
    with route.on(rows, 11), pytest.raises(RuntimeError, match="stale"):
        layer(x)
    assert not route.rows


def test_a_fork_adds_its_states_rows_from_its_layer() -> None:
    route = Route()
    rows, fork = torch.tensor([8, 9]), torch.tensor([8, 9, 0, 1, 2])
    with route.on({"span": rows}, 10, {"span": (fork, 2)}):
        assert route.at("span", 1) is not None and route.at("span", 1).tolist() == [
            8,
            9,
        ]
        assert route.at("span", 2) is fork
        assert route.at("verify", 5) is None


def test_packages_are_checked(package: Path, tmp_path: Path) -> None:
    family = MobiusFamily()
    verified = family.verify(PackageRef(root=package))
    loaded = verified.details["package"].extensions
    assert sorted(loaded) == ["extract", "relation", "verify"]
    spec = family.describe(verified)
    assert sorted(spec.backbone.branch_adapters) == ["extract", "relation", "verify"]
    names = set(verified.details["package"].files)
    assert {f"extensions/verify/{n}" for n in ext.FILES} <= names
    copy = tmp_path / "copy"
    shutil.copytree(package, copy)
    count = copy / "extensions" / "count"
    shutil.copytree(copy / "extensions" / "verify", count)
    spec_path = count / "extension.json"
    spec_path.write_text(
        json.dumps(dict(json.loads(spec_path.read_text()), type="count", name="count"))
    )
    assert (
        "count"
        not in family.verify(PackageRef(root=copy)).details["package"].extensions
    )
    for field, value, match in (
        ("core_fingerprint", "0" * 64, "another core"),
        ("adapter_sha256", "0" * 64, "adapter_sha256"),
        ("heads_sha256", "0" * 64, "heads_sha256"),
        ("format", "d4-ext/0", "not a d4-ext/1 package"),
    ):
        path = copy / "extensions" / "extract" / "extension.json"
        saved = path.read_text()
        path.write_text(json.dumps(dict(json.loads(saved), **{field: value})))
        with pytest.raises(PackageError, match=match):
            family.verify(PackageRef(root=copy))
        path.write_text(saved)


def _reference_read(
    engine: Any,
    package: Path,
    item: Any,
    positions: list[int],
    heads: dict[str, torch.Tensor],
    spec: dict[str, Any],
    transform: dict[str, Any],
    fork_from: int | None = None,
) -> tuple[list[float], list[float] | None]:
    """One extension branch's row alone, its adapter added at its block's rows by forward hooks (the release's
    formula), and at the state's rows too from layer ``fork_from`` up (a forked package), read through the
    package's readout and pointer as ``mobius_ext_serve`` reads them.
    """
    adapter = load_file(
        str(package / "extensions" / item.extension / "adapter.safetensors")
    )
    scale = spec["adapter_spec"]["alpha"] / spec["adapter_spec"]["rank"]
    state = len(item.state.ids)
    hooks = []
    for name, module in engine.backbone.named_modules():
        if not isinstance(module, BranchLinear):
            continue
        a = adapter[f"text.{name}.lora_a"]
        b = adapter[f"text.{name}.lora_b"]
        forked = fork_from is not None and module.layer >= fork_from
        rows = torch.arange(0 if forked else state, len(item.ids))

        def add(
            _module: Any,
            inputs: Any,
            output: torch.Tensor,
            a: torch.Tensor = a,
            b: torch.Tensor = b,
            rows: torch.Tensor = rows,
        ) -> torch.Tensor:
            picked = inputs[0].index_select(0, rows).to(a.dtype)
            delta = F.linear(F.linear(picked, a), b) * scale
            return output.index_add(0, rows, delta.to(output.dtype))

        hooks.append(module.base.register_forward_hook(add))
    try:
        ids = torch.tensor([item.ids])
        with torch.inference_mode():
            hidden = engine.backbone.forward_rows(
                engine.backbone.embed(ids),
                torch.ones_like(ids),
                [state],
                torch.arange(len(item.ids))[None],
                False,
            )[0]
    finally:
        for hook in hooks:
            hook.remove()
    last = hidden[-1].float()
    logits = F.linear(last[None], heads["readout.weight"]) * transform["multiplier"]
    logits = torch.tanh(logits / transform["softcap"]) * transform["softcap"]
    if spec.get("temperature") is not None:
        logits = logits / spec["temperature"]
    probabilities = torch.softmax(logits[0, : len(item.keys)], -1).tolist()
    if not item.pointer:
        return probabilities, None
    states = F.normalize(hidden[positions].float(), dim=-1)
    question = F.normalize(last.expand(len(positions), -1), dim=-1)
    u, v = heads["pointer.U"], heads["pointer.V"]
    scores = heads["pointer.s"][0] * ((states @ u) * (question @ v)).sum(-1)
    scores = scores / math.sqrt(u.shape[1]) + heads["pointer.b"][0]
    return probabilities, torch.sigmoid(scores).tolist()


def test_extension_answers_equal_each_branch_alone(
    package: Path, runtime: Runtime
) -> None:
    """Every extension of a request answers in one forward with the core, each adapter on its own branches,
    as each branch's row alone answers with its adapter on its block (the remote code's pass per type).
    """
    body = {"state": STATE, "roles": ROLES, "questions": QUESTIONS}
    status, answered = call(runtime, body)
    assert status == 200, answered
    model = runtime.lookup(None).model
    prepared = mobius_media.prepare(STATE, QUESTIONS, None, ROLES, model.control_tokens)
    plan = model._plan(prepared, QUESTIONS, STATE)
    assert [g.kind for g in plan.extensions] == ["verify", "extract", "relation"]
    decision = json.loads((package / "decision_config.json").read_text())
    for group in plan.extensions:
        spec = json.loads(
            (package / "extensions" / group.kind / "extension.json").read_text()
        )
        heads = load_file(
            str(package / "extensions" / group.kind / "heads.safetensors")
        )
        reads = [
            _reference_read(
                model.engine_model,
                package,
                item,
                group.encoded.text.span_pos,
                heads,
                spec,
                decision["logit_transform"],
            )
            for item in plan.items[
                group.first : group.first + len(group.encoded.branches)
            ]
        ]
        preds = ext.predictions(
            group.kind, group.questions, group.encoded, reads, spec.get("decode")
        )
        got, spans, thresholds = ext.answers(
            group.kind, group.questions, preds, plan.body, plan.locate
        )
        for name, reference, found, threshold in zip(
            group.names, got, spans, thresholds, strict=True
        ):
            mine = answered["answers"][name]
            assert mine.keys() == reference.keys()
            for key, value in reference.items():
                if isinstance(value, float):
                    assert math.isclose(mine[key], value, abs_tol=1e-5), (name, key)
                elif isinstance(value, dict):
                    assert all(
                        math.isclose(mine[key][k], p, abs_tol=1e-5)
                        for k, p in value.items()
                    )
                else:
                    assert mine[key] == value, (name, key)
            assert answered.get("spans", {}).get(name) == found
            assert answered.get("thresholds", {}).get(name) == threshold
    assert answered["thresholds"]["grounded"] == 0.4
    assert answered["answers"]["link"]["relation"] in ("founded_by", "employer", "none")
    assert set(answered["answers"]["link"]["probabilities"]) == {
        "founded_by",
        "employer",
        "none",
    }


def test_extension_rows_read_the_state_without_the_header(runtime: Runtime) -> None:
    """The remote code renders extension branches with no core questions, so their state block has no header:
    a request with core questions reads two states, and its core answers do not move."""
    model = runtime.lookup(None).model
    prepared = mobius_media.prepare(STATE, QUESTIONS, None, ROLES, model.control_tokens)
    plan = model._plan(prepared, QUESTIONS, STATE)
    core = {item.state for item in plan.items if item.extension is None}
    extension = {item.state for item in plan.items if item.extension is not None}
    assert len(core) == 1 and len(extension) == 1
    (state,) = extension
    group = plan.extensions[0]
    row = model.encoder.row(describe(STATE), group.encoded.branches[0].question, [])
    assert (
        state.ids == tuple(row.ids[: row.state]) and state.ids != next(iter(core)).ids
    )
    assert state.reads == tuple(group.encoded.text.span_pos)
    chars = group.encoded.text.span_chars
    assert "".join(plan.body[a:b] for a, b in chars).replace(
        " ", ""
    ) == plan.body.replace(" ", "")
    core_only = {k: q for k, q in QUESTIONS.items() if q["type"] in ("choice", "noul")}
    _, alone = call(runtime, {"state": STATE, "roles": ROLES, "questions": core_only})
    _, mixed = call(runtime, {"state": STATE, "roles": ROLES, "questions": QUESTIONS})
    for name in core_only:
        for key, value in alone["answers"][name].items():
            if isinstance(value, float):
                assert math.isclose(mixed["answers"][name][key], value, abs_tol=1e-5)
            elif key != "probabilities":
                assert mixed["answers"][name][key] == value


def test_a_pdf_read_as_text_is_what_extension_questions_read(runtime: Runtime) -> None:
    """A PDF read as text adds no image, so the request's state is its placeholder: extension questions read the
    state text, which holds the PDF's text layer, and their spans map back to its page.
    """
    pytest.importorskip("pypdfium2")
    model = runtime.lookup(None).model
    questions = {"staff": QUESTIONS["staff"], "link": QUESTIONS["link"]}
    assets = {
        "<doc>": {"type": "pdf", "data_base64": pdf("Invoice 42"), "read": "text"}
    }
    prepared = mobius_media.prepare(
        "<doc>", questions, assets, None, model.control_tokens
    )
    plan = model._plan(prepared, questions, "<doc>")
    assert not prepared.visuals and plan.body == prepared.state.text
    assert "Invoice 42" in plan.body and "<doc>" not in plan.body
    assert plan.locate is not None
    status, answered = call(
        runtime, {"state": "<doc>", "questions": questions, "assets": assets}
    )
    assert status == 200 and set(answered["answers"]) == set(questions)


def test_a_pdf_read_as_text_keeps_its_amounts_whole(runtime: Runtime) -> None:
    """The text layer, the state text extension questions read and the page offsets their answers map back to hold
    each amount whole; read as images, a PDF has no text for an extract question."""
    pytest.importorskip("pypdfium2")
    line = "Total due $1,250.00 Discount (1,000.00) Tax 12.5% Units 12,345,678"
    data = pdf(line)
    assert mobius_media.pdf_text(base64.b64decode(data), 1) == line
    model = runtime.lookup(None).model
    total = {"type": "extract", "instructions": "The total", "value": "number"}
    prepared = mobius_media.prepare(
        "<doc>",
        {"total": total},
        {"<doc>": {"type": "pdf", "data_base64": data, "read": "text"}},
        None,
        model.control_tokens,
    )
    body = prepared.state.text
    for amount in ("$1,250.00", "(1,000.00)", "12.5%", "12,345,678"):
        at = body.index(amount)
        where = prepared.state.locate(at, at + len(amount))
        assert where is not None
        assert (where["text"], where["start"], where["asset"], where["page"]) == (
            amount,
            line.index(amount),
            "<doc>",
            1,
        )
    images = mobius_media.prepare(
        "<doc>",
        {"total": total},
        {"<doc>": {"type": "pdf", "data_base64": data, "read": "images"}},
        None,
        model.control_tokens,
    )
    assert images.errors["total"]["reason"] == "no_text"


def test_verify_marks_words_of_the_answer_only(runtime: Runtime) -> None:
    """The spec's grounding example, read with every state token unsupported: verify's spans are the answer's
    characters only, as its training marks them, never the context's."""
    state = {
        "context": "Marie Curie was born in Warsaw in 1867 and moved to Paris in 1891.",
        "answer": "Curie was born in Paris in 1867.",
    }
    roles = {"context": "context", "answer": "answer"}
    questions = {"grounded": {"type": "verify"}}
    model = runtime.lookup(None).model
    prepared = mobius_media.prepare(state, questions, None, roles, model.control_tokens)
    plan = model._plan(prepared, questions, state)
    (group,) = plan.extensions
    every = [1.0] * len(group.encoded.text.span_pos)
    reads = [
        ([0.1, 0.9], every if branch.pointer else None)
        for branch in group.encoded.branches
    ]
    preds = ext.predictions(group.kind, group.questions, group.encoded, reads, None)
    _, spans, _ = ext.answers(
        group.kind, group.questions, preds, plan.body, plan.locate
    )
    answer = state["answer"]
    assert spans == [
        [
            {
                "label": "unsupported",
                "text": answer,
                "start": 0,
                "end": len(answer),
                "key": "answer",
            }
        ]
    ]


def test_extension_questions_fail_alone(
    package: Path, runtime: Runtime, tmp_path: Path
) -> None:
    status, body = call(
        runtime, {"state": STATE, "questions": {"grounded": {"type": "verify"}}}
    )
    assert status == 400 and "parts_required" in json.dumps(body)
    questions = dict(QUESTIONS, pii={"type": "span", "criteria": {"person": None}})
    status, body = call(
        runtime, {"state": STATE, "roles": ROLES, "questions": questions}
    )
    assert status == 200
    assert body["answers"]["pii"]["reason"] == "type_unsupported"
    assert body["answers"]["grounded"]["type"] == "verify"
    copy = tmp_path / "no-relation"
    shutil.copytree(package, copy)
    shutil.rmtree(copy / "extensions" / "relation")
    other = Runtime(ServeConfig(models=(ModelConfig(model=str(copy), device="cpu"),)))
    other.start(background=False)
    try:
        status, body = call(
            other, {"state": STATE, "roles": ROLES, "questions": QUESTIONS}
        )
        assert status == 200
        assert body["answers"]["link"]["reason"] == "type_unsupported"
        _, full = call(
            runtime, {"state": STATE, "roles": ROLES, "questions": QUESTIONS}
        )
        # Without relation's rows the packed forward multiplies in other shapes: rounding only.
        mine, reference = body["answers"]["founded"], full["answers"]["founded"]
        assert mine.keys() == reference.keys()
        for key, value in reference.items():
            if isinstance(value, float):
                assert math.isclose(mine[key], value, abs_tol=1e-5), key
            else:
                assert mine[key] == value, key
    finally:
        other.stop()


SPAN_STATE = "Jane Roe founded Acme in Lyon in 1999, and Max Mustermann runs its Berlin office today."
SPAN_QUESTIONS: dict[str, Any] = {
    "who": {
        "type": "span",
        "instructions": "Find the people and companies.",
        "criteria": {"person": None, "company": "a business"},
    },
    "founded": QUESTIONS["founded"],
    "topic": QUESTIONS["topic"],
}
LAYERS = 4


@pytest.fixture(
    scope="module", params=[LAYERS, 2], ids=["fork-every-layer", "fork-top-2"]
)
def span_runtime(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
):
    package = write_extensions(
        write_fixture(tmp_path_factory.mktemp("mobius") / "mobius-span"),
        ("extract", "span"),
        fork=request.param,
    )
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield package, request.param, runtime
    runtime.stop()


def _same(mine: Any, reference: Any) -> bool:
    """Two reads (probabilities, and a pointer's token probabilities) within rounding."""
    if isinstance(mine, (list, tuple)):
        return len(mine) == len(reference) and all(
            _same(a, b) for a, b in zip(mine, reference, strict=True)
        )
    if mine is None or reference is None:
        return mine is reference
    return math.isclose(mine, reference, abs_tol=1e-5)


@pytest.mark.parametrize("blocks", [1, 3])
def test_a_split_request_reads_its_extensions_the_same(
    runtime: Runtime, blocks: int
) -> None:
    """Core questions, pointers and adapters over several forwards: each state encoded once and its reads kept."""
    model = runtime.lookup(None).model
    prepared = mobius_media.prepare(STATE, QUESTIONS, None, ROLES, model.control_tokens)
    items = list(model._plan(prepared, QUESTIONS, STATE).items)
    whole = model.run(items)
    longest = max(len(item.block) for item in items)
    budget = len(items[-1].state.ids) + blocks * longest
    split = model.context_split(items, budget)
    assert split is not None and len(split) > 1
    values: list[Any] = [None] * len(items)
    for indices, _ in split:
        for index, value in zip(
            indices, model.run([items[i] for i in indices]), strict=True
        ):
            values[index] = value
    assert all(_same(a, b) for a, b in zip(values, whole, strict=True))


def test_a_split_request_reads_a_forked_state_the_same(span_runtime: Any) -> None:
    """A forked type's states are its own encoding, kept apart from the plain one."""
    _, _, runtime = span_runtime
    model = runtime.lookup(None).model
    prepared = mobius_media.prepare(
        SPAN_STATE, SPAN_QUESTIONS, None, None, model.control_tokens
    )
    items = list(model._plan(prepared, SPAN_QUESTIONS, SPAN_STATE).items)
    whole = model.run(items)
    alone = [model.run([item])[0] for item in items]
    assert all(_same(a, b) for a, b in zip(alone, whole, strict=True))


def test_a_forked_span_answers_as_its_branches_alone(span_runtime: Any) -> None:
    """A forked span package's branches read their own encoding of the state, its adapter on the state's rows
    from layer L - K up, as each branch's row alone reads with the adapter there (the release's forked pass).
    """
    package, fork, runtime = span_runtime
    status, answered = call(runtime, {"state": SPAN_STATE, "questions": SPAN_QUESTIONS})
    assert status == 200, answered
    model = runtime.lookup(None).model
    prepared = mobius_media.prepare(
        SPAN_STATE, SPAN_QUESTIONS, None, None, model.control_tokens
    )
    plan = model._plan(prepared, SPAN_QUESTIONS, SPAN_STATE)
    (group,) = [g for g in plan.extensions if g.kind == "span"]
    items = plan.items[group.first : group.first + len(group.encoded.branches)]
    assert {item.state.fork for item in items} == {("span", LAYERS - fork)}
    extract = [item for item in plan.items if item.extension == "extract"]
    assert extract and all(item.state.fork is None for item in extract)
    spec = json.loads((package / "extensions" / "span" / "extension.json").read_text())
    heads = load_file(str(package / "extensions" / "span" / "heads.safetensors"))
    transform = json.loads((package / "decision_config.json").read_text())[
        "logit_transform"
    ]
    reads = [
        _reference_read(
            model.engine_model,
            package,
            item,
            group.encoded.text.span_pos,
            heads,
            spec,
            transform,
            fork_from=LAYERS - fork,
        )
        for item in items
    ]
    preds = ext.predictions("span", group.questions, group.encoded, reads, None)
    got, spans, thresholds = ext.answers(
        "span", group.questions, preds, plan.body, plan.locate
    )
    assert math.isclose(
        answered["answers"]["who"]["noul"], got[0]["noul"], abs_tol=1e-5
    )
    assert answered["answers"]["who"]["type"] == "span"
    assert answered["thresholds"]["who"] == thresholds[0] == 0.5
    mine = answered.get("spans", {}).get("who", [])
    assert [(s["label"], s["start"], s["end"], s["text"]) for s in mine] == [
        (s["label"], s["start"], s["end"], s["text"]) for s in spans[0]
    ]
    # The fork moves what the pointer reads: the same rows with the adapter on the blocks only read otherwise.
    pointed = next(k for k, item in enumerate(items) if item.pointer)
    unforked = _reference_read(
        model.engine_model,
        package,
        items[pointed],
        group.encoded.text.span_pos,
        heads,
        spec,
        transform,
    )
    assert unforked[1] != reads[pointed][1]


def test_a_forked_span_changes_no_other_answer(span_runtime: Any) -> None:
    _, _, runtime = span_runtime
    others = {k: q for k, q in SPAN_QUESTIONS.items() if q["type"] != "span"}
    _, alone = call(runtime, {"state": SPAN_STATE, "questions": others})
    _, mixed = call(runtime, {"state": SPAN_STATE, "questions": SPAN_QUESTIONS})
    for name in others:
        for key, value in alone["answers"][name].items():
            if isinstance(value, float):
                assert math.isclose(mixed["answers"][name][key], value, abs_tol=1e-5)
            elif key != "probabilities":
                assert mixed["answers"][name][key] == value


def test_a_span_on_an_object_state_keeps_the_parts_it_reads(span_runtime: Any) -> None:
    _, _, runtime = span_runtime
    state = {
        "note": "Call Jane Roe at Acme.",
        "reply": "Max Mustermann will call back.",
    }
    roles = {"note": "context", "reply": "answer"}
    question = {"who": SPAN_QUESTIONS["who"]}
    status, body = call(
        runtime, {"state": state, "roles": roles, "questions": question}
    )
    assert status == 200, body
    assert all(
        span.get("key") == "reply" for span in body.get("spans", {}).get("who", [])
    )


# Extract v2's registered decode (its extension.json).
EXTRACT_V2_DECODE = {
    "name": "l0.2+nw+u",
    "high": 0.2,
    "low": 0.2,
    "nw": True,
    "snap": "units",
}


@pytest.mark.parametrize(
    ("body", "chars", "probs", "kind", "text"),
    [
        # a number its tokens split at the comma, read whole
        (
            "It employs 1,250 people.",
            [
                (0, 2),
                (2, 10),
                (10, 11),
                (11, 12),
                (12, 13),
                (13, 16),
                (16, 23),
                (23, 24),
            ],
            [0.0, 0.0, 0.001, 0.9, 0.1, 0.05, 0.0, 0.0],
            "number",
            "1,250",
        ),
        # a run that starts inside a word, read as the whole word
        (
            "Visit Massachusetts today.",
            [(0, 5), (5, 10), (10, 19), (19, 25), (25, 26)],
            [0.0, 0.1, 0.9, 0.0, 0.0],
            "text",
            "Massachusetts",
        ),
        # a lone-space top token never wins
        (
            "Code A-58213 now",
            [(0, 4), (4, 5), (5, 12), (12, 16)],
            [0.0, 0.95, 0.6, 0.0],
            "text",
            "A-58213",
        ),
    ],
)
def test_extract_v2s_decode_reads_a_value_whole(
    body: str, chars: list, probs: list, kind: str, text: str
) -> None:
    req = SimpleNamespace(body=body, span_chars=chars)
    got = mobius_ext_release._value(
        mobius_ext_release.SP,
        mobius_values,
        probs,
        req,
        {"type": "extract", "value": kind, "locale": "en"},
        EXTRACT_V2_DECODE["low"],
        EXTRACT_V2_DECODE,
    )
    assert got["text"] == text


# A written number, the part of it the pointer's run reads, its locale, and what extract v2's decode reads: the
# first version's token run could stop inside a number (MOBIUS-1 read "1," of "1,250").
WRITTEN_NUMBERS = [
    ("It employs 1,250 people.", "1,", "en", "1,250", "1250"),
    ("Total 1,250.00 due", "1,", "en", "1,250.00", "1250.00"),
    ("A population of 12,345,678 people", "12,345,", "en", "12,345,678", "12345678"),
    ("Summe 1.250,00 fällig", "1.250", "de", "1.250,00", "1250.00"),
    ("Total due $1,250.00", "$1,", "en", "$1,250.00", "1250.00"),
    ("Summe €1.250,00 fällig", "€1.250,", "de", "€1.250,00", "1250.00"),
    ("Pay USD 1,250 now", "1,", "en", "1,250", "1250"),
    ("Net -1,250.50 this month", "-1,", "en", "-1,250.50", "-1250.50"),
    ("Net \u22121,250 this month", "1,", "en", "\u22121,250", "-1250"),
    ("Discount (1,000.00) applied", "(1,000", "en", "(1,000.00)", "-1000.00"),
    ("A rate of 12.5% a year", "12.", "en", "12.5%", "12.5"),
    ("Growth of 1,250% in a year", "1,250", "en", "1,250%", "1250"),
    # a range's dash is not a sign, and numbers a space parts stay apart
    ("Pages 10-15 of the report", "15", "en", "15", "15"),
    ("Rooms 12 345 in total", "12", "en", "12", "12"),
]


@pytest.mark.parametrize(("body", "read", "locale", "text", "value"), WRITTEN_NUMBERS)
def test_extract_v2s_decode_reads_a_written_number_whole(
    body: str, read: str, locale: str, text: str, value: str
) -> None:
    start = body.index(read)
    req = SimpleNamespace(body=body, span_chars=[(i, i + 1) for i in range(len(body))])
    probs = [0.9 if start <= i < start + len(read) else 0.0 for i in range(len(body))]
    got = mobius_ext_release._value(
        mobius_ext_release.SP,
        mobius_values,
        probs,
        req,
        {"type": "extract", "value": "number", "locale": locale},
        EXTRACT_V2_DECODE["low"],
        EXTRACT_V2_DECODE,
    )
    assert (got["text"], got["value"]) == (text, value)


def test_a_forked_extract_package_reads_its_own_state(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Extract v2 forks its top layers as span does: its branches read their own encoding of the state, and its
    package decodes with its registered decode."""
    package = write_extensions(
        write_fixture(tmp_path_factory.mktemp("mobius") / "mobius-extract-v2"),
        ("extract",),
        fork=2,
        fork_kinds=("extract",),
        extract_decode=EXTRACT_V2_DECODE,
    )
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    try:
        questions = {"staff": QUESTIONS["staff"]}
        status, answered = call(runtime, {"state": STATE, "questions": questions})
        assert status == 200, answered
        assert answered["answers"]["staff"]["type"] == "extract"
        model = runtime.lookup(None).model
        prepared = mobius_media.prepare(
            STATE, questions, None, None, model.control_tokens
        )
        plan = model._plan(prepared, questions, STATE)
        extract = [item for item in plan.items if item.extension == "extract"]
        assert extract and {item.state.fork for item in extract} == {
            ("extract", LAYERS - 2)
        }
    finally:
        runtime.stop()


def test_a_package_whose_fork_is_not_its_adapters_is_refused(
    span_runtime: Any, tmp_path: Path
) -> None:
    package, _, _ = span_runtime
    copy = tmp_path / "copy"
    shutil.copytree(package, copy)
    path = copy / "extensions" / "span" / "extension.json"
    spec = json.loads(path.read_text())
    spec["adapter_spec"]["fork"] = 0
    path.write_text(json.dumps(spec))
    with pytest.raises(PackageError, match="adapter's fork"):
        MobiusFamily().verify(PackageRef(root=copy))
