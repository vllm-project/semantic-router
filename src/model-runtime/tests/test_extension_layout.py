"""Where a ``d4-ext/2`` package's rows stand: preambles, the text a pointer reads, word units and token limits."""

from __future__ import annotations

import json

import pytest
from vllm_srun.errors import PackageError
from vllm_srun.families.mobius import mobius_ext_release as release
from vllm_srun.families.mobius import qwen_layout as layout
from vllm_srun.families.mobius.extension_layout import (
    Design,
    Units,
    place,
    unit_rows,
)
from vllm_srun.testing.mobius import QWEN_SPECIALS, answer_codes, write_tokenizer

STATE = {
    "context": 'Rosa Lind opened a "bike shop" in Porto.',
    "answer": 'Rosa opened the "shop" in Lisbon, twice.',
}
PAIRS = [
    {
        "type": "choice",
        "instructions": f"Which relation holds?\nHead: Rosa\nTail: {tail}",
        "criteria": {"owner": "owns it", "no_relation": None},
    }
    for tail in ("Porto", "Lisbon")
]
NOULS = [{"type": "noul", "instructions": text} for text in ("Is it?", "Where not?")]


@pytest.fixture(scope="module")
def encoder(tmp_path_factory) -> layout.Encoder:
    root = tmp_path_factory.mktemp("tokenizer")
    write_tokenizer(root, specials=QWEN_SPECIALS)
    return layout.Encoder(root / "tokenizer.json", answer_codes())


def text_of(encoder: layout.Encoder, ids) -> str:
    names = {index: token for token, index in encoder.added.items()}
    out, run = [], []
    for i in [*ids, None]:
        if i is not None and i not in names:
            run.append(i)
            continue
        symbols = "".join(encoder.text.id_to_token(t) for t in run)
        out.append(release_bytes(symbols))
        run = []
        out.append(names.get(i, ""))
    return "".join(out)


def release_bytes(symbols: str) -> str:
    from tokenizers import decoders

    return decoders.ByteLevel().decode([symbols]) if symbols else ""


def test_branches_behind_the_core_continue_its_own_state_block(encoder) -> None:
    core = [{"type": "noul", "instructions": "Is it a shop?"}]
    own = encoder(STATE, core)
    placed = place(
        encoder, STATE, NOULS, Design(pre="target", read="pre"), core, target="answer"
    )
    assert list(placed.state) == own.state
    row = text_of(encoder, [*placed.state, *placed.preamble, *placed.blocks[1]])
    want = "".join(layout.state_parts(STATE, core))
    want += "The answer again:\n" + json.dumps(STATE["answer"])[1:-1] + "\n\n"
    assert row == want + "".join(layout.question_parts(NOULS[1], encoder.codes))


def test_a_target_preamble_points_at_the_state_s_own_characters(encoder) -> None:
    placed = place(
        encoder, STATE, NOULS, Design(pre="target", read="pre"), target="answer"
    )
    units = placed.units
    body = layout.describe(STATE)
    assert units.body == body
    ((start, end),) = release.target_offsets(
        STATE, "answer", [(0, len(STATE["answer"]))]
    )
    assert units.chars[0][0] == start and units.chars[-1][1] == end
    front = [*placed.preamble]
    for row, (a, b) in zip(units.rows, units.chars, strict=True):
        assert text_of(encoder, [front[row]]) == body[a:b]
    for state, target in ((STATE, "reply"), ("text only", "answer")):
        with pytest.raises(ValueError, match="text to judge"):
            place(
                encoder, state, NOULS, Design(pre="target", read="pre"), target=target
            )


def test_pairs_stand_behind_one_list_of_types(encoder) -> None:
    placed = place(encoder, STATE, PAIRS, Design(pre="types"), points=False)
    front = text_of(encoder, placed.preamble)
    assert front.endswith(
        "Relation types, with their codes:\nA: owner: owns it\nB: no_relation\n\n"
    )
    for pair, block in zip(PAIRS, placed.blocks, strict=True):
        text = text_of(encoder, block)
        assert text.startswith(f"Question:\n{pair['instructions']}\n\n{layout.REPLY}")
        assert "owns it" not in text
    assert not placed.units.rows
    other = {**PAIRS[1], "criteria": {"friend": None, "no_relation": None}}
    with pytest.raises(ValueError, match="different types"):
        place(encoder, STATE, [PAIRS[0], other], Design(pre="types"))


@pytest.mark.parametrize("header", ["branches", "none"])
def test_a_read_of_its_own_may_list_every_question_that_shares_it(
    encoder, header
) -> None:
    listed = [*NOULS, *PAIRS]
    placed = place(encoder, STATE, NOULS, Design(8, header), listed=listed)
    text = text_of(encoder, placed.state)
    want = layout.header(listed) if header == "branches" else ""
    assert text.endswith(f"user\n{want}State:\n{layout.describe(STATE)}")
    read = "".join(text_of(encoder, [placed.state[i]]) for i in placed.units.rows)
    assert read == layout.describe(STATE)


def test_a_unit_is_read_at_its_last_letter_or_digit() -> None:
    body = "In Paris. Now"
    chars = [(0, 2), (2, 6), (6, 8), (8, 9), (9, 13)]  # "In", " Par", "is", ".", " Now"
    for read, rows in (
        ("last", [0, 2, 4]),
        ("first", [0, 1, 4]),
        ("edge", [0, 2, 3, 4]),
    ):
        unit_of, unit_row = unit_rows(body, chars, read)
        assert unit_row == rows, read
        assert unit_of == ([0, 1, 1, 2, 3] if read == "edge" else [0, 1, 1, 1, 2])


def test_white_space_takes_the_lower_of_its_neighbours() -> None:
    units = Units("a b  c", [0, 1, 2, 3, 4], [(0, 1)] * 5, [0, -1, 1, 1, -1], [0, 2])
    assert units.spread([0.9, 0.4]) == [0.9, 0.4, 0.4, 0.4, 0.0]
    assert units.reads == (0, 2)


@pytest.mark.parametrize(
    ("kind", "change", "match"),
    [
        ("span", {"head": "tagger"}, "pointer heads"),
        ("span", {"pre": "echo"}, "pre is not"),
        ("span", {"fork": 0}, "fork_k"),
        ("verify", {"pre": "types"}, "no types preamble"),
        ("verify", {"pre": ""}, "repeats its text"),
        ("relation", {"header": "branches"}, "header of its own"),
        ("relation", {"unit_read": "middle"}, "unit_read"),
    ],
)
def test_a_design_this_runtime_would_read_otherwise_is_refused(
    kind, change, match
) -> None:
    designs = {
        "span": {"fork": 8, "header": "branches", "read": "state"},
        "verify": {"fork": 0, "pre": "target", "read": "pre"},
        "relation": {"fork": 0, "pre": "types", "read": "state"},
    }
    spec = {
        "type": kind,
        "layout": layout.LAYOUT,
        "fork_k": designs[kind]["fork"],
        "design": {"header": "none", "head": "pointer", **designs[kind]},
    }
    assert Design.of("x", spec, 8).fork == designs[kind]["fork"]
    with pytest.raises(PackageError, match=match):
        Design.of("x", {**spec, "design": {**spec["design"], **change}}, 8)
    with pytest.raises(PackageError, match="layout"):
        Design.of("x", {**spec, "layout": "other/1"}, 8)
