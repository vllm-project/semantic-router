"""Places in an object state (``families/mobius/places.py``): inside one of its strings, and off JSON's escapes."""

from __future__ import annotations

import json

import pytest
from vllm_srun.families.mobius import extensions as ext
from vllm_srun.families.mobius.places import Places, sentences, settle

TEXT = 'Carrier:\nLópez "B.V."\nPath C:\\new\tend \n'
BODY = json.dumps({"document": TEXT}, ensure_ascii=False)


def at(body: str, part: str) -> list[int]:
    return [body.index(part), body.index(part) + len(part)]


@pytest.mark.parametrize(
    ("found", "kept"),
    [
        ("nLópez", "López"),
        ("\\nLópez", "López"),
        ('López \\"B.V.\\"\\', 'López \\"B.V.\\"'),
        ('López \\"B.V.\\"\\n', 'López \\"B.V.\\"'),
        ("\\\\new", "\\\\new"),
        ("end \\n", "end"),
        ("\\n", None),
    ],
)
def test_a_span_keeps_off_the_escapes_at_its_ends(found, kept):
    span = Places(BODY).kept(at(BODY, found))
    assert (None if span is None else BODY[slice(*span)]) == kept


def test_a_span_stays_in_the_string_that_holds_most_of_it():
    body = json.dumps({"from": "Ana", "note": "Call Bo."})
    spans = [
        [body.index("Bo."), len(body)],
        [body.index(': "Ana'), body.index("Ana") + 4],
    ]
    assert [body[slice(*s)] for s in Places(body).all_kept(spans)] == ["Bo.", "Ana"]


def test_an_extracted_value_is_read_from_the_callers_string():
    found = at(BODY, 'López \\"B.V.\\"\\')
    preds = {0: {"p_found": 0.9, "span": found, "text": "?", "value": "?"}}
    settle(preds, [{"type": "extract", "value": "text"}], {"document": TEXT}, BODY)
    assert preds[0]["text"] == preds[0]["value"] == 'López "B.V."'
    assert BODY[slice(*preds[0]["span"])] == 'López \\"B.V.\\"'
    blank = {0: {"p_found": 0.9, "span": at(BODY, "\\n"), "text": "?", "value": "?"}}
    settle(blank, [{"type": "extract"}], {"document": TEXT}, BODY)
    assert blank == {0: {"p_found": 0.9}}


def test_a_string_state_keeps_every_place():
    preds = {
        0: {"spans": [[0, 2]]},
        1: {"labels": {"a": {"p": 0.9, "spans": [[1, 3]]}}},
    }
    settle(preds, [{}, {}], "Ab c", "Ab c")
    assert preds[0]["spans"] == [[0, 2]]
    assert preds[1]["labels"]["a"]["spans"] == [[1, 3]]


def test_a_sentence_ends_at_a_line_break_a_mark_or_a_full_stop_before_space():
    text = "It costs 3.5 EUR.  Paid!\n\n 他来了。走了 e.g. this"
    assert [text[a:b] for a, b in sentences(text)] == [
        "It costs 3.5 EUR.",
        "Paid!",
        "他来了。",
        "走了 e.g.",
        "this",
    ]
    assert sentences(" \n ") == []


ANSWER = 'Paid in May.\nShe said "no" twice. Done.'
STATE = {"context": "c", "answer": ANSWER}
JUDGED = json.dumps(STATE, ensure_ascii=False)
WORDS = ["Paid", "May", "said", "twice", "Done"]


@pytest.mark.parametrize(
    ("supported", "marking", "words", "threshold", "as_marked", "consistent"),
    [
        # Supported, yet marked; not supported, yet nothing marked at all; both agree.
        (0.9, 0.8, [0.1, 0.9, 0.1, 0.1, 0.1], 0.5, ["May"], []),
        (0.2, 0.3, [0.1, 0.9, 0.1, 0.1, 0.1], 0.5, [], ["May"]),
        (0.2, 0.8, [0.1, 0.1, 0.1, 0.1, 0.7], 0.5, ["Done"], ["Done"]),
        # No word reaches the decode's 0.6: the sentence of the most doubted one, as the state's JSON spells it.
        (0.2, 0.3, [0.1, 0.1, 0.4, 0.5, 0.2], 0.5, [], ['She said \\"no\\" twice.']),
        # The caller's own threshold decides what counts as supported.
        (0.7, 0.8, [0.9, 0.1, 0.1, 0.1, 0.1], 0.8, ["Paid"], ["Paid"]),
        (0.7, 0.3, [0.9, 0.1, 0.1, 0.1, 0.1], 0.8, [], ["Paid"]),
    ],
)
def test_a_verifys_marks_follow_its_decision_where_the_package_says_so(
    supported, marking, words, threshold, as_marked, consistent
):
    chars = [tuple(at(JUDGED, word)) for word in WORDS]
    text = ext.StateText(JUDGED, list(range(len(WORDS))), chars)
    branches = [
        ext.Branch(0, kind, None, {}, [], 2, kind == "unsupported")
        for kind in ("supported", "unsupported")
    ]
    units = ext.Units(JUDGED, list(range(len(WORDS))), chars, list(range(len(WORDS))))
    encoded = ext.Encoded(branches, (), text, STATE, units)
    asked = [{"type": "verify", "target": "answer", "threshold": threshold}]
    reads = [([1 - supported, supported], None), ([1 - marking, marking], words)]
    for returns, want in (("as_marked", as_marked), ("consistent", consistent)):
        found = ext.predictions(
            "verify", asked, encoded, reads, {"high": 0.6, "low": 0.6}, returns
        )
        assert [JUDGED[slice(*span)] for span in found[0]["spans"]] == want
        assert set(found[0]) == {"p_supported", "p_unsupported_spans", "spans"}


@pytest.mark.parametrize(
    ("asked", "gates", "want"),
    [
        ({"threshold": 0.5}, True, {"day": ["May"], "deed": []}),
        ({"threshold": 0.2}, True, {"day": ["May"], "deed": ["said"]}),
        ({"threshold": 0.95}, True, {"day": [], "deed": []}),
        # None sent: the package's own, which is 0.5. MOBIUS-1's packages read no other.
        ({}, True, {"day": ["May"], "deed": []}),
        ({"threshold": 0.95}, False, {"day": ["May"], "deed": []}),
    ],
)
def test_a_span_questions_threshold_replaces_the_packages(asked, gates, want):
    chars = [tuple(at(JUDGED, word)) for word in WORDS]
    text = ext.StateText(JUDGED, list(range(len(WORDS))), chars)
    branches = [
        ext.Branch(0, "label", label, {}, [], 2, True) for label in ("day", "deed")
    ]
    units = ext.Units(JUDGED, list(range(len(WORDS))), chars, list(range(len(WORDS))))
    encoded = ext.Encoded(branches, (), text, STATE, units)
    question = {"type": "span", "criteria": {"day": None, "deed": None}, **asked}
    reads = [
        ([0.1, 0.9], [0.1, 0.9, 0.1, 0.1, 0.1]),
        ([0.7, 0.3], [0.1, 0.1, 0.8, 0.1, 0.1]),
    ]
    found = ext.predictions(
        "span", [question], encoded, reads, {"high": 0.5, "low": 0.5}, gates=gates
    )
    labels = found[0]["labels"]
    got = {k: [JUDGED[slice(*s)] for s in v["spans"]] for k, v in labels.items()}
    assert got == want


def test_a_package_may_ask_for_another_probability():
    assert ext.span_gate({}, None) == ext.span_gate({}, {"gate": None}) == 0.5
    assert ext.span_gate({}, {"gate": 0.3}) == 0.3
    assert ext.span_gate({"threshold": 0.7}, {"gate": 0.3}) == 0.7


def test_a_packages_gate_reaches_a_question_without_a_threshold():
    asked = {"type": "span", "criteria": {"name": None}}
    spec = {"design": {"fork": 0}, "decode": {"gate": 0.3}}

    def threshold(asked, spec):
        return ext.question("span", asked, lambda role: [], spec)["threshold"]

    assert threshold(asked, spec) == 0.3
    assert threshold({**asked, "threshold": 0.7}, spec) == 0.7
    assert threshold(asked, {**spec, "decode": {"gate": None}}) == 0.5
    # A package of the first format keeps the threshold it was released with.
    assert threshold(asked, {"decode": {"gate": 0.3}}) == 0.5
