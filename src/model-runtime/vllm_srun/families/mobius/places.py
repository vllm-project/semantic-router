"""Where an answer's text lies in an object state: inside one of its strings, and off JSON's escapes.

An object state reads as JSON, so a token of it may hold the ``n`` of a line
break together with the word behind it, or a full stop and the backslash of
the next escape, and a span of tokens starts or ends inside an escape. What a
caller gets is a place in one of their strings:

1. a span is cut to the string that holds most of it;
2. an edge inside an escape (``\\n``, ``\\"``, ``\\u00e9``) moves out of the span;
3. blanks go at both ends, line breaks and tabs written as escapes too, and a
   span that is left empty goes;
4. an extracted value is read from the string itself, not from its JSON text.

The code that trains the ``d4-ext/2`` packages scores places by the same rule
and cuts a text into the same ``sentences``.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import mobius_values

ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
BLANKS = frozenset({"\\n", "\\r", "\\t", "\\f", "\\b"})
# A sentence ends at a line break, behind an ideographic full stop or an exclamation or question mark, fullwidth ones
# too, or behind a full stop before white space or the end.
SENTENCE = re.compile(
    "[^\\n]*?(?:[\u3002\uff01\uff1f!?]|\\.(?=[ \\t\\r\\n]|\\Z)|\\n|\\Z)", re.DOTALL
)
WHITE = " \t\r\n"


def sentences(text: str) -> list[tuple[int, int]]:
    """Where each sentence of ``text`` starts and ends, without the white space around it."""
    found = []
    for match in SENTENCE.finditer(text):
        inner = match[0].strip(WHITE)
        if inner:
            start = match.start() + match[0].index(inner)
            found.append((start, start + len(inner)))
    return found


@dataclass
class Places:
    """The strings of a JSON text, as the ranges between their quotes, and its escapes."""

    body: str
    strings: list[tuple[int, int]] = field(init=False)
    # The escape around each position inside one; the blank ones' ends by their starts, and the reverse.
    inside: dict[int, tuple[int, int]] = field(default_factory=dict)
    blank_from: dict[int, int] = field(default_factory=dict)
    blank_to: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.strings = [match.span(1) for match in STRING.finditer(self.body)]
        for match in ESCAPE.finditer(self.body):
            first, last = match.span()
            for position in range(first + 1, last):
                self.inside[position] = (first, last)
            if match[0] in BLANKS:
                self.blank_from[first] = last
                self.blank_to[last] = first

    def kept(self, span: Sequence[int]) -> list[int] | None:
        """A span as a caller can use it (the module docstring), or None where nothing is left of it."""
        start, end = int(span[0]), int(span[1])
        body = self.body
        first, last = max(
            self.strings,
            key=lambda string: min(end, string[1]) - max(start, string[0]),
            default=(start, end),
        )
        start, end = max(start, first), min(end, last)
        if start in self.inside:
            start = self.inside[start][1]
        if end in self.inside:
            end = self.inside[end][0]
        while start < end and (start in self.blank_from or body[start].isspace()):
            start = self.blank_from.get(start, start + 1)
        while end > start and (end in self.blank_to or body[end - 1].isspace()):
            end = self.blank_to.get(end, end - 1)
        return [start, end] if end > start else None

    def all_kept(self, spans: Sequence[Sequence[int]]) -> list[list[int]]:
        found = (self.kept(span) for span in spans)
        return [span for span in found if span is not None]


def settle(
    preds: Mapping[int, dict[str, Any]],
    items: Sequence[Mapping[str, Any]],
    state: Any,
    body: str,
) -> None:
    """Moves every span of a request's predictions (``extensions.predictions``) to its place in an object ``state``,
    whose text is ``body``, and reads the extracted values there; a string state's stay.
    """
    if not isinstance(state, Mapping | list):
        return
    places = Places(body)
    for index, d in preds.items():
        if d.get("span"):
            _settle_value(d, items[index], places)
        elif d.get("spans"):
            d["spans"] = places.all_kept(d["spans"])
        for label in (d.get("labels") or {}).values():
            label["spans"] = places.all_kept(label["spans"])


def _settle_value(d: dict[str, Any], asked: Mapping[str, Any], places: Places) -> None:
    span = places.kept(d["span"])
    if span is None:
        for key in ("span", "text", "value"):
            d.pop(key, None)
        return
    text = places.body[slice(*span)]
    if span == list(d["span"]) and "\\" not in text:
        return
    # An escape that the caller's own text spells may stand there in half.
    with contextlib.suppress(ValueError):
        text = str(json.loads(f'"{text}"'))
    parsed = mobius_values.normalize(
        str(asked.get("value", "text")), text, asked.get("locale")
    )
    d.update(span=span, text=text, value=None if parsed is None else parsed["value"])
