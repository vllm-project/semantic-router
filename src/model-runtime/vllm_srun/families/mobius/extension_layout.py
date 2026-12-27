"""Where the rows of a ``d4-ext/2`` package stand: segments behind a state (``engines/native/models/segments.py``).

A package's questions become core-type branches, as every extension's do
(``extensions.plan_of``). Its ``design`` says what they continue from:

- ``fork`` 0: the core's own read of the state, whose header lists the
  request's core questions; the adapter acts on the package's own rows only.
  Without core questions, or where the core's state shows images, that is a
  read of the state's text without a header, shared by every such package;
- ``fork`` over 0: a read of its own, the adapter in its top ``fork`` layers,
  shared by every package with the same adapter and design. With ``header``
  ``branches`` it lists all their branch questions, in request order.

``pre`` puts a preamble behind the state, once a request, that every branch
continues from: ``types``, a relation request's list of types, so that a pair
is its two names only; ``target``, the part of the state a verify question
judges, once more. A pointer reads one token per word unit
(``mobius_ext_spandecode.units``), of the state's text or, with ``read``
``pre``, of the preamble's copy. The delta-rule layers look left only, so the
token is the unit's last one with a letter or digit (``unit_read`` ``last``);
``edge`` makes the marks that end a word units of their own; ``first`` is the
unit's first token. White space between units takes the lower probability of
its neighbours (``spread``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ...errors import PackageError
from . import mobius_ext_release as R
from . import qwen_layout as layout

FORMAT = "d4-ext/2"
HEADERS = ("branches", "none")
PREAMBLES = ("", "types", "target")
UNIT_READS = ("last", "first", "edge")
# The types with a pointer over a text.
POINTING = ("extract", "span", "verify")
TYPES_TITLE = "Relation types, with their codes:"
TARGET_TITLE = "The {part} again:"


@dataclass(frozen=True)
class Design:
    """What a package's ``design`` says about its rows (the module docstring)."""

    fork: int = 0
    header: str = "none"
    pre: str = ""
    read: str = "state"
    unit_read: str = "last"
    # Of a box package: a smaller image is read at about this many pixels (``qwen_images.Zoom``).
    min_pixels: int = 0

    @classmethod
    def of(cls, name: str, spec: Mapping[str, Any], layers: int) -> Design:
        """The design of ``extension.json``, refused where this runtime would read the package otherwise than its
        training did."""
        value = spec.get("design")
        if not isinstance(value, Mapping):
            raise PackageError(f"extensions/{name}: a {FORMAT} package needs a design")
        if spec.get("layout") != layout.LAYOUT:
            raise PackageError(
                f"extensions/{name} reads the {spec.get('layout')} layout, not {layout.LAYOUT}"
            )
        fork = value.get("fork", 0)
        design = cls(
            fork=fork if isinstance(fork, int) else -1,
            header=str(value.get("header", "none")),
            pre=str(value.get("pre") or ""),
            read=str(value.get("read", "state")),
            unit_read=str(value.get("unit_read", "last")),
            min_pixels=int(value.get("min_pixels") or 0),
        )
        kind = spec.get("type")
        for field_, allowed in (
            ("header", HEADERS),
            ("pre", PREAMBLES),
            ("read", ("state", "pre")),
            ("unit_read", UNIT_READS),
        ):
            if getattr(design, field_) not in allowed:
                raise PackageError(
                    f"extensions/{name}: its design's {field_} is not one of {allowed}"
                )
        if value.get("head", "pointer") != "pointer" or value.get("taps"):
            raise PackageError(f"extensions/{name}: only pointer heads are read")
        if not 0 <= design.fork <= layers or design.fork != int(
            spec.get("fork_k") or 0
        ):
            raise PackageError(
                f"extensions/{name}: its design's fork is not fork_k, 0 to {layers}"
            )
        if design.header != "none" and not design.fork:
            raise PackageError(
                f"extensions/{name}: only a read of its own has a header of its own"
            )
        needs = {"types": "relation", "target": "verify"}
        if design.pre and kind != needs[design.pre]:
            raise PackageError(
                f"extensions/{name}: a {kind} package has no {design.pre} preamble"
            )
        if (design.read == "pre") != (design.pre == "target"):
            raise PackageError(
                f"extensions/{name}: a pointer reads the preamble that repeats its text"
            )
        if kind in POINTING and not design.fork and design.read == "state":
            raise PackageError(
                f"extensions/{name}: a pointer reads no text of the core's own read"
            )
        return design


@dataclass
class Units:
    """The text a pointer reads, and how its rows' probabilities reach every token of it."""

    body: str
    # The text's tokens: positions in their segment, and characters in ``body``.
    rows: list[int] = field(default_factory=list)
    chars: list[tuple[int, int]] = field(default_factory=list)
    # Each token's word unit (-1: none), and each unit's token, an index into ``rows``.
    unit_of: list[int] = field(default_factory=list)
    unit_row: list[int] = field(default_factory=list)

    @property
    def reads(self) -> tuple[int, ...]:
        """The positions the pointer reads, one per unit."""
        return tuple(self.rows[token] for token in self.unit_row)

    def spread(self, probabilities: Sequence[float]) -> list[float]:
        """Per token its unit's probability; a token between units takes the lower of its neighbours'."""
        own = [probabilities[u] if u >= 0 else None for u in self.unit_of]
        after, following = 0.0, [0.0] * len(own)
        for index in range(len(own) - 1, -1, -1):
            following[index] = after
            value = own[index]
            after = after if value is None else value
        before, out = 0.0, []
        for index, value in enumerate(own):
            before = before if value is None else value
            out.append(min(before, following[index]) if value is None else value)
        return out


@dataclass
class Placed:
    """One shared pass of a request: the state its branches stand behind, their preamble, and their blocks."""

    state: tuple[int, ...]
    preamble: tuple[int, ...]
    blocks: list[tuple[int, ...]]
    units: Units


def shown(state: Any) -> str:
    """The state's text as the prompt shows it."""
    return layout.EMPTY_STATE if state in (None, "") else layout.describe(state)


def _split(offsets: Sequence[tuple[int, int]], end: int) -> int:
    """How many tokens lie wholly before character ``end``."""
    return next((i for i, (_, stop) in enumerate(offsets) if stop > end), len(offsets))


def _tokens_in(
    offsets: Sequence[tuple[int, int]], start: int, end: int
) -> tuple[list[int], list[tuple[int, int]]]:
    """The tokens wholly inside the characters [start, end), and their characters from ``start`` on."""
    found = [
        (i, (a - start, b - start))
        for i, (a, b) in enumerate(offsets)
        if a >= start and a < b <= end
    ]
    return [i for i, _ in found], [chars for _, chars in found]


def unit_rows(
    body: str, chars: Sequence[tuple[int, int]], read: str
) -> tuple[list[int], list[int]]:
    """(each token's word unit or -1, each unit's token to read) of a text's tokens."""
    unit_of, first = R.word_units(body, chars)
    if read == "first":
        return unit_of, first
    # A unit keeps the full stop or hyphen after its word ("Paris."): its letters are what a span holds.
    letters = [any(c.isalnum() for c in body[a:b]) for a, b in chars]
    if read == "edge":
        ends = {u: k for k, u in enumerate(unit_of) if u >= 0 and letters[k]}
        out = [-1] * len(unit_of)
        rows: list[int] = []
        seen: dict[int, int] = {}
        for k, u in enumerate(unit_of):
            if u < 0:
                continue
            if (u in ends and k > ends[u]) or u not in seen:
                seen.setdefault(u, len(rows))
                out[k] = len(rows)
                rows.append(k if k > ends.get(u, k) else ends.get(u, k))
            else:
                out[k] = seen[u]
        return out, rows
    last = list(first)
    for k, u in enumerate(unit_of):
        if u >= 0 and (letters[k] or not letters[last[u]]):
            last[u] = k
    return unit_of, last


def _state_units(
    body: str, offsets: Sequence[tuple[int, int]], end: int, read: str
) -> Units:
    """The units of the state's text, which ends before character ``end`` of its prompt."""
    units = Units(body)
    units.rows, units.chars = _tokens_in(offsets, end - len(body), end)
    units.unit_of, units.unit_row = unit_rows(body, units.chars, read)
    return units


def place(
    encoder: layout.Encoder,
    state: Any,
    questions: Sequence[dict[str, Any]],
    design: Design,
    core: Sequence[dict[str, Any]] = (),
    listed: Sequence[dict[str, Any]] | None = None,
    target: str | None = None,
    points: bool = True,
) -> Placed:
    """Branch ``questions`` over ``state`` as ``design`` lays them out.

    ``core`` lists the core questions of the state the branches continue from,
    where that is the core's own; ``listed`` the questions a read of its own
    names in its header (all that share it; else ``questions``); ``target`` the
    state's part a ``target`` preamble repeats. ``points`` says whether a
    branch points, which is what the text's units are for.
    """
    body = shown(state)
    parts = layout.state_parts(state, core)
    if design.fork:
        head = (
            layout.header(questions if listed is None else listed)
            if design.header == "branches"
            else ""
        )
        parts = layout.state_parts(state, ())
        parts = [*parts[:-1], head + parts[-1]]
    preamble, part = "", (0, len(body))
    if design.pre == "types":
        lists = {json.dumps(q["criteria"]) for q in questions}
        if len(lists) != 1:
            raise ValueError("the pairs of one request ask about different types")
        _, texts = layout.options(questions[0])
        if len(texts) > len(encoder.codes):
            raise ValueError(f"a relation has at most {len(encoder.codes)} types")
        lines = [f"{c}: {t}" for c, t in zip(encoder.codes, texts, strict=False)]
        preamble = "\n".join([TYPES_TITLE, *lines]) + "\n\n"
        blocks = [
            [
                f"Question:\n{layout.describe(q['instructions'])}\n\n{layout.REPLY}",
                *layout.GENERATION,
            ]
            for q in questions
        ]
    else:
        blocks = [layout.question_parts(q, encoder.codes) for q in questions]
    title = ""
    if design.pre == "target":
        if (
            not isinstance(state, Mapping)
            or target is None
            or not isinstance(state.get(target), str)
        ):
            raise ValueError(
                f"the state is no object with the text to judge under {target!r}"
            )
        ((start, end),) = R.target_offsets(state, target, [(0, len(state[target]))])
        part = (start, end)
        title = TARGET_TITLE.format(part=target) + "\n"
        preamble = f"{title}{body[start:end]}\n\n"
    runs = [parts, *blocks, *([[preamble]] if preamble else [])]
    (ids, offsets), *rest = encoder._encode(runs)
    text_end = sum(map(len, parts)) - 2
    cut = _split(offsets, text_end)
    # The blank line that closes the state opens the preamble, or every block.
    lead = ids[cut:]
    units = Units(body)
    front: list[int] = []
    if preamble:
        (own, own_offsets) = rest.pop()
        front = lead + own
        if points and design.read == "pre":
            rows, chars = _tokens_in(
                own_offsets, len(title), len(title) + part[1] - part[0]
            )
            units.rows = [len(lead) + row for row in rows]
            units.chars = [(a + part[0], b + part[0]) for a, b in chars]
    if points and design.read == "state":
        # The types that share the read share its text's units.
        shared = getattr(encoder, "once", lambda _, make: make())
        units = shared(
            ("units", design.unit_read, text_end, tuple(ids[:cut])),
            lambda: _state_units(body, offsets[:cut], text_end, design.unit_read),
        )
    else:
        units.unit_of, units.unit_row = unit_rows(body, units.chars, design.unit_read)
    return Placed(
        tuple(ids[:cut]),
        tuple(front),
        [tuple(block if preamble else lead + block) for block, _ in rest],
        units,
    )
