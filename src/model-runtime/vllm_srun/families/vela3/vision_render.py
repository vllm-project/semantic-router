"""vela3-fast-vision decisions: the questions it answers and their input sequences, as ``uvb_core.decision_example`` builds them.

A question reads the image prefix (``<|endoftext|>`` and every request image's
Idefics3 tokens), ``"Input: " + state`` when the state is not blank,
``" Question: " + instructions``, then ``<|sep|>`` and ``" " + option`` per
option, and a final ``<|sep|>``. An added token typed in text reads as ``?``.
Each option's tokens are its span, in request order. Noul options are
``No / false`` and ``Yes / true``; a Choice option is ``"name: description"``
or its name. Nothing is truncated: a state over ``max_state_tokens`` or a
sequence over the backbone's positions fails with ``max_length_exceeded``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ...errors import MAX_LENGTH_EXCEEDED, QuestionError
from ...systemone import read_question
from ...text import bounds
from ..vela3_shared import invalid, text
from .vision_images import prompt

DECISION_TYPES = ("choice", "noul")
NOUL_NAMES = ("no", "yes")
NOUL_OPTIONS = ("No / false", "Yes / true")
# ``<|endoftext|>``, the whole prefix of a request without images.
NO_IMAGE_PREFIX = 0


class Encoder(Protocol):
    """Token IDs of a text, as the package's tokenizer gives them."""

    def encode(self, value: str, special: bool) -> list[int]:
        """``special``: with the tokenizer's template (the leading ``<|endoftext|>``)."""
        ...

    def surely_over(self, value: str, limit: int) -> bool:
        """Whether ``value`` certainly has more than ``limit`` tokens, decided without tokenizing it."""
        ...


class VisionTokenizer:
    """The package's ``tokenizer.json``, read without truncation or padding."""

    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self.backend = Tokenizer.from_file(str(path))
        self.backend.no_truncation()
        self.backend.no_padding()

    def encode(self, value: str, special: bool) -> list[int]:
        return list(self.backend.encode(value, add_special_tokens=special).ids)

    def surely_over(self, value: str, limit: int) -> bool:
        return bounds.surely_over(self.backend, value, limit)

    def token_id(self, token: str) -> int | None:
        found = self.backend.token_to_id(token)
        return None if found is None else int(found)

    def id_token(self, token_id: int) -> str | None:
        found = self.backend.id_to_token(token_id)
        return None if found is None else str(found)

    @property
    def base_vocab(self) -> int:
        return int(self.backend.get_vocab_size(with_added_tokens=False))


@dataclass(frozen=True)
class Specials:
    """The token IDs the sequences use: ``<|sep|>``, ``?`` and the first added token's ID."""

    sep: int
    question_mark: int
    base_vocab: int


@dataclass(frozen=True)
class DecisionQuestion:
    """One valid Choice or Noul question: its kind, instruction text and options (answer names and texts)."""

    kind: str
    instructions: str
    names: tuple[str, ...]
    options: tuple[str, ...]


@dataclass(frozen=True)
class Sequence:
    """One question's input IDs and each option's ``[start, end)`` span, in option order."""

    input_ids: list[int]
    spans: tuple[tuple[int, int], ...]


def read_decision(question: Any) -> DecisionQuestion:
    """Validate one question for the decision network; raises ``QuestionError(invalid_question)``."""
    if not isinstance(question, dict):
        raise invalid("a question must be an object")
    if question.get("preset") is not None:
        raise invalid("this model defines no presets", "preset_unknown")
    if question.get("type") not in DECISION_TYPES:
        raise invalid(
            f"this model answers {' and '.join(DECISION_TYPES)} questions",
            "type_unsupported",
        )
    parsed = read_question(question)
    names: tuple[str, ...]
    options: tuple[str, ...]
    if parsed.kind == "noul":
        if any(value is not None for value in parsed.criteria.values()):
            raise invalid(
                "this model reads only a noul question's instructions; remove the false and true descriptions"
            )
        names, options = NOUL_NAMES, NOUL_OPTIONS
    else:
        described = []
        for name, value in parsed.criteria.items():
            if value is not None and not isinstance(value, str):
                raise invalid("option descriptions must be text on this model")
            described.append(f"{name}: {value}" if value else name)
        names, options = tuple(parsed.criteria), tuple(described)
    instructions = question.get("instructions") or ""
    return DecisionQuestion(parsed.kind, text(instructions), names, options)


def state_text(state: Any) -> str:
    """The state as the package reads it: a string as it is, an empty value as nothing, else compact JSON."""
    if isinstance(state, str):
        return state
    return text(state) if state else ""


def text_ids(encoder: Encoder, specials: Specials, value: str) -> list[int]:
    """A text's IDs without the template; an added token typed in the text reads as ``?``."""
    return [
        specials.question_mark if token >= specials.base_vocab else token
        for token in encoder.encode(value, False)
    ]


def image_prefix(
    encoder: Encoder, grids: list[tuple[int, int]], image_seq_len: int
) -> list[int]:
    """The prefix every question of a request starts with: its images' tokens, in request order."""
    if not grids:
        return [NO_IMAGE_PREFIX]
    return encoder.encode(prompt(grids, image_seq_len), True)


def _too_long(what: str, count: int | None, limit: int) -> QuestionError:
    told = "more" if count is None else f"{count:,}"
    return QuestionError(
        MAX_LENGTH_EXCEEDED,
        f"{what} has {told} tokens; this model reads at most {limit:,} and never truncates",
        reason="question_tokens",
    )


def state_ids(
    encoder: Encoder, specials: Specials, state: str, limit: int
) -> list[int]:
    """``"Input: " + state`` as IDs, empty for a blank state; ``max_length_exceeded`` over ``limit`` tokens."""
    stripped = state.strip()
    if not stripped:
        return []
    framed = "Input: " + stripped
    if encoder.surely_over(framed, limit):
        raise _too_long("the state", None, limit)
    ids = text_ids(encoder, specials, framed)
    if len(ids) > limit:
        raise _too_long("the state", len(ids), limit)
    return ids


def sequence(
    encoder: Encoder,
    specials: Specials,
    prefix: list[int],
    state: list[int],
    question: DecisionQuestion,
    limit: int,
) -> Sequence:
    """One question's sequence over a request's prefix and state; ``max_length_exceeded`` over ``limit``."""
    ids = [
        *prefix,
        *state,
        *text_ids(encoder, specials, " Question: " + question.instructions.strip()),
    ]
    spans = []
    for option in question.options:
        ids.append(specials.sep)
        start = len(ids)
        ids.extend(text_ids(encoder, specials, " " + option))
        spans.append((start, len(ids)))
    ids.append(specials.sep)
    if len(ids) > limit:
        raise _too_long("the question's input", len(ids), limit)
    return Sequence(ids, tuple(spans))
