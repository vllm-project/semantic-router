"""What the Vela 3.0 families (``vela3``, the d3 sizes ``vela3_d3``, the picos ``vela3_pico``) read the same way.

The package description's name, model text, a question's threshold override,
the trained presets, the wordings that mark a relation or evidence question,
the base UltraBERT tokenizer, the marker layout, the marker check and the
normalisation of a decision's state come from the same released code for every
Vela 3.0 package, so the families share them here rather than one importing
another's internals. The rows that replace a row whose full-input proof failed
(``isolate_strict``) are the runtime's rule, shared for the same reason.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, TypeVar

from ..errors import INVALID_QUESTION, PackageError, QuestionError
from ..registry.artifacts import package_file
from ..text import bounds
from .vela2.encoder_layout import MARKERS, EncoderLayout
from .vela2.layout import Tokens
from .vela2.request import Question

# Both families' package description.
CONFIG_FILE = "vela3_config.json"
PRESETS = ("pii", "halu")
# The span heads both families have: the router head only, never a broad one.
SPAN_HEADS = ("router",)
# The fields a preset question keeps; its instructions and labels are the preset's.
PRESET_KEPT = ("over", "threshold", "overflow", "require_full_input")
# vela3_encoder._REL_Q, character for character.
RELATION_WORDING = re.compile(
    r"\bspans? (?:are|is) the .+ (?:of|for)\b|\brelat(?:ed|ion|ions|es|ing)?\b|\b(?:head|tail)\b|\bstands? in\b"
    r"|\bwith respect to\b|\bcounterpart\b|\bsuch that\b|\brole of\b"
)
# vela3_encoder._EV_Q, character for character.
EVIDENCE_WORDING = re.compile(
    r"\b(?:evidence|support(?:s|ing|ed)?|cite[sd]?|citations?)\b"
)
TOKEN_CACHE = 8192


def normalize(text: Any) -> str:
    """Whitespace-normalised text (``vela3_encoder._norm``)."""
    return " ".join(str(text or "").split())


def tokens(root: Path) -> Tokens:
    """The base UltraBERT tokenizer without its added tokens: the layouts place BOS, EOS and the markers by ID, and
    text never creates any added token (a typed ``<|endoftext|>`` is read as its characters).
    """
    from tokenizers import Tokenizer

    data = json.loads((Path(root) / "tokenizer.json").read_text(encoding="utf-8"))
    data["added_tokens"] = []
    tokenizer = Tokenizer.from_str(json.dumps(data))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    cached = lru_cache(maxsize=TOKEN_CACHE)(
        lambda value: tuple(tokenizer.encode(value, add_special_tokens=False).ids)
    )
    return Tokens(
        encode=lambda value: tokenizer.encode(value, add_special_tokens=False),
        ids=lambda value: list(cached(value)) if value else [],
        tokenizer=tokenizer,
    )


# Code points no reader can see and no language spells a word with: the
# combining grapheme joiner, the Mongolian free variation selectors and the
# variation selectors (emoji presentation). Format characters (``Cf``: zero-width
# space, byte-order mark, bidi controls, soft hyphen) are dropped by category.
INVISIBLE = ((0x034F, 0x034F), (0x180B, 0x180D), (0xFE00, 0xFE0F))


def invisible(char: str) -> bool:
    """Whether ``char`` is a character the text is read without."""
    if unicodedata.category(char) == "Cf":
        return True
    point = ord(char)
    return any(low <= point <= high for low, high in INVISIBLE)


def normalize_state(text: str) -> str:
    """A decision's or router question's state in the form the model reads it.

    Compatibility forms are folded (``NFKC``: full-width letters, ligatures)
    and the characters a reader cannot see (`invisible`) are dropped, so
    padding a prompt with them cannot move its tokens.

    Every visible character stays as it is. Combining marks are not removed:
    in Japanese, Devanagari and Vietnamese a mark is part of the letter
    (``がっこう``, ``नमस्ते``, ``tiếng Việt``), so dropping marks would change the
    meaning of text the reports never call an attack. Case is kept for the
    same reason: an uppercase state is a state the references were measured
    on, and reading it folded changes their answers.
    """
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(char for char in normalized if not invisible(char))


def decision_state(
    tokens: Tokens, state: str, max_len: int, truncates: bool, folded: bool = True
) -> list[int] | None:
    """The first ``max_len + 1`` tokens of a decision's state, read only that far.

    The state is read in ``normalize_state``'s form unless ``folded`` is False,
    for a reader that shares the state's tokens with span questions and their
    character offsets (the pico's one pass). A decision fits its whole state,
    keeps the state's first tokens (``overflow: truncate``) or fails with
    ``max_length_exceeded``, so one token past the input tells a longer state
    from one that fits. ``None`` for a state certainly over the input when no
    decision ``truncates``: each of them fails, and the state is not read at
    all.
    """
    if folded:
        state = normalize_state(state)
    if not truncates and bounds.surely_over(tokens.tokenizer, state, max_len):
        return None
    need = max_len + 1
    return list(bounds.read(tokens.tokenizer, state, need).encoding.ids[:need])


class Asks(Protocol):
    """A valid question of a request, as each family's ``Asked`` holds it."""

    @property
    def question(self) -> Question: ...


A = TypeVar("A", bound=Asks)


def isolate_strict(members: Sequence[A]) -> list[list[A]]:
    """The rows to plan in place of a row whose full-input proof failed.

    One ``require_full_input`` question makes its whole row strict, so a
    released row is kept only while it fits. When it does not, its ordinary
    questions share a row again and each strict question gets a row of its
    own (Vela 2.0's rule, ``Vela2Family._plan_rows``): a strict question then
    fails only itself, and proves its coverage under its own schema. Empty
    for a row with one question or no strict one, which fails as planned.
    """
    strict = [entry for entry in members if entry.question.require_full_input]
    if not strict or len(members) == 1:
        return []
    ordinary = [entry for entry in members if not entry.question.require_full_input]
    return ([ordinary] if ordinary else []) + [[entry] for entry in strict]


def layout(config: Mapping[str, Any], window: int, overlap: int) -> EncoderLayout:
    """The Vela 2.0 marker layout of a package's ``config.json`` at one window."""
    return EncoderLayout(
        {
            "marker_ids": config["decision"]["marker_ids"],
            "bos_token_id": config["bos_token_id"],
            "eos_token_id": config["eos_token_id"],
            "pad_token_id": config["pad_token_id"],
            "max_length": window,
            "window_overlap": overlap,
        }
    )


def check_markers(config: Mapping[str, Any]) -> None:
    """Every marker a distinct row of the backbone's embedding table, so no input indexes past it."""
    vocab = config.get("vocab_size")
    if type(vocab) is not int or vocab <= 0:
        raise PackageError("config.json: vocab_size must be a positive integer")
    markers = config["decision"].get("marker_ids")
    if not isinstance(markers, dict) or set(markers) != set(MARKERS):
        raise PackageError(
            f"config.json: decision.marker_ids must name the markers {list(MARKERS)}"
        )
    wrong = sorted(
        name
        for name, value in markers.items()
        if type(value) is not int or not 0 <= value < vocab
    )
    if wrong:
        raise PackageError(
            f"config.json: decision.marker_ids {wrong} are not token IDs below vocab_size {vocab}"
        )
    if len(set(markers.values())) != len(markers):
        raise PackageError("config.json: decision.marker_ids must be distinct")


def invalid(message: str, reason: str | None = None) -> QuestionError:
    """An ``invalid_question`` error with its ``reason``."""
    return QuestionError(INVALID_QUESTION, message, reason=reason)


def config_file(value: Any, where: str) -> str:
    """A file ``vela3_config.json`` names at ``where``, as a file of the package."""
    return package_file(value, f"{CONFIG_FILE}: {where}")


def text(value: Any) -> str:
    """Model text: a string as it is, anything else as compact JSON (``ub_d3_common.text``)."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def threshold_of(question: dict[str, Any]) -> float | None:
    """A question's threshold override, ``None`` when it sets none."""
    threshold = question.get("threshold")
    if threshold is None:
        return None
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.0 <= threshold <= 1.0
    ):
        raise invalid("threshold must be a number in [0, 1]")
    return float(threshold)


def expand_preset(
    question: dict[str, Any], schemas: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """A preset question as the span question it names: the package's trained question and labels for it."""
    name = question["preset"]
    if name not in PRESETS or name not in schemas:
        raise invalid(f"preset must be one of {list(PRESETS)}", "preset_unknown")
    if set(question) - {"preset", "type", *PRESET_KEPT}:
        allowed = ", ".join(("preset", "type", *PRESET_KEPT))
        raise invalid(f"a preset question takes only {allowed}")
    if question.get("type") not in (None, "span"):
        raise invalid(f"preset {name} is a span question")
    schema = schemas[name]
    return {
        "type": "span",
        "instructions": schema["question"],
        "criteria": dict(schema["labels"]),
        **{key: question[key] for key in PRESET_KEPT if key in question},
    }
