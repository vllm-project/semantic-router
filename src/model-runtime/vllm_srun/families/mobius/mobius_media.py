"""MOBIUS media: the shared preprocessing of a ``mobius/1.0`` request (the spec's section 9).

One file, the same bytes in the mobius-1 remote code, the vLLM-SR model runtime and the API,
so all three read a request's state and assets the same way. It imports nothing from any of
them; its own imports are the standard library, NumPy, Pillow, pypdfium2 (PDFs only, pinned at
``PYPDFIUM2``) and OpenCV (videos only).

A request is System One's standard form with vLLM-SR's 5.0 extensions: a state (a string, an
object or an array), ``roles`` naming an object's user, context and answer keys, ``assets`` as
the reference map ``{reference: {type, format?, data_base64}}`` placed by placeholders, and
named questions. ``prepare(state, questions, assets, roles, control_tokens)`` checks it and
returns a ``Prepared``:

- ``visuals``: the images read in front of the state, in the order of their uses: an image; a
  video's frames; a PDF's rendered pages. Each is upright RGB, capped at the board's 1,638,400
  pixels (video frames at 200,704); the model's own processor resizes and normalises them.
- ``state``: the state text the model reads (``StateText``): a string as it is, an object or an
  array as ``json.dumps(state, ensure_ascii=False)``, every placeholder replaced by its asset's
  text: ``[image k]``, a video's line, or a PDF's text layer as ``[Page p of n]`` blocks.
  ``StateText.locate`` maps a span of that text back to the string it came from: the string
  state, an object's key, or a PDF page (with the page area its characters cover).
- ``questions``: the questions as read (a box's reference to its target replaced by its label).
- ``targets``: the asset each box and track question reads.
- ``errors``: the question errors found here (fields, targets, control tokens), as answers.

Request errors raise ``MediaError`` (a ``ValueError``: ``code``, ``reason``, ``message``,
``limit``, ``status``). Nothing is truncated or dropped silently.
"""

from __future__ import annotations

import base64
import binascii
import ctypes
import functools
import io
import json
import math
import os
import re
import tempfile
import warnings
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

VERSION = "mobius-media/1.0"
PYPDFIUM2 = "5.16.0"

ROLES = ("user", "context", "answer")
ASSET_TYPES = ("image", "video", "pdf")
PDF_READS = ("both", "images", "text")
TRACK_RATES = (1, 2)
VALUE_TYPES = ("text", "number", "date")
CORE_TYPES = ("noul", "choice", "score", "set")
EXTENSION_TYPES = ("box", "track", "span", "extract", "verify", "relation")
TYPES = CORE_TYPES + EXTENSION_TYPES
TEXT_TYPES = ("span", "extract", "verify", "relation")
# The fields each type takes besides ``type`` and ``require_full_input`` (5.0's and 1.0's).
FIELDS = {
    "noul": ("instructions", "criteria"),
    "choice": ("instructions", "criteria"),
    "score": ("instructions", "criteria"),
    "set": ("instructions", "criteria", "threshold"),
    "box": ("instructions", "at"),
    "track": ("instructions", "rate"),
    "span": ("instructions", "criteria", "over", "threshold"),
    "extract": ("instructions", "value", "locale", "over"),
    "verify": ("threshold",),
    "relation": ("head", "tail", "over"),
}
# 5.0 fields mobius-1 does not answer (``head`` names a relation's entity instead).
REFUSED_FIELDS = ("preset", "decision_adapter", "overflow")

MAX_QUESTIONS = 128
MAX_OPTIONS = 255
MAX_LEVELS = 10
MAX_REFERENCE_BYTES = 1024
MAX_REFERENCES_BYTES = 65536
MAX_ASSET_BYTES = 32 << 20
MAX_SOURCE_PIXELS = 50_000_000
# The board's cap for every image (the Jev kit's ``fit``), and a video frame's (448 x 448).
IMAGE_PIXELS = 1_638_400
FRAME_PIXELS = 200_704
MAX_VISUALS = 64
MAX_PDF_PAGES = 50
MAX_VIDEO_SECONDS = 600.0
# The state reads a video's frames at 2 a second (a pair per moment), at most 32.
VIDEO_FPS = 2
MAX_STATE_FRAMES = 32
PAIR = 2
# A rendered PDF page's longer side before the image cap, in pixels.
PDF_LONG_SIDE = 1280
SOURCE_FPS = (0.1, 1000.0)
IMAGE_LABEL = "[image {k}]"
PAGES_LABEL = "[pages {first} to {last}]"
PAGE_LABEL = "[page {first}]"
PAGE_HEADER = "[Page {page} of {pages}]"
NO_TEXT = "(no text layer)"
STATUS = {
    "invalid_request": 400,
    "request_too_large": 413,
    "unsupported_media_type": 415,
}

_CANDIDATE = re.compile(r"<\|[^<>|\s]{1,128}\|>")
_ESCAPED = re.compile(r'["\\\x00-\x1f]')
_PDF_CONTROLS = frozenset({0x2, 0x3, 0x93, 0x94, 0x96, 0x97, 0x98, 0xFFFE})

_Pieces = list[tuple[str, "tuple[str, int] | None"]]


class MediaError(ValueError):
    """A request error (the spec's section 6): ``code``, a fixed ``reason``, a message, and the
    ``limit`` the reason names when one was broken."""

    def __init__(
        self, code: str, reason: str, message: str, limit: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.reason = reason
        self.message = message
        self.limit = limit

    @property
    def status(self) -> int:
        return STATUS[self.code]


def _invalid(reason: str, message: str, limit: int | None = None) -> MediaError:
    return MediaError("invalid_request", reason, message, limit)


def _too_large(reason: str, message: str, limit: int | None = None) -> MediaError:
    return MediaError("request_too_large", reason, message, limit)


def _unsupported(reason: str, message: str) -> MediaError:
    return MediaError("unsupported_media_type", reason, message)


def question_error(
    kind: Any, reason: str, message: str, error: str = "invalid_question"
) -> dict[str, Any]:
    """A failed question's answer on ``POST /v1/decisions`` (the spec's section 6)."""
    return {
        "type": kind if isinstance(kind, str) else None,
        "error": error,
        "reason": reason,
        "message": message,
    }


class _QuestionError(Exception):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


def _malformed(message: str) -> _QuestionError:
    return _QuestionError("question_malformed", message)


# ------------------------------------------------------------------------------ results


@dataclass(frozen=True)
class Visual:
    """One image read in front of the state: upright RGB (capped), and where it comes from."""

    image: Image.Image
    asset: str
    page: int | None = None
    time: float | None = None


@dataclass(frozen=True, eq=False)
class PageText:
    """A PDF page's text layer: the text (code points) and, per code point, its box on the page
    as fractions ``(top, bottom, left, right)`` of the rendered page (a NaN row: a line break, a
    space, a character without a box)."""

    text: str
    boxes: npt.NDArray[np.float64]

    def box(self, start: int, end: int) -> dict[str, float] | None:
        """The page area the code points ``start:end`` cover, or None when none has a box."""
        found = self.boxes[start:end]
        found = found[~np.isnan(found[:, 0])]
        if not len(found):
            return None
        lows = np.min(found, axis=0)
        highs = np.max(found, axis=0)
        return {
            "top": round(float(lows[0]), 4),
            "bottom": round(float(highs[1]), 4),
            "left": round(float(lows[2]), 4),
            "right": round(float(highs[3]), 4),
        }


@dataclass
class Asset:
    """One checked asset."""

    reference: str
    type: str
    data: bytes | None
    image: Image.Image | None = None
    read: str = "both"
    pages: tuple[int, ...] = ()
    page_count: int = 0
    duration: float = 0.0
    source_fps: float = 0.0
    frame_count: int = 0
    pixels: int = IMAGE_PIXELS
    rendered: dict[int, Image.Image] = field(default_factory=dict)
    texts: dict[int, PageText] = field(default_factory=dict)
    frames: dict[int, Image.Image] = field(default_factory=dict)

    def frame_index(self, seconds: float) -> int:
        """The source frame shown at ``seconds``: the last one whose timestamp is at or before it."""
        index = int(math.floor(seconds * self.source_fps + 1e-6))
        return min(self.frame_count - 1, index)

    @property
    def has_text(self) -> bool:
        return self.read != "images" and any(self.texts[p].text for p in self.pages)


@dataclass(frozen=True)
class Target:
    """The asset a box or track question reads (its reference and type)."""

    asset: str
    type: str


_Source = tuple[
    str, Any
]  # ("state" | "key" | "nested", key) or ("pdf", (reference, page))


@dataclass
class StateText:
    """The state text the model reads, and the map back to the strings it came from."""

    text: str
    sources: list[_Source]
    source_texts: list[str]
    owner: npt.NDArray[np.int32]
    offset: npt.NDArray[np.int64]
    pages: dict[tuple[str, int], PageText] = field(default_factory=dict)

    def locate(self, start: int, end: int) -> dict[str, Any] | None:
        """Where ``text[start:end]`` comes from: ``{"text", "start", "end"}`` in its string, plus
        ``key`` (an object's key) or ``asset``, ``page`` and ``box`` (a PDF page). Markup at its
        ends (JSON syntax, labels, page headers) is trimmed. None when the span holds no source
        text, crosses two strings, or lies in a nested value."""
        start, end = max(0, start), min(len(self.text), end)
        while start < end and self.owner[start] < 0:
            start += 1
        while end > start and self.owner[end - 1] < 0:
            end -= 1
        if start >= end:
            return None
        owners = self.owner[start:end]
        source = int(owners[0])
        if (owners != source).any():
            return None
        kind, key = self.sources[source]
        if kind == "nested":
            return None
        lo = int(self.offset[start])
        hi = int(self.offset[end - 1]) + 1
        out: dict[str, Any] = {
            "text": self.source_texts[source][lo:hi],
            "start": lo,
            "end": hi,
        }
        if kind == "key":
            out["key"] = key
        elif kind == "pdf":
            reference, page = key
            out["asset"] = reference
            out["page"] = page
            box = self.pages[key].box(lo, hi)
            if box is not None:
                out["box"] = box
        return out

    def has_text(self) -> bool:
        """Whether the text holds any nonblank character from a string (not markup or labels)."""
        return any(not self.text[i].isspace() for i in np.flatnonzero(self.owner >= 0))


@dataclass
class Prepared:
    """A request as the model reads it (see the module docstring)."""

    state: StateText
    visuals: list[Visual]
    assets: dict[str, Asset]
    roles: dict[str, str]
    questions: dict[str, Any]
    targets: dict[str, Target]
    errors: dict[str, dict[str, Any]]

    def role_keys(self, role: str) -> list[str]:
        """The state's keys with ``role``, in state order."""
        return [k for k, r in self.roles.items() if r == role]


# ------------------------------------------------------------------------------ the request


def prepare(
    state: Any,
    questions: Any,
    assets: Any = None,
    roles: Any = None,
    control_tokens: Iterable[str] = (),
    local: bool = False,
    max_image_pixels: int | None = None,
    max_questions: int = MAX_QUESTIONS,
) -> Prepared:
    """Check a request and read its assets (the module docstring). ``control_tokens``: the
    model's control-token strings (its tokenizer's added tokens), refused in the caller's text.
    ``local``: also take Python assets (a list, paths, ``bytes``, PIL images), for the remote
    code only; a server leaves it off, so a request can never name a file on the server.
    ``max_image_pixels``: ``options.max_image_pixels``, a lower image cap (not measured).
    ``max_questions``: the most questions this server reads in a request.
    """
    tokens = frozenset(control_tokens)
    pixels = _image_pixels(max_image_pixels)
    if local and isinstance(assets, (list, tuple)):
        state, assets = _listed(state, assets)
    _check_state(state, tokens)
    known_roles = _check_roles(roles, state)
    if not isinstance(questions, Mapping) or not 1 <= len(questions) <= max_questions:
        raise _invalid(
            "questions_invalid",
            f"questions is an object of 1 to {max_questions:,} named questions",
            max_questions,
        )
    if not all(isinstance(name, str) and name.strip() for name in questions):
        raise _invalid("question_name", "question names are non-blank strings")
    errors: dict[str, dict[str, Any]] = {}
    for name, question in questions.items():
        problem = check_question(question, tokens)
        if problem is not None:
            errors[name] = problem
    read = read_assets(assets, local, pixels)
    finder = _Finder(read)
    uses = list(finder.uses(state))
    asked: dict[str, Any] = {}
    named: set[str] = set()
    for name, question in questions.items():
        if name in errors:
            continue
        found = {
            u.reference for t in _question_strings(question) for u in finder.find(t)
        }
        if found and question["type"] != "box":
            errors[name] = question_error(
                question["type"],
                "question_images_unsupported",
                "mobius-1 reads images in the state only, not in a question",
            )
            continue
        named |= found
        asked[name] = question
    unused = sorted(set(read) - {u.reference for u in uses} - named)
    if unused:
        raise _invalid(
            "asset_unreferenced",
            f"the asset {unused[0]!r} is used nowhere in the request",
        )
    for asset in read.values():
        if asset.type == "video":
            _decode_frames(asset, state_times(asset.duration))
    visuals, replacements, labels = _visuals(uses, read)
    if len(visuals) > MAX_VISUALS:
        raise _too_large(
            "image_count",
            f"the state shows {len(visuals)} images (images, PDF pages and video frames), "
            f"over {MAX_VISUALS}",
            MAX_VISUALS,
        )
    text = _state_text(state, finder, replacements, read)
    for piece in text.source_texts:
        bad = _control_tokens(piece, tokens)
        if bad:
            raise _invalid(
                "control_token",
                f"the state holds the control token {bad[0]!r}, never read as text",
            )
    targets: dict[str, Target] = {}
    for name, question in list(asked.items()):
        try:
            kind = question["type"]
            if kind in TEXT_TYPES:
                _check_text_question(question, state, known_roles, text)
            elif kind in ("box", "track"):
                targets[name] = _target(question, read, uses)
                if kind == "box":
                    asked[name] = dict(
                        question,
                        instructions=finder.replace(question["instructions"], labels),
                    )
        except _QuestionError as exc:
            errors[name] = question_error(kind, exc.reason, exc.message)
            del asked[name]
    return Prepared(text, visuals, read, known_roles, asked, targets, errors)


def _listed(state: Any, assets: Sequence[Any]) -> tuple[Any, dict[str, Any]]:
    """A plain list of assets (the remote code's convenience): named ``<0>``, ``<1>``, ... and
    placed at the start of a string state, as if it began with their placeholders."""
    if not isinstance(state, str):
        raise _invalid(
            "asset_malformed", "a list of assets goes with a string state; use the map"
        )
    names = [f"<{i}>" for i in range(len(assets))]
    if not names:
        return state, {}
    prefix = " ".join(names)
    return (prefix + (" " + state if state else "")), dict(zip(names, assets))


def _image_pixels(value: Any) -> int:
    if value is None:
        return IMAGE_PIXELS
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 3136 <= value <= IMAGE_PIXELS
    ):
        raise _invalid(
            "options_invalid",
            f"max_image_pixels is an integer from 3,136 to {IMAGE_PIXELS:,}",
            IMAGE_PIXELS,
        )
    return value


def _strings(value: Any, keys: bool = True) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if keys:
                yield str(key)
            yield from _strings(item, keys)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, keys)


def _question_strings(question: Mapping[str, Any]) -> Iterator[str]:
    for key, item in question.items():
        if key != "type":
            yield from _strings(item)


def _check_state(state: Any, tokens: frozenset[str]) -> None:
    if not isinstance(state, (str, Mapping, list, tuple)):
        raise _invalid("state_invalid", "the state is a string, an object or an array")
    try:
        json.dumps(state, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _invalid("state_invalid", "the state is not JSON") from exc
    for text in _strings(state):
        if _lone_surrogate(text):
            raise _invalid("state_invalid", "the state holds an unpaired surrogate")
        bad = _control_tokens(text, tokens)
        if bad:
            raise _invalid(
                "control_token",
                f"the state holds the control token {bad[0]!r}, never read as text",
            )


def _check_roles(roles: Any, state: Any) -> dict[str, str]:
    if roles is None:
        return {}
    if not isinstance(roles, Mapping) or not isinstance(state, Mapping):
        raise _invalid("roles_invalid", "roles name keys of an object state")
    for key, role in roles.items():
        if key not in state or role not in ROLES:
            raise _invalid(
                "roles_invalid",
                f"roles map state keys to user, context or answer (got {key!r})",
            )
    return {k: roles[k] for k in state if k in roles}


def _lone_surrogate(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _control_tokens(text: str, tokens: frozenset[str]) -> list[str]:
    if not tokens or not text:
        return []
    found = [m.group(0) for m in _CANDIDATE.finditer(text) if m.group(0) in tokens]
    return found + [token for token in _irregular(tokens) if token in text]


@functools.lru_cache(maxsize=8)
def _irregular(tokens: frozenset[str]) -> tuple[str, ...]:
    """The control tokens ``_CANDIDATE`` does not find, looked for one by one."""
    return tuple(token for token in tokens if not _CANDIDATE.fullmatch(token))


# ------------------------------------------------------------------------------ questions


def check_question(
    question: Any, control_tokens: Iterable[str] = ()
) -> dict[str, Any] | None:
    """The question's error answer when its fields break the spec's section 4, else None.
    Targets, the state's text and loaded extensions are checked elsewhere."""
    kind = question.get("type") if isinstance(question, Mapping) else None
    try:
        _check_question(question, frozenset(control_tokens))
    except _QuestionError as exc:
        return question_error(kind, exc.reason, exc.message)
    return None


def _check_question(question: Any, tokens: frozenset[str]) -> None:
    if not isinstance(question, Mapping):
        raise _malformed("a question is an object")
    kind = question.get("type")
    if kind not in TYPES:
        raise _QuestionError(
            "type_unsupported", f"the type {kind!r} is not a mobius/1.0 type"
        )
    refused = sorted(
        k
        for k in question
        if k in REFUSED_FIELDS or (k == "head" and kind != "relation")
    )
    if refused:
        raise _malformed(f"mobius-1 does not answer {', '.join(refused)}")
    allowed = set(FIELDS[kind]) | {"type", "require_full_input"}
    unknown = sorted(k for k in question if k not in allowed)
    if unknown:
        raise _malformed(f"{kind} questions do not take {', '.join(unknown)}")
    if not isinstance(question.get("require_full_input", False), bool):
        raise _malformed("require_full_input is true or false")
    texts = list(_strings(question.get("instructions")))
    if "threshold" in question:
        t = question["threshold"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 1:
            raise _malformed("threshold is a number from 0 to 1")
    if "over" in question:
        over = question["over"]
        keys = [over] if isinstance(over, str) else over
        if (
            not isinstance(keys, list)
            or not keys
            or not all(isinstance(k, str) and k for k in keys)
        ):
            raise _malformed("over is a state key or a list of state keys")
    if kind in ("choice", "set", "span"):
        crit = question.get("criteria")
        if not isinstance(crit, Mapping) or not 1 <= len(crit) <= MAX_OPTIONS:
            raise _malformed(
                f"{kind} criteria is an object of 1 to {MAX_OPTIONS} entries"
            )
        if any(not k.strip() for k in crit):
            raise _malformed("option and label names are non-blank")
        texts += list(_strings(crit))
    elif kind == "noul":
        crit = question.get("criteria")
        if crit is not None and (
            not isinstance(crit, Mapping) or set(crit) - {"false", "true"}
        ):
            raise _malformed('noul criteria is {"false": ..., "true": ...} or null')
        texts += list(_strings(crit))
    elif kind == "score":
        crit = question.get("criteria")
        if not isinstance(crit, list) or not 1 <= len(crit) <= MAX_LEVELS:
            raise _malformed(f"score criteria is a list of 1 to {MAX_LEVELS} levels")
        texts += list(_strings(crit))
    elif kind in ("box", "track", "extract"):
        if question.get("instructions") in (None, "", {}, []):
            raise _malformed(f"a {kind} question needs instructions")
    if kind == "box" and "at" in question:
        at = question["at"]
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not at >= 0:
            raise _malformed("at is a number of seconds from 0")
    if kind == "track":
        rate = question.get("rate", 1)
        if isinstance(rate, bool) or rate not in TRACK_RATES:
            raise _malformed("rate is 1 or 2 moments a second")
    if kind == "extract":
        if question.get("value", "text") not in VALUE_TYPES:
            raise _malformed(f"value is one of {', '.join(VALUE_TYPES)}")
        locale = question.get("locale")
        if locale is not None and (not isinstance(locale, str) or not locale.strip()):
            raise _malformed("locale is a BCP 47 tag")
    if kind == "relation":
        for end in ("head", "tail"):
            texts.append(_entity(question.get(end), end))
    for text in texts:
        if _lone_surrogate(text):
            raise _malformed("the question holds an unpaired surrogate")
        bad = _control_tokens(text, tokens)
        if bad:
            raise _QuestionError(
                "control_token",
                f"the question holds the control token {bad[0]!r}, never read as text",
            )


def _entity(value: Any, end: str) -> str:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, Mapping) and isinstance(value.get("text"), str):
        if set(value) - {"text", "start", "end", "key"} or not value["text"].strip():
            raise _malformed(f"{end} is a string or {{text, start, end, key}}")
        offsets = [value.get("start"), value.get("end")]
        if any(o is not None for o in offsets) and not all(
            isinstance(o, int) and not isinstance(o, bool) for o in offsets
        ):
            raise _malformed(f"{end} start and end are integers")
        text: str = value["text"]
        return text
    raise _malformed(f"a relation question needs {end}: the entity's text")


def _check_text_question(
    question: Mapping[str, Any],
    state: Any,
    roles: Mapping[str, str],
    text: StateText,
) -> None:
    """A text question's needs: some text; ``over`` naming keys of an object state; verify one
    ``answer`` part and a ``context`` part; a relation mention's offsets covering its text.
    """
    kind = question["type"]
    if not text.has_text():
        raise _QuestionError("no_text", f"a {kind} question needs text")
    if "over" in question:
        over = question["over"]
        keys = [over] if isinstance(over, str) else over
        if not isinstance(state, Mapping) or any(k not in state for k in keys):
            raise _malformed("over names keys of an object state")
    if kind == "verify":
        answers = [k for k, r in roles.items() if r == "answer"]
        contexts = [k for k, r in roles.items() if r == "context"]
        if len(answers) != 1 or not contexts:
            raise _QuestionError(
                "parts_required", "verify reads one answer part against context parts"
            )
    if kind == "relation":
        for end in ("head", "tail"):
            mention = question[end]
            if not isinstance(mention, Mapping) or mention.get("start") is None:
                continue
            key = mention.get("key")
            if isinstance(state, Mapping) and isinstance(state.get(key), str):
                source = state[key]
            elif isinstance(state, str) and key is None:
                source = state
            else:
                raise _malformed(
                    f"{end} offsets need a string state or the key holding them"
                )
            if source[mention["start"] : mention["end"]] != mention["text"]:
                raise _malformed(f"{end} start and end do not cover its text")


def _target(
    question: Mapping[str, Any], assets: Mapping[str, Asset], uses: list[_Use]
) -> Target:
    """The asset a box or track question reads (the spec's section 4): the state's only image;
    with ``at`` (box) and for track, its only video."""
    used = list(dict.fromkeys(u.reference for u in uses))
    visual = [
        assets[r] for r in used if assets[r].type != "pdf" or assets[r].read != "text"
    ]
    kind = question["type"]
    if kind == "track" or question.get("at") is not None:
        videos = [a for a in visual if a.type == "video"]
        if not videos:
            raise _QuestionError("video_needed", f"a {kind} question needs a video")
        if len(visual) > 1:
            raise _QuestionError(
                "video_target_ambiguous" if kind == "track" else "box_target_ambiguous",
                "mobius-1 reads one video beside no other image here",
            )
        if kind == "box" and not float(question["at"]) < videos[0].duration:
            raise _QuestionError(
                "at_out_of_range",
                f"at must be within the video's {videos[0].duration:.3f} s",
            )
        return Target(videos[0].reference, "video")
    if not visual:
        raise _QuestionError("box_needs_image", "a box question needs an image")
    one = visual[0]
    if (
        len(visual) > 1
        or one.type == "video"
        or (one.type == "pdf" and len(one.pages) != 1)
    ):
        raise _QuestionError(
            "box_target_ambiguous", "mobius-1 boxes the state's only image here"
        )
    return Target(one.reference, one.type)


# ------------------------------------------------------------------------------ assets


def read_assets(
    assets: Any, local: bool = False, pixels: int = IMAGE_PIXELS
) -> dict[str, Asset]:
    """Every asset checked and decoded (videos: their container facts only; ``prepare`` decodes
    the frames it reads). ``local``: see ``prepare``; ``pixels``: the image cap."""
    if assets is None:
        return {}
    if not isinstance(assets, Mapping) or not assets:
        raise _invalid(
            "asset_malformed", "assets is a nonempty object of references to assets"
        )
    total = 0
    pages = 0
    out: dict[str, Asset] = {}
    for reference, entry in assets.items():
        if not isinstance(reference, str) or not reference.strip():
            raise _invalid("asset_reference", "asset references are non-blank strings")
        size = len(reference.encode("utf-8", "surrogatepass"))
        if size > MAX_REFERENCE_BYTES:
            raise _invalid(
                "asset_reference",
                f"asset references are at most {MAX_REFERENCE_BYTES:,} bytes",
                MAX_REFERENCE_BYTES,
            )
        total += size
        asset = _read_asset(reference, entry, local, pixels)
        if asset.type == "pdf":
            pages += len(asset.pages)
            if pages > MAX_PDF_PAGES:
                raise _too_large(
                    "pdf_pages",
                    f"the request's PDFs have over {MAX_PDF_PAGES} pages to read: select "
                    "pages with pages",
                    MAX_PDF_PAGES,
                )
        out[reference] = asset
    if total > MAX_REFERENCES_BYTES:
        raise _invalid(
            "asset_reference",
            f"asset references take {total:,} bytes together, over {MAX_REFERENCES_BYTES:,}",
            MAX_REFERENCES_BYTES,
        )
    for asset in out.values():
        if asset.type == "pdf":
            _read_pdf(asset)
    return out


def _read_asset(reference: str, entry: Any, local: bool, pixels: int) -> Asset:
    where = f"the asset {reference!r}"
    if local and isinstance(entry, Image.Image):
        shown = cap(upright(entry), pixels, entry.format)
        return Asset(reference, "image", None, image=shown)
    if local and isinstance(entry, (bytes, bytearray, memoryview)):
        data = bytes(entry)
        _check_size(len(data), where)
        return _typed(reference, _sniff(data, where), data, {}, pixels)
    if local and isinstance(entry, (str, os.PathLike)):
        with open(entry, "rb") as handle:
            data = handle.read(MAX_ASSET_BYTES + 1)
        _check_size(len(data), where)
        return _typed(reference, _sniff(data, where), data, {}, pixels)
    if not isinstance(entry, Mapping):
        raise _invalid(
            "asset_malformed", f"{where} is an object with type and data_base64"
        )
    kind = entry.get("type")
    if kind not in ASSET_TYPES:
        raise _invalid("asset_malformed", f"{where}: type is image, video or pdf")
    allowed = {"type", "format", "data_base64"} | (
        {"pages", "read"} if kind == "pdf" else set()
    )
    unknown = sorted(set(entry) - allowed)
    if unknown:
        raise _invalid(
            "asset_malformed", f"{where}: {kind} assets take no {', '.join(unknown)}"
        )
    text = entry.get("data_base64")
    if not isinstance(text, str):
        raise _invalid(
            "asset_malformed", f"{where} needs data_base64 (or a multipart part)"
        )
    data = _base64(text, where)
    if _sniff(data, where) != kind:
        reason = {"image": "image_format", "video": "video_format", "pdf": "pdf_format"}
        raise _unsupported(reason[kind], f"{where} is not a supported {kind} file")
    return _typed(reference, kind, data, entry, pixels)


def _typed(
    reference: str,
    kind: str,
    data: bytes,
    entry: Mapping[str, Any],
    pixels: int = IMAGE_PIXELS,
) -> Asset:
    where = f"the asset {reference!r}"
    asset = Asset(reference, kind, data, pixels=pixels)
    if kind == "image":
        asset.image = _decode_image(data, where, pixels)
    elif kind == "video":
        _probe_video(asset)
    else:
        read = entry.get("read", "both")
        if read not in PDF_READS:
            raise _invalid("asset_malformed", f"{where}: read is both, images or text")
        asset.read = read
        _probe_pdf(asset, entry.get("pages"))
    return asset


def _check_size(size: int, where: str) -> None:
    if size > MAX_ASSET_BYTES:
        raise _too_large(
            "asset_bytes",
            f"{where} is over {MAX_ASSET_BYTES:,} bytes decoded",
            MAX_ASSET_BYTES,
        )


def _base64(text: str, where: str) -> bytes:
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    compact = "".join(text.split())
    _check_size(len(compact) * 3 // 4 - 2, where)
    try:
        data = base64.b64decode(compact + "=" * (-len(compact) % 4), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _invalid(
            "asset_malformed", f"{where}: data_base64 is not base64"
        ) from exc
    _check_size(len(data), where)
    if not data:
        raise _invalid("asset_malformed", f"{where} is empty")
    return data


def _sniff(data: bytes, where: str) -> str:
    """The asset type a file's bytes say (a PDF, a supported image or a video)."""
    head = data[:16]
    if b"%PDF-" in data[:1024]:
        return "pdf"
    if (
        head.startswith(b"\x89PNG\r\n\x1a\n")
        or head.startswith(b"\xff\xd8\xff")
        or head[:6] in (b"GIF87a", b"GIF89a")
        or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
        or head[:2] == b"BM"
    ):
        return "image"
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"):
        return "video"
    if head[:4] == b"\x1a\x45\xdf\xa3" or (
        head[:1] == b"\x47" and data[188:189] == b"\x47"
    ):
        return "video"
    raise _unsupported(
        "image_format", f"{where} is not a PNG, JPEG, WebP, GIF, BMP, video or PDF file"
    )


# ------------------------------------------------------------------------------ images


def upright(image: Image.Image) -> Image.Image:
    """An image as displayed: turned by its EXIF orientation, transparency on white, RGB."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def fit(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """The Jev kit's size of an image capped at ``max_pixels`` (aspect kept)."""
    if width * height <= max_pixels:
        return width, height
    scale = (max_pixels / (width * height)) ** 0.5
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    while w * h > max_pixels:
        if w >= h:
            w -= 1
        else:
            h -= 1
    return w, h


def cap(
    image: Image.Image, max_pixels: int, source_format: str | None = None
) -> Image.Image:
    """``image`` scaled down to at most ``max_pixels`` pixels as the Jev kit caps it: its ``fit``,
    Lanczos, and for a file the kit stores again as JPEG (any ``source_format`` but PNG) a JPEG
    at quality 95 read back."""
    size = fit(image.width, image.height, max_pixels)
    if size == image.size:
        return image
    resized = image.resize(size, Image.Resampling.LANCZOS)
    if source_format is None or source_format == "PNG":
        return resized
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=95)
    with Image.open(io.BytesIO(buffer.getvalue())) as stored:
        read: Image.Image = stored.convert("RGB")
    return read


def _decode_image(data: bytes, where: str, max_pixels: int) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width * height > MAX_SOURCE_PIXELS:
                raise _too_large(
                    "image_pixels",
                    f"{where} has {width * height:,} pixels, over {MAX_SOURCE_PIXELS:,}",
                    MAX_SOURCE_PIXELS,
                )
            if image.format not in ("PNG", "JPEG", "MPO", "WEBP", "GIF", "BMP"):
                raise _unsupported("image_format", f"{where} is not a supported image")
            image.seek(0)
            image.load()
            return cap(upright(image), max_pixels, image.format)
    except MediaError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise _unsupported("image_format", f"{where} cannot be decoded") from exc


# ------------------------------------------------------------------------------ videos


def sample_times(duration: float, rate: int = 1) -> list[float]:
    """."""
    if rate not in TRACK_RATES:
        raise ValueError(f"rate must be one of {TRACK_RATES}")
    fps = PAIR * rate
    n = max(PAIR, int(math.floor(duration * fps + 1e-9)))
    n -= n % PAIR
    return [k / fps for k in range(n)]


def state_times(duration: float) -> list[float]:
    """The frame times the state reads: ``sample_times`` at rate 1, or 32 spread evenly over a
    longer video."""
    times = sample_times(duration, 1)
    if len(times) <= MAX_STATE_FRAMES:
        return times
    return [i * duration / MAX_STATE_FRAMES for i in range(MAX_STATE_FRAMES)]


def clock(seconds: float) -> str:
    """``mm:ss.ss``."""
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - 60 * minutes:05.2f}"


def video_line(first: int, frames: int, fps: float, start: float) -> str:
    """."""
    return (
        f"Video: images {first} to {first + frames - 1} are its frames in order, "
        f"{fps:g} per second, from {clock(start)}."
    )


def video_frames(asset: Asset, times: Iterable[float]) -> list[Image.Image]:
    """The frames shown at ``times`` (decoded once, upright RGB, capped at 200,704 pixels)."""
    wanted = list(times)
    _decode_frames(asset, wanted)
    return [asset.frames[asset.frame_index(t)] for t in wanted]


def _opencv() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise _unsupported(
            "video_format", "reading videos needs OpenCV (opencv-python-headless)"
        ) from exc
    return cv2


def _video_reader(data: bytes) -> tuple[Any, str]:
    cv2 = _opencv()
    with tempfile.NamedTemporaryFile(prefix="mobius-media-", delete=False) as handle:
        handle.write(data)
        path = handle.name
    return cv2.VideoCapture(path), path


def _probe_video(asset: Asset) -> None:
    where = f"the asset {asset.reference!r}"
    cv2 = _opencv()
    assert asset.data is not None
    reader, path = _video_reader(asset.data)
    try:
        if not reader.isOpened():
            raise _unsupported("video_format", f"{where} cannot be opened as a video")
        fps = float(reader.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        reader.release()
        os.unlink(path)
    if not (math.isfinite(fps) and SOURCE_FPS[0] <= fps <= SOURCE_FPS[1]) or total < 1:
        raise _unsupported(
            "video_format", f"{where}: its frame rate or count cannot be read"
        )
    if width * height > MAX_SOURCE_PIXELS:
        raise _too_large(
            "video_pixels",
            f"{where}: frames over {MAX_SOURCE_PIXELS:,} pixels",
            MAX_SOURCE_PIXELS,
        )
    asset.source_fps, asset.frame_count = fps, total
    asset.duration = total / fps
    if asset.duration > MAX_VIDEO_SECONDS:
        raise _too_large(
            "video_too_long",
            f"{where} is {asset.duration:.1f} s long, over {MAX_VIDEO_SECONDS:g} s",
            int(MAX_VIDEO_SECONDS),
        )


def _decode_frames(asset: Asset, times: Iterable[float]) -> None:
    """Decode, in one pass, the frames shown at ``times`` (by frame index)."""
    cv2 = _opencv()

    wanted = sorted({asset.frame_index(t) for t in times} - set(asset.frames))
    if not wanted:
        return
    assert asset.data is not None
    reader, path = _video_reader(asset.data)
    last: Any = None
    try:
        number, k = 0, 0
        while k < len(wanted) and reader.grab():
            if number == wanted[k]:
                ok, frame = reader.retrieve()
                if ok and frame is not None and frame.size:
                    last = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if last is not None:
                    asset.frames[number] = cap(
                        Image.fromarray(last), min(FRAME_PIXELS, asset.pixels)
                    )
                k += 1
            number += 1
    except cv2.error as exc:
        raise _unsupported(
            "video_format", f"the asset {asset.reference!r} cannot be decoded"
        ) from exc
    finally:
        reader.release()
        os.unlink(path)
    missing = [i for i in wanted if i not in asset.frames]
    if missing:
        if not asset.frames:
            raise _unsupported(
                "video_format",
                f"the asset {asset.reference!r}: no frame could be decoded",
            )
        # A container that counts more frames than it holds: the last decoded frame stays.
        final = asset.frames[max(asset.frames)]
        for i in missing:
            asset.frames[i] = final


# ------------------------------------------------------------------------------ PDFs


def _pdfium() -> Any:
    try:
        import pypdfium2
        import pypdfium2.raw  # noqa: F401
    except ImportError as exc:
        raise _unsupported(
            "pdf_format", f"reading PDFs needs pypdfium2=={PYPDFIUM2}"
        ) from exc
    version = str(getattr(pypdfium2.version, "PYPDFIUM_INFO", ""))
    if version.split("+")[0] != PYPDFIUM2:
        warnings.warn(
            f"{VERSION} is pinned to pypdfium2=={PYPDFIUM2}, found {version}: PDF pages "
            "may render differently",
            stacklevel=3,
        )
    return pypdfium2


def _open_pdf(asset: Asset) -> Any:
    pdfium = _pdfium()
    where = f"the asset {asset.reference!r}"
    try:
        return pdfium.PdfDocument(asset.data)
    except pdfium.PdfiumError as exc:
        if "password" in str(exc).lower():
            raise _unsupported(
                "pdf_encrypted", f"{where} is password-protected"
            ) from exc
        raise _unsupported("pdf_format", f"{where} cannot be read as a PDF") from exc


def _probe_pdf(asset: Asset, pages: Any) -> None:
    document = _open_pdf(asset)
    try:
        count = len(document)
    finally:
        document.close()
    if count < 1:
        raise _unsupported("pdf_format", f"the asset {asset.reference!r} has no pages")
    asset.page_count = count
    if pages is None:
        asset.pages = tuple(range(1, count + 1))
        return
    if (
        not isinstance(pages, list)
        or not pages
        or not all(isinstance(p, int) and not isinstance(p, bool) for p in pages)
        or any(b <= a for a, b in zip(pages, pages[1:]))
        or pages[0] < 1
        or pages[-1] > count
    ):
        raise _invalid(
            "pages_invalid",
            f"the asset {asset.reference!r}: pages are ascending unique page numbers "
            f"from 1 to {count}",
        )
    asset.pages = tuple(pages)


def _read_pdf(asset: Asset) -> None:
    """Render the selected pages (unless read as text) and read their text layers (unless read
    as images)."""
    pdfium = _pdfium()
    document = _open_pdf(asset)
    try:
        document.init_forms()
        for number in asset.pages:
            page = document[number - 1]
            try:
                width, height = page.get_size()
                if asset.read != "text":
                    bitmap = page.render(
                        scale=PDF_LONG_SIDE / max(width, height),
                        may_draw_forms=True,
                        fill_color=(255, 255, 255, 255),
                        draw_annots=True,
                    )
                    rendered = bitmap.to_pil().convert("RGB")
                    asset.rendered[number] = cap(rendered, asset.pixels)
                if asset.read != "images":
                    asset.texts[number] = _page_text(pdfium, page, width, height)
            finally:
                page.close()
    finally:
        document.close()


def _page_text(pdfium: Any, page: Any, width: float, height: float) -> PageText:
    """A page's text layer: PDFium's characters in its order, generated line breaks as ``\\n``,
    line-end hyphens as ``-``, control characters dropped, and each character's box mapped
    through the page's display transform (its rotation and crop) to page fractions."""
    raw = pdfium.raw
    textpage = page.get_textpage()
    try:
        handle = textpage.raw
        count = textpage.count_chars()
        unicode, charbox, hyphen = (
            raw.FPDFText_GetUnicode,
            raw.FPDFText_GetCharBox,
            raw.FPDFText_IsHyphen,
        )
        values = [ctypes.c_double() for _ in range(4)]  # left, right, bottom, top
        refs = [ctypes.byref(v) for v in values]
        chars: list[str] = []
        rects = np.full(
            (count, 4), np.nan
        )  # left, bottom, right, top per kept character
        pending: int | None = None
        after_cr = False
        for k in range(count):
            code = int(unicode(handle, k))
            if code in _PDF_CONTROLS:
                if not hyphen(handle, k):
                    continue
                code = 0x2D
            elif code == 0:
                continue
            if 0xD800 <= code <= 0xDBFF:
                pending = code
                continue
            if 0xDC00 <= code <= 0xDFFF:
                if pending is None:
                    continue
                code = 0x10000 + ((pending - 0xD800) << 10) + (code - 0xDC00)
            pending = None
            char = chr(code)
            if char == "\n" and after_cr:
                after_cr = False
                continue
            after_cr = char == "\r"
            if after_cr:
                char = "\n"
            if char not in "\n\t " and charbox(handle, k, *refs):
                left, right, bottom, top = (v.value for v in values)
                if right > left and top > bottom:
                    rects[len(chars)] = (left, bottom, right, top)
            chars.append(char)
    finally:
        textpage.close()
    text = "".join(chars).rstrip()
    return PageText(text, _display_boxes(raw, page, width, height, rects[: len(text)]))


def _display_boxes(
    raw: Any, page: Any, width: float, height: float, rects: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Page-space boxes ``[n, (left, bottom, right, top)]`` as fractions of the displayed page
    ``[n, (top, bottom, left, right)]``, through PDFium's own ``FPDF_PageToDevice`` (rotation and
    crop included) read as an affine map at three points; NaN rows stay NaN."""
    scale = 1000.0
    size_x, size_y = int(round(width * scale)), int(round(height * scale))
    x, y = ctypes.c_int(), ctypes.c_int()

    def device(px: float, py: float) -> npt.NDArray[np.float64]:
        raw.FPDF_PageToDevice(page, 0, 0, size_x, size_y, 0, px, py, x, y)
        return np.array([x.value / size_x, y.value / size_y])

    origin = device(0.0, 0.0)
    ex = (device(scale, 0.0) - origin) / scale
    ey = (device(0.0, scale) - origin) / scale
    xs, ys = [], []
    for cx, cy in ((0, 1), (0, 3), (2, 1), (2, 3)):
        point = origin + np.outer(rects[:, cx], ex) + np.outer(rects[:, cy], ey)
        xs.append(point[:, 0])
        ys.append(point[:, 1])
    left, right = np.min(xs, axis=0), np.max(xs, axis=0)
    top, bottom = np.min(ys, axis=0), np.max(ys, axis=0)
    out: npt.NDArray[np.float64] = np.clip(
        np.stack([top, bottom, left, right], axis=1), 0.0, 1.0
    )
    return out


def pdf_text(data: bytes, page: int) -> str:
    """One page's text layer as answers index it (``asset`` / ``page`` offsets)."""
    asset = _typed("pdf", "pdf", data, {"pages": [page], "read": "text"})
    _read_pdf(asset)
    return asset.texts[page].text


# ------------------------------------------------------------------------------ placeholders


@dataclass(frozen=True)
class _Use:
    reference: str


class _Finder:
    """Placeholders of a request's assets in its strings: each occurrence of a reference is one
    use, found left to right, the longest reference first at one position."""

    def __init__(self, assets: Mapping[str, Asset]) -> None:
        references = sorted(assets, key=lambda r: (-len(r), r))
        self.pattern = (
            re.compile("|".join(re.escape(r) for r in references))
            if references
            else None
        )

    def split(self, text: str) -> list[str | _Use]:
        """``text`` as text runs and uses, in order."""
        if self.pattern is None:
            return [text]
        out: list[str | _Use] = []
        done = 0
        for m in self.pattern.finditer(text):
            if m.start() > done:
                out.append(text[done : m.start()])
            out.append(_Use(m.group(0)))
            done = m.end()
        if done < len(text):
            out.append(text[done:])
        return out

    def find(self, text: str) -> list[_Use]:
        return [p for p in self.split(text) if isinstance(p, _Use)]

    def uses(self, value: Any) -> Iterator[_Use]:
        """Every use in a state's strings, in reading order (object keys are never read)."""
        for text in _strings(value, keys=False):
            yield from self.find(text)

    def replace(self, value: Any, labels: Mapping[str, str]) -> Any:
        """``value`` with each use replaced by its asset's label."""
        if isinstance(value, str):
            return "".join(
                p if isinstance(p, str) else labels[p.reference]
                for p in self.split(value)
            )
        if isinstance(value, Mapping):
            return {k: self.replace(v, labels) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.replace(v, labels) for v in value]
        return value


def _visuals(
    uses: list[_Use], assets: Mapping[str, Asset]
) -> tuple[list[Visual], list[str | _Pieces], dict[str, str]]:
    """The images in front of the state, in use order; each use's replacement text (a label, a
    video's line, or a PDF's text pieces ``(text, (reference, page) or None)``); and each
    asset's label for a box question that names it (its first use's)."""
    visuals: list[Visual] = []
    texts: list[str | _Pieces] = []
    labels: dict[str, str] = {}
    for use in uses:
        asset = assets[use.reference]
        first = len(visuals) + 1
        if asset.type == "image":
            assert asset.image is not None
            visuals.append(Visual(asset.image, asset.reference))
            label = IMAGE_LABEL.format(k=first)
            texts.append(label)
        elif asset.type == "video":
            times = state_times(asset.duration)
            for t in times:
                frame = asset.frames[asset.frame_index(t)]
                visuals.append(Visual(frame, asset.reference, None, t))
            spread = len(times) == MAX_STATE_FRAMES and times[1] != 1 / VIDEO_FPS
            fps = MAX_STATE_FRAMES / asset.duration if spread else VIDEO_FPS
            texts.append(video_line(first, len(times), fps, 0.0))
            label = "the video"
        else:
            label = "the document"
            if asset.read != "text":
                for page in asset.pages:
                    visuals.append(Visual(asset.rendered[page], asset.reference, page))
                last = first + len(asset.pages) - 1
                label = (
                    PAGE_LABEL.format(first=first)
                    if first == last
                    else PAGES_LABEL.format(first=first, last=last)
                )
            texts.append(
                _pdf_pieces(asset) if asset.read == "text" or asset.has_text else label
            )
        labels.setdefault(use.reference, label)
    return visuals, texts, labels


def _pdf_pieces(asset: Asset) -> _Pieces:
    pieces: _Pieces = []
    for page in asset.pages:
        if pieces:
            pieces.append(("\n\n", None))
        header = PAGE_HEADER.format(page=page, pages=asset.page_count)
        pieces.append((header + "\n", None))
        body = asset.texts[page].text
        pieces.append((body, (asset.reference, page)) if body else (NO_TEXT, None))
    return pieces


# ------------------------------------------------------------------------------ the state text


class _Builder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.owner = array("i")
        self.offset = array("q")
        self.sources: list[_Source] = []
        self.source_texts: list[str] = []

    def source(self, kind: str, key: Any, text: str) -> int:
        self.sources.append((kind, key))
        self.source_texts.append(text)
        return len(self.sources) - 1

    def markup(self, text: str, escape: bool = False) -> None:
        if escape:
            text = _ESCAPED.sub(lambda m: _escape(m.group(0)), text)
        self.parts.append(text)
        self.owner.extend([-1] * len(text))
        self.offset.extend([0] * len(text))

    def _plain(self, text: str, source: int, base: int) -> None:
        self.parts.append(text)
        self.owner.extend([source] * len(text))
        self.offset.extend(range(base, base + len(text)))

    def text(self, text: str, source: int, escape: bool, base: int = 0) -> None:
        """``text`` (offsets from ``base`` in its source), as it is or JSON-escaped (each escape
        maps to its character)."""
        if not escape:
            self._plain(text, source, base)
            return
        done = 0
        for match in _ESCAPED.finditer(text):
            i = match.start()
            if i > done:
                self._plain(text[done:i], source, base + done)
            piece = _escape(text[i])
            self.parts.append(piece)
            self.owner.extend([source] * len(piece))
            self.offset.extend([base + i] * len(piece))
            done = i + 1
        if done < len(text):
            self._plain(text[done:], source, base + done)

    def build(self, pages: dict[tuple[str, int], PageText]) -> StateText:
        return StateText(
            "".join(self.parts),
            self.sources,
            self.source_texts,
            np.frombuffer(self.owner, dtype=np.int32).copy(),
            np.frombuffer(self.offset, dtype=np.int64).copy(),
            pages,
        )


def _escape(char: str) -> str:
    """One character as ``json.dumps(..., ensure_ascii=False)`` writes it inside a string."""
    return json.dumps(char, ensure_ascii=False)[1:-1]


def _state_text(
    state: Any,
    finder: _Finder,
    replacements: list[str | _Pieces],
    assets: Mapping[str, Asset],
) -> StateText:
    """The state text the model reads (the module docstring), with its map back to sources."""
    out = _Builder()
    pages = {
        (a.reference, p): a.texts[p]
        for a in assets.values()
        if a.type == "pdf"
        for p in a.texts
    }
    queue = iter(replacements)

    def string(value: str, kind: str, key: Any, escape: bool) -> None:
        source = out.source(kind, key, value)
        position = 0
        for part in finder.split(value):
            if isinstance(part, str):
                out.text(part, source, escape, position)
                position += len(part)
                continue
            position += len(part.reference)
            replacement = next(queue)
            if isinstance(replacement, str):
                out.markup(replacement, escape)
                continue
            for piece, where in replacement:
                if where is None:
                    out.markup(piece, escape)
                else:
                    out.text(piece, out.source("pdf", where, piece), escape)

    def value(item: Any, key: Any, top: bool) -> None:
        if isinstance(item, str):
            out.markup('"')
            string(item, "key" if top else "nested", key, True)
            out.markup('"')
        elif isinstance(item, Mapping):
            out.markup("{")
            for i, (k, v) in enumerate(item.items()):
                out.markup(
                    (", " if i else "") + json.dumps(k, ensure_ascii=False) + ": "
                )
                value(v, k, False)
            out.markup("}")
        elif isinstance(item, (list, tuple)):
            out.markup("[")
            for i, v in enumerate(item):
                out.markup(", " if i else "")
                value(v, i, False)
            out.markup("]")
        else:
            out.markup(json.dumps(item, ensure_ascii=False))

    if isinstance(state, str):
        string(state, "state", None, False)
    elif isinstance(state, Mapping):
        out.markup("{")
        for i, (k, v) in enumerate(state.items()):
            out.markup((", " if i else "") + json.dumps(k, ensure_ascii=False) + ": ")
            value(v, k, True)
        out.markup("}")
    else:
        out.markup("[")
        for i, v in enumerate(state):
            out.markup(", " if i else "")
            value(v, i, True)
        out.markup("]")
    return out.build(pages)
