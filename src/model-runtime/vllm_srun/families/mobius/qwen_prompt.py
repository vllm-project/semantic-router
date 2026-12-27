"""The prompt of a mobius package on Qwen3.5: layout ``mobius-qwen/1`` (``qwen_layout.py``, which the packages' training code shares).

The request text and light header are the Muse Glimmer packages'; the chat
template is Qwen's with thinking off. The state is tokenized once for all of
a request's questions, and only the template's own control tokens become
control tokens, so a request may hold any text.
"""

from __future__ import annotations

import contextlib
import re
import threading
from collections.abc import Callable, Hashable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

from ...errors import PackageError
from ...registry.artifacts import sha256_file
from . import mobius_boxes as boxes
from . import qwen_layout as layout
from .prompt import Rows, describe

VIDEO = layout.Token("<|video_pad|>")
# What a track block reads of every moment: whether the target is visible, then its edges.
MARKS = ("visible", *boxes.EDGES)

# Qwen3.5's chat templates whose system turn, user turn and thinking-off generation prompt the layout writes.
CHAT_TEMPLATES = frozenset(
    {
        "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    }
)


def check_template(root: Path) -> None:
    digest = sha256_file(root / "chat_template.jinja")
    if digest not in CHAT_TEMPLATES:
        raise PackageError(
            f"chat_template.jinja (sha256 {digest[:12]}) is not a chat template the mobius family renders"
        )


_T = TypeVar("_T")


class RequestEncoder(layout.Encoder):
    """The layout's encoder, which reads a state once for all the types of a request that show it alike.

    While a request is planned (``remembering``), the thread keeps what it has read of the first prompt of each call,
    the state's, and whatever else depends on that prompt alone (``once``).
    """

    def __init__(self, tokenizer_json: str | Path, codes: Sequence[str]) -> None:
        self._memory = threading.local()
        super().__init__(tokenizer_json, codes)

    @contextlib.contextmanager
    def remembering(self) -> Iterator[None]:
        before = getattr(self._memory, "kept", None)
        self._memory.kept = {} if before is None else before
        try:
            yield
        finally:
            self._memory.kept = before

    def once(self, key: Hashable, make: Callable[[], _T]) -> _T:
        """``make()``, or what it gave earlier in this request."""
        kept: dict[Hashable, Any] | None = getattr(self._memory, "kept", None)
        if kept is None:
            return make()
        if key not in kept:
            kept[key] = make()
        return cast(_T, kept[key])

    @staticmethod
    def key_of(parts: Sequence[str]) -> Hashable:
        """A prompt's identity: a control token is not the text that spells it."""
        return tuple((isinstance(part, layout.Token), str(part)) for part in parts)

    def _encode(
        self, prompts: Sequence[Sequence[str]]
    ) -> list[tuple[list[int], list[tuple[int, int]]]]:
        head, *rest = prompts
        read = super()._encode
        first = self.once(("read", self.key_of(head)), lambda: read([head])[0])
        return [first, *(read(rest) if rest else [])]


class QwenPromptEncoder:
    """``prompt.PromptEncoder`` for the ``mobius-qwen/1`` layout."""

    def __init__(self, root: Path, codes: Sequence[str]) -> None:
        self.codes = list(codes)
        try:
            self.layout = RequestEncoder(root / "tokenizer.json", self.codes)
        except (KeyError, ValueError) as exc:
            raise PackageError(
                f"the tokenizer does not fit the {layout.LAYOUT} layout: {exc}"
            ) from exc
        self.encode = self.layout._encode
        self.remembering = self.layout.remembering

    def _question(self, question: dict[str, Any]) -> list[str]:
        """A question's prompt after its state; a box asks for its edges and ends in their markers."""
        if question["type"] != "box":
            return layout.question_parts(question, self.codes)
        lines = ["Question:", describe(question["instructions"])]
        lines += boxes.question_lines(question, self.codes)
        return ["\n".join(lines), *layout.GENERATION, boxes.SUFFIX]

    def _state(
        self, state: str, listed: Sequence[dict[str, Any]], images: Sequence[int]
    ) -> tuple[list[str], int]:
        """The state's prompt and where its text ends in it: before the blank line that closes it."""
        head = layout.state_parts(state, listed, images)
        return head, sum(map(len, head)) - 2

    def listed(self, questions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """The questions the header lists, as ``rows`` takes them."""
        return list(questions)

    def rows(
        self,
        state: str,
        questions: Sequence[dict[str, Any]],
        listed: Sequence[dict[str, Any]],
        images: Sequence[int] = (),
    ) -> Rows:
        """Every question's row over one state, whose header lists the questions ``listed``."""
        head, end = self._state(state, listed, images)
        (ids, offsets), *blocks = self.encode(
            [head, *(self._question(question) for question in questions)]
        )
        split = next((i for i, (_, stop) in enumerate(offsets) if stop > end), len(ids))
        return Rows(tuple(ids[:split]), [ids[split:] + block for block, _ in blocks])

    def state_spans(
        self, state: str, question: dict[str, Any]
    ) -> list[tuple[int, int, int]]:
        """The state block's tokens that lie inside the state's text: (token, first character, end)."""
        head, end = self._state(state, (), ())
        start = end - len(state or layout.EMPTY_STATE)
        ((_, offsets),) = self.encode([head])
        return [
            (i, a - start, b - start)
            for i, (a, b) in enumerate(offsets)
            if a >= start and a < b <= end
        ]

    def readouts(
        self,
        state: str,
        question: dict[str, Any],
        listed: Sequence[dict[str, Any]],
    ) -> tuple[int, ...]:
        """A box row's readouts before its last token, as offsets back from it (``prompt.PromptEncoder.readouts``)."""
        parts = self._question(question)
        ((ids, offsets),) = self.encode([parts])
        return tuple(
            boxes.readout_offsets(
                lambda *_, **__: {"input_ids": ids, "offset_mapping": offsets},
                "".join(parts),
            )[:-1]
        )

    def _track(self, target: str, times: Sequence[float]) -> tuple[list[str], str]:
        """One target's prompt after a video's window, and the markers that end it: five a moment, in time order."""
        first, second, last = (self.codes[i] for i in (0, 1, boxes.BINS - 1))
        asked = [
            "Question:",
            f"Track the target through the video.\nTarget: {describe(target)}",
            "",
            "Track:",
            f"For every moment say whether the target is visible ({first}: not visible, {second}: visible), "
            "and give its top, bottom, left and right edges, "
            f"each as a code on a {boxes.BINS}-step scale across the frame: {first} is the top or left side, "
            f"{last} the bottom or right side.",
            "",
            "Reply with the codes.",
        ]
        marks = "\n".join(f"{mark}:" for mark in MARKS)
        suffix = "\n".join(f"{time:.1f} seconds\n{marks}" for time in times)
        return ["\n".join(asked), *layout.GENERATION, suffix], suffix

    def tracks(
        self,
        state: Any,
        times: Sequence[float],
        tokens: Sequence[int],
        asked: Sequence[tuple[str, Sequence[float]]],
    ) -> tuple[Rows, list[tuple[int, ...]]]:
        """A video's window as the base writes one, each pair of frames (``tokens`` soft tokens) behind its time, in
        front of ``state``; a block per target of ``asked`` over its moments; and each block's readouts before its
        last token, as offsets back from it."""
        head = layout.state_parts(state, ())
        shown: list[str] = []
        for time, count in zip(times, tokens, strict=True):
            shown += [f"<{time:.1f} seconds>", layout.VISION_START]
            shown += [*[VIDEO] * count, layout.VISION_END]
        head = [*head[:-1], *shown, head[-1]]
        end = sum(map(len, head)) - 2
        prompts = [self._track(target, moments) for target, moments in asked]
        (ids, offsets), *blocks = self.encode([head, *(parts for parts, _ in prompts)])
        split = next((i for i, (_, stop) in enumerate(offsets) if stop > end), len(ids))
        reads = []
        for (block, places), (parts, suffix) in zip(blocks, prompts, strict=True):
            at, token = sum(map(len, parts)) - len(suffix), 0
            found = []
            for mark in re.finditer(r":(?=\n|$)", suffix):
                while places[token][1] < at + mark.end():
                    token += 1
                found.append(len(block) - 1 - token)
            reads.append(tuple(found[:-1]))
        lead = ids[split:]
        return Rows(tuple(ids[:split]), [lead + block for block, _ in blocks]), reads

    def video_token(self) -> int:
        return int(self.layout.added[str(VIDEO)])

    def code_ids(self) -> list[int]:
        """Each code's token ID, checked to be one token alone and at the readout position."""
        (base, _), *read = self.encode(
            [layout.GENERATION, *([*layout.GENERATION, code] for code in self.codes)]
        )
        for code, token, (ids, _) in zip(
            self.codes, self.layout.code_ids, read, strict=True
        ):
            if ids != [*base, token]:
                raise PackageError(
                    f"code {code!r} is not one token at the readout position"
                )
        return list(self.layout.code_ids)
