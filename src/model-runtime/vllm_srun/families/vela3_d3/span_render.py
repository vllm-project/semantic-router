"""Span prompts of the Vela 3.0 d3 sizes: d3's own prompt over a target part, in word-aligned windows.

A window's prompt is the state (the target part's text; several parts as
``<role>:`` blocks), the question and one option line per label
(``<code>: <label>[: <description>]``). Targets over ``MAX_TARGET`` tokens
split into windows of at most ``WINDOW`` tokens, ``STRIDE`` apart, that start
and end on word boundaries.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...text import bounds
from ..decision3.prompt import GENERATION, PromptEncoder, opening
from ..vela2.words import words_of

WINDOW, STRIDE, MAX_TARGET = 1800, 1536, 2048


@dataclass(frozen=True)
class Window:
    """One forward of a span question: its token IDs, the target words' first tokens and offsets, the option lines."""

    ids: tuple[int, ...]
    word_tokens: tuple[int, ...]
    word_offsets: tuple[tuple[int, int], ...]
    option_ranges: tuple[tuple[int, int], ...]


def windows(firsts: np.ndarray, count: int) -> list[tuple[int, int]]:
    """Word-aligned token windows of at most ``WINDOW`` tokens, ``STRIDE`` apart.

    A window ends at the last word start before ``WINDOW`` tokens (or the
    target's end) and the next starts at the first word start ``STRIDE`` or
    more tokens in, as the released planner does, in O(n log n).
    """
    starts = sorted({int(x) for x in firsts})
    if not starts:
        return [(0, count)]
    out, a = [], starts[0]
    while True:
        limit = a + WINDOW
        if limit >= count:
            b = count
        else:
            last = bisect_left(starts, limit) - 1
            b = starts[last] if last >= 0 and starts[last] > a else limit
        out.append((a, b))
        if b >= count:
            break
        following = bisect_left(starts, a + STRIDE)
        a = (
            starts[following]
            if following < len(starts) and starts[following] < b
            else b
        )
    return out


class Renderer:
    """Renders a span question's windows with the base's prompt encoder and answer codes."""

    def __init__(self, prompts: PromptEncoder, codes: list[str]):
        self.prompts = prompts
        self.codes = codes

    @staticmethod
    def state(parts: list[tuple[str, str]], target: str, text: str) -> tuple[str, int]:
        if len(parts) == 1:
            return text, 0
        blocks, start, position = [], 0, 0
        for role, value in parts:
            header = f"{role}:\n"
            body = text if role == target else value
            if role == target:
                start = position + len(header)
            blocks.append(header + body)
            position += len(header) + len(body) + 2
        return "\n\n".join(blocks), start

    def window(
        self,
        parts: list[tuple[str, str]],
        target: str,
        question: str,
        labels: list[tuple[str, str]],
        text: str,
        shift: int,
        cache: dict[Any, Any] | None = None,
    ) -> Window:
        state, start = self.state(parts, target, text)
        prefix_key = ("prefix", state, text, start)
        cached_prefix = cache.get(prefix_key) if cache is not None else None
        if cached_prefix is None:
            open_parts = opening()
            text_start = sum(len(p) for p in open_parts) + len("State:\n") + start
            prefix_enc = (
                cache.get(("prefix_enc", id(self.prompts), state))
                if cache is not None and state
                else None
            )
            if prefix_enc is None:
                prefix_prompt = [
                    *open_parts,
                    f"State:\n{state if state else '(empty)'}\n\n",
                ]
                prefix_enc = self.prompts.encode(prefix_prompt)
            p_offsets = np.asarray(prefix_enc.offsets, dtype=np.int32).reshape(-1, 2)
            words = words_of(text, p_offsets - text_start)
            cached_prefix = (
                tuple(prefix_enc.ids),
                tuple(int(t) for t in words.first),
                tuple((int(a), int(b)) for a, b in words.offsets),
            )
            if cache is not None:
                cache[prefix_key] = cached_prefix
        prefix_ids, word_tokens, base_word_offsets = cached_prefix
        prefix_len = len(prefix_ids)

        options = [
            f"{code}: {name if not description else name + ': ' + description}"
            for code, (name, description) in zip(self.codes, labels, strict=False)
        ]
        q_head = [
            "Question:",
            question,
            "",
            "Options:",
        ]
        suffix_text = "\n".join(
            q_head + options + ["", "Reply with only the code of the best option."]
        )
        suffix_enc = self.prompts.encode([suffix_text, *GENERATION])
        s_offsets = np.asarray(suffix_enc.offsets, dtype=np.int32).reshape(-1, 2)
        position = len("\n".join(q_head)) + 1
        ranges = []
        begins, ends = s_offsets[:, 0], s_offsets[:, 1]
        for line in options:
            inside = np.nonzero((begins < position + len(line)) & (ends > position))[0]
            ranges.append((prefix_len + int(inside[0]), prefix_len + int(inside[-1])))
            position += len(line) + 1
        word_offsets = (
            base_word_offsets
            if shift == 0
            else tuple((a + shift, b + shift) for a, b in base_word_offsets)
        )
        return Window(
            ids=prefix_ids + tuple(suffix_enc.ids),
            word_tokens=word_tokens,
            word_offsets=word_offsets,
            option_ranges=tuple(ranges),
        )

    def read(self, text: str, budget: int | None) -> Any:
        """The target's encoding, or None when it holds more than ``budget`` tokens.

        A target within the budget is read whole, since its windows cover all
        of it. A longer one is read only one token past the budget, and not at
        all when it is certainly longer.
        """
        tokenizer = self.prompts.text
        if budget is None:
            return tokenizer.encode(text, add_special_tokens=False)
        if bounds.surely_over(tokenizer, text, budget):
            return None
        read = bounds.read(tokenizer, text, budget + 1)
        return read.encoding if read.tokens <= budget else None

    def windows(
        self,
        parts: list[tuple[str, str]],
        target: str,
        question: str,
        labels: list[tuple[str, str]],
        budget: int | None = None,
        cache: dict[Any, Any] | None = None,
    ) -> tuple[list[Window], int] | None:
        """The question's windows and its target's token count.

        None for a target of more than ``budget`` tokens, before any window is
        rendered.
        """
        text = dict(parts)[target]
        read_key = ("read", text, budget)
        if cache is not None and read_key in cache:
            encoding = cache[read_key]
        else:
            encoding = self.read(text, budget)
            if cache is not None:
                cache[read_key] = encoding
        if encoding is None:
            return None
        count = len(encoding.ids)
        if count <= MAX_TARGET:
            return [
                self.window(parts, target, question, labels, text, 0, cache=cache)
            ], count
        slices_key = ("slices", text, budget)
        if cache is not None and slices_key in cache:
            slices = cache[slices_key]
        else:
            offsets = np.asarray(encoding.offsets, dtype=np.int32).reshape(-1, 2)
            firsts = words_of(text, offsets).first
            slices = [
                (int(offsets[a][0]), int(offsets[b - 1][1]))
                for a, b in windows(firsts, count)
            ]
            if cache is not None:
                cache[slices_key] = slices
        out = [
            self.window(
                parts, target, question, labels, text[start:end], start, cache=cache
            )
            for start, end in slices
        ]
        return out, count
