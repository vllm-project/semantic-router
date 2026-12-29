"""A package's prompt for vLLM: the runtime's own encoder for its base, checked before vLLM starts to serve it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from ..families.mobius.bases import BASES, QuestionList
from ..families.mobius.family import MAX_POSITIONS, MAX_TOKENS, fits
from ..families.mobius.prompt import Rows


def longest(rows: Rows) -> int:
    """The tokens of the longest prompt. vLLM needs one more, for the token that its read samples."""
    return len(rows.state) + max(map(len, rows.blocks))


class Prompt:
    """``root`` holds the package's ``tokenizer.json`` and ``chat_template.jinja``."""

    def __init__(self, root: Path, decision: Mapping[str, Any]) -> None:
        base = BASES[decision["base_family"]]
        base.check_template(root)
        self.encoder = base.encoder(root, decision["codes"])
        if self.encoder.code_ids() != list(decision["code_token_ids"]):
            raise ValueError("the tokenizer reads the answer codes as other tokens")
        self.listed = QuestionList.of(decision.get("question_list"), base.always_lists)
        if self.listed.groups:
            raise ValueError(
                "this plugin does not serve a package that reads its questions in groups"
            )
        # What the caller's text may not hold, on a base that would read it as the token.
        self.control: frozenset[str] = frozenset()
        if base.refuses_control_tokens:
            tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            added = tokenizer.get_added_tokens_decoder().values()
            self.control = frozenset(token.content for token in added)

    def rows(
        self, state: str, questions: Sequence[dict[str, Any]], max_model_len: int
    ) -> Rows:
        """The state's tokens and each question's behind it. The state lists the questions, up to as many as the
        package lists and unless the list takes the request past what the model reads or vLLM serves.
        """
        if len(questions) <= self.listed.most:
            rows = self.encoder.rows(state, questions, self.encoder.listed(questions))
            if fits(rows) and longest(rows) < max_model_len:
                return rows
        rows = self.encoder.rows(state, questions, self.encoder.listed([]))
        if not fits(rows):
            raise ValueError(
                f"the request is longer than the model reads: {MAX_TOKENS:,} tokens, and {MAX_POSITIONS:,} for "
                "the state with one question"
            )
        return rows
