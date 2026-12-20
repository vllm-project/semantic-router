"""Versioned deterministic graders for visible final answers only."""

from __future__ import annotations

import json
import re

MCQ_GRADER_VERSION = "sr-bench-mcq-final-v3"
FINAL_GRADER_VERSION = "sr-bench-final-v3"
ARC_MAX_COLOR = 9

_STRICT_ANSWER = re.compile(r"(?:ANSWER\s*:\s*)?\(?([A-J])\)?[.]?", re.IGNORECASE)
# Avoid pairing multiplication signs with later emphasis or splitting identifiers.
# A closing marker after a colon may directly precede the choice, as in *Answer:*A.
_MARK = re.compile(
    r"(\*{1,3})(?=\S)([^*\r\n]*[^*\s])\1(?!\**[A-Za-z0-9])"
    r"|(\*{1,3})(?=\S)([^*\r\n]*[A-Za-z0-9:])\3"
    r"|(?<![A-Za-z0-9_])(_{1,3})(?=\S)([^_\r\n]*[^_\s])"
    r"(?:(?<=:)\5|\5(?!_*[A-Za-z0-9]))"
    r"|`([^`\r\n]+)`"
)
_TAIL_GUARD = r"(?![*_`]*[A-Za-z0-9_])"
_LABEL = r"\(?(?P<choice>[A-J])\)?" + _TAIL_GUARD
# Consume an attached qualifier so matching cannot restart at "answer:"
# inside a malformed declaration such as "fooFinal answer: A".
_DECLARATION = re.compile(
    r"\b(?:the\s+(?:correct\s+|final\s+)?answer\s+is\b|"
    r"(?:(?P<attached>\w+)?(?:final|correct)\s+)?answer\s*:)\s*" + _LABEL,
    re.IGNORECASE,
)
_ALTERNATIVE = re.compile(r"\s*(?:or|and|/|,)\s*" + _LABEL, re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*([A-J])\s*\}", re.IGNORECASE)


def _unwrapped(text):
    # Each pass removes paired delimiters and can expose another nested span.
    while (plain := _MARK.sub(r"\2\4\6\7", text)) != text:
        text = plain
    return text


def _is_answer_line(line):
    if _STRICT_ANSWER.fullmatch(line):
        return True
    declaration = _DECLARATION.fullmatch(line.removesuffix("."))
    return declaration is not None and not declaration["attached"]


def multiple_choice_grade(case, final):
    """Accept explicit, unambiguous answers without guessing from prose.

    This is sr-bench's conservative adapter, not the upstream last-letter
    heuristic. Markdown is presentation; conflicting declarations are ambiguous.
    Format compliance remains independent from capability correctness.
    """
    text = final.strip()
    strict = _STRICT_ANSWER.fullmatch(text)
    text = _unwrapped(text)
    candidates = set()
    # Transport owns channel separation. An unresolved thinking boundary must
    # never become an answer source for direct/offline grader callers either.
    if "<think>" not in text and "</think>" not in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        standalone = [
            match.group(1).upper()
            for line in lines
            if (match := _STRICT_ANSWER.fullmatch(line))
        ]
        # A leading answer line may be followed by explanation. Other isolated
        # letters are not an answer unless part of an explicit declaration.
        if lines and _is_answer_line(lines[0]):
            candidates.update(standalone)
        for match in _DECLARATION.finditer(text):
            if match["attached"]:
                continue
            candidates.add(match["choice"].upper())
            tail = text[match.end() :]
            while alternative := _ALTERNATIVE.match(tail):
                candidates.add(alternative["choice"].upper())
                tail = tail[alternative.end() :]
        candidates.update(m.group(1).upper() for m in _BOXED.finditer(text))
    answer = next(iter(candidates)) if len(candidates) == 1 else None
    correct = answer is not None and answer == str(case["answer"]).upper()
    return {
        "answer": answer,
        "correct": correct,
        "score": float(correct),
        "details": {
            "grader_version": MCQ_GRADER_VERSION,
            "strict_format": strict is not None,
            "answer_status": (
                "parsed" if answer else "ambiguous" if candidates else "unparsed"
            ),
        },
    }


def basic_grade(case, final):
    expected = case["answer"]
    if case["benchmark"] in {"mmlu-pro", "gpqa-diamond"}:
        return multiple_choice_grade(case, final)
    if case["benchmark"] == "arc-agi-2":
        try:
            answer = json.loads(final)

            def valid_grid(grid):
                return (
                    isinstance(grid, list)
                    and bool(grid)
                    and bool(grid[0])
                    and all(
                        isinstance(row, list)
                        and len(row) == len(grid[0])
                        and all(type(x) is int and 0 <= x <= ARC_MAX_COLOR for x in row)
                        for row in grid
                    )
                )

            valid = (
                (
                    isinstance(answer, list)
                    and bool(answer)
                    and all(valid_grid(grid) for grid in answer)
                )
                if case.get("metadata", {}).get("output_format") == "grids"
                else valid_grid(answer)
            )
        except (ValueError, TypeError):
            answer = None
            valid = False
        correct = valid and answer == expected
        return {
            "answer": answer,
            "correct": correct,
            "score": float(correct),
            "details": {"valid_grid": valid},
        }
    raise ValueError("No basic grader for benchmark")
