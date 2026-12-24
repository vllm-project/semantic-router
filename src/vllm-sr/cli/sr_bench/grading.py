"""Versioned deterministic graders for visible final answers only."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal, TypeAlias

from .agent_task_kernel import score_answer

MCQ_GRADER_VERSION = "sr-bench-mcq-final-v3"
FINAL_GRADER_VERSION = "sr-bench-final-v3"
ARC_MAX_COLOR = 9
ResultKind: TypeAlias = Literal[
    "binary",
    "weighted-rubric-v1",
    "token-coverage-v1",
    "cache-observation-v1",
    "session-observation-v1",
    "mrcr-sequence-ratio-v1",
]
BINARY_RESULT: ResultKind = "binary"
WEIGHTED_RUBRIC_RESULT: ResultKind = "weighted-rubric-v1"
TOKEN_COVERAGE_RESULT: ResultKind = "token-coverage-v1"
CACHE_OBSERVATION_RESULT: ResultKind = "cache-observation-v1"
SESSION_OBSERVATION_RESULT: ResultKind = "session-observation-v1"
MRCR_SEQUENCE_RESULT: ResultKind = "mrcr-sequence-ratio-v1"
# EvalScope 1.8.1 declares the metric in its adapter and the bins in utils:
# https://github.com/modelscope/evalscope/blob/fce1d21391dc2d7b45c9cf0edb9b9e40d526aed3/evalscope/benchmarks/openai_mrcr/openai_mrcr_adapter.py#L53
# https://github.com/modelscope/evalscope/blob/fce1d21391dc2d7b45c9cf0edb9b9e40d526aed3/evalscope/benchmarks/openai_mrcr/utils.py#L8-L17
MRCR_METRIC: str = "mrcr_score"
MRCR_REPORT_VERSION: str = "mrcr-sequence-report-v1"
MRCR_TOKEN_BINS: tuple[tuple[int, int], ...] = (
    (4096, 8192),
    (8192, 16384),
    (16384, 32768),
    (32768, 65536),
    (65536, 131072),
    (131072, 262144),
    (262144, 524288),
    (524288, 1048576),
)


def frozen_result_kind(manifest: dict[str, Any], benchmark: str) -> ResultKind:
    declarations = manifest.get("result_kinds", {})
    if not isinstance(declarations, dict):
        raise ValueError("Frozen result kinds must be an object")
    kind = declarations.get(benchmark, BINARY_RESULT)
    if not isinstance(kind, str) or kind not in {
        BINARY_RESULT,
        WEIGHTED_RUBRIC_RESULT,
        TOKEN_COVERAGE_RESULT,
        CACHE_OBSERVATION_RESULT,
        SESSION_OBSERVATION_RESULT,
        MRCR_SEQUENCE_RESULT,
    }:
        raise ValueError("Unknown frozen result kind")
    return kind


def require_binary_results(manifest: dict[str, Any], operation: str) -> None:
    if any(
        frozen_result_kind(manifest=manifest, benchmark=case["benchmark"])
        != BINARY_RESULT
        for case in manifest["cases"]
    ):
        raise ValueError(
            f"{operation} supports binary results only; non-binary diagnostics require a separate protocol"
        )


def validate_result(kind: ResultKind, result: object) -> None:
    if kind == CACHE_OBSERVATION_RESULT:
        _validate_cache_observation(result)
        return
    if kind == SESSION_OBSERVATION_RESULT:
        _validate_session_observation(result)
        return
    if kind == BINARY_RESULT:
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("correct"), bool)
            or result.get("score") not in {0, 1}
        ):
            raise ValueError("Adapter result requires a terminal binary graded outcome")
        return
    if kind == TOKEN_COVERAGE_RESULT:
        _validate_token_coverage(result)
        return
    if kind == MRCR_SEQUENCE_RESULT:
        _validate_mrcr_sequence_result(result)
        return
    if kind != WEIGHTED_RUBRIC_RESULT:
        raise ValueError("Unknown adapter result kind")
    if not isinstance(result, dict) or result.get("correct") is not None:
        raise ValueError("Weighted rubric results must not claim binary correctness")
    details = result.get("details")
    rubric = details.get("rubric") if isinstance(details, dict) else None
    if not isinstance(rubric, dict):
        raise ValueError("Weighted rubric result requires its rubric breakdown")
    if (
        type(rubric.get("n_negative_triggered")) is not int
        or rubric["n_negative_triggered"] < 0
        or not isinstance(rubric.get("per_section"), dict)
        or not isinstance(rubric.get("verdicts"), list)
        or not rubric["verdicts"]
    ):
        raise ValueError(
            "Weighted rubric result requires criterion and section evidence"
        )
    values = [result.get("score")] + [
        rubric.get(key)
        for key in ("total", "max_positive", "positive_earned", "negative_penalty")
    ]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("Weighted rubric scores and subtotals must be finite numbers")
    score, total, ceiling, positive, penalty = values
    if (
        ceiling <= 0
        or positive < 0
        or positive > ceiling
        or penalty > 0
        or not 0 <= score <= 1
        or not math.isclose(total, positive + penalty, abs_tol=1e-12)
        or not math.isclose(score, max(0.0, min(1.0, total / ceiling)), abs_tol=1e-12)
    ):
        raise ValueError(
            "Weighted rubric score differs from its signed-weight contract"
        )


def _validate_token_coverage(result: object) -> None:
    if (
        not isinstance(result, dict)
        or result.get("correct") is not None
        or not isinstance(result.get("answer"), str)
    ):
        raise ValueError(
            "Token coverage requires a final answer, not binary correctness"
        )
    details = result.get("details")
    coverage = details.get("token_coverage") if isinstance(details, dict) else None
    if not isinstance(coverage, dict):
        raise ValueError("Token coverage requires its expected and matched terms")
    terms = coverage.get("expected_terms")
    if (
        not isinstance(terms, list)
        or not terms
        or any(not isinstance(term, str) or not term for term in terms)
    ):
        raise ValueError("Token coverage requires a positive count of nonempty terms")
    score = result.get("score")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError(
            "Token coverage credit must be finite and bounded by zero and one"
        )
    expected_score, missing = score_answer(
        content=result["answer"], expected_terms=tuple(terms)
    )
    matched = [term for term in terms if term not in missing]
    if (
        score != expected_score
        or coverage.get("matched_terms") != matched
        or coverage.get("missing_terms") != missing
        or coverage.get("full_credit") is not (score == 1.0)
    ):
        raise ValueError("Token coverage differs from native rounded substring credit")


def _validate_mrcr_sequence_result(result: object) -> None:
    if (
        not isinstance(result, dict)
        or result.get("correct") is not None
        or not isinstance(result.get("answer"), str)
    ):
        raise ValueError("MRCR sequence results must not claim binary correctness")
    score = result.get("score")
    details = result.get("details")
    mrcr = details.get("mrcr") if isinstance(details, dict) else None
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
        or not isinstance(mrcr, dict)
        or mrcr.get("version") != MRCR_SEQUENCE_RESULT
        or mrcr.get("native_metric") != MRCR_METRIC
        or type(mrcr.get("source_index")) is not int
        or mrcr["source_index"] < 0
        or type(mrcr.get("bin_index")) is not int
        or not 0 <= mrcr["bin_index"] < len(MRCR_TOKEN_BINS)
        or type(mrcr.get("raw_input_tok_cnt")) is not int
        or mrcr["raw_input_tok_cnt"] < 0
        or type(mrcr.get("total_tok_cnt")) is not int
        or mrcr["total_tok_cnt"] < mrcr["raw_input_tok_cnt"]
    ):
        raise ValueError(
            "MRCR sequence result does not match its native score contract"
        )


def _validate_cache_observation(result: object) -> None:
    if not isinstance(result, dict) or any(
        key not in result or result[key] is not None
        for key in ("answer", "correct", "score")
    ):
        raise ValueError("Cache observations must not claim an answer or quality score")
    details = result.get("details")
    observation = (
        details.get("cache_observation") if isinstance(details, dict) else None
    )
    if (
        not isinstance(observation, dict)
        or observation.get("version") != CACHE_OBSERVATION_RESULT
        or type(observation.get("planned_repeats")) is not int
        or observation["planned_repeats"] < 1
        or type(observation.get("completed_repeats")) is not int
        or observation["completed_repeats"] != observation["planned_repeats"]
    ):
        raise ValueError(
            "Cache observation result requires a completed repeat sequence"
        )


def _validate_session_observation(result: object) -> None:
    if not isinstance(result, dict) or any(
        key not in result or result[key] is not None
        for key in ("answer", "correct", "score")
    ):
        raise ValueError(
            "Session observations must not claim an answer or quality score"
        )
    details = result.get("details")
    observation = (
        details.get("session_observation") if isinstance(details, dict) else None
    )
    if (
        not isinstance(observation, dict)
        or observation.get("version") != SESSION_OBSERVATION_RESULT
        or type(observation.get("planned_turns")) is not int
        or observation["planned_turns"] < 1
        or type(observation.get("completed_turns")) is not int
        or observation["completed_turns"] != observation["planned_turns"]
    ):
        raise ValueError(
            "Session observation result requires a completed frozen turn sequence"
        )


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
