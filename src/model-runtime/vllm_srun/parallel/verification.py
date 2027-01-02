"""Check the text group's answers through the ordinary serving path."""

from __future__ import annotations

from typing import Any

from ..plugins.base import ModelFamily, VerifiedPackage
from ..plugins.binding import FamilyFrontend, Reference
from ..plugins.decisions import SUM_TOLERANCE, well_formed
from ..supervision.readiness import GoldenResult, drift, golden_check, qualified


def _bounded(value: object, maximum: int) -> bool:
    # A weighted level sum inherits the probability sum's rounding error.
    margin = max(1, maximum) * SUM_TOLERANCE
    return isinstance(value, float) and -margin <= value <= maximum + margin


def _complete(questions: dict[str, Any], answers: dict[str, Any]) -> bool:
    """Guard against two identically incomplete responses, even without a record.

    The decision comparator checks only the reference questions that were
    answered. The MOBIUS-1 startup request must answer every core question.
    """
    if (
        not questions
        or not isinstance(answers, dict)
        or answers.keys() != questions.keys()
    ):
        return False
    for name, question in questions.items():
        value = answers[name]
        kind = question["type"]
        if (
            not isinstance(value, dict)
            or value.get("type") != kind
            or not well_formed(value)
        ):
            return False
        if kind == "noul":
            continue
        if not _bounded(value.get("confidence"), 1):
            return False
        criteria = question["criteria"]
        probabilities = value["probabilities"]
        if kind == "choice":
            # The release breaks ties by the question's original option order.
            if set(probabilities) != set(criteria) or value.get("choice") != max(
                criteria, key=probabilities.__getitem__
            ):
                return False
        elif kind == "score":
            legend = {str(i): text for i, text in enumerate(criteria)}
            if (
                value.get("legend") != legend
                or set(probabilities) != set(legend)
                or not _bounded(value.get("score"), len(legend) - 1)
            ):
                return False
        else:
            return False
    return True


def verify_text(
    family: ModelFamily,
    package: VerifiedPackage,
    frontend: FamilyFrontend[Any, Any],
    reference: Reference,
    *,
    accelerator: str,
    arch: str | None = None,
    dtype: str = "auto",
) -> GoldenResult:
    """Use the selected accelerator, validated architecture and resolved dtype.

    The published BF16 precision uses the plain (auto) reference key. Neither
    an entry for a different accelerator nor the group's first response is an
    independent reference for this deployment.
    """
    goldens = family.golden(package)
    if not goldens or frontend.info.model_sha256 != package.model_sha256:
        return GoldenResult(
            "failed", detail="missing or mismatched MOBIUS startup request"
        )
    hardware = f"{accelerator}:{arch}" if arch else None
    runs = 0

    def run(surface: str, body: dict[str, Any]) -> dict[str, Any]:
        nonlocal runs
        response = reference(surface, body)
        runs += 1
        if not isinstance(response.get("answers"), dict):
            return {}
        values = frontend.golden_values(surface, response)
        return values if _complete(body["questions"], values) else {}

    def compare(
        surface: str,
        values: dict[str, Any],
        expected: dict[str, Any],
        tolerance: float,
    ) -> tuple[int, int] | None:
        if not values or (expected and values.keys() != expected.keys()):
            return None
        if not expected:
            return frontend.golden_compare(surface, values, expected, tolerance)
        # The decision comparator checks probabilities. Splitting a projection
        # can also change a close choice or amplify small probability changes
        # in a score or confidence. Check the served fields once per question.
        matched = 0
        for name, record in expected.items():
            answer = values[name]
            counts = frontend.golden_compare(
                surface, {name: answer}, {name: record}, tolerance
            )
            if counts is None or counts[0] != 1:
                return None
            difference = drift(answer, record)
            if difference is not None and difference <= tolerance:
                matched += counts[1]
        return len(expected), matched

    # An explicitly empty record is broken. It must not look like the
    # absence of a recording or fall back to a less specific reference.
    for golden in goldens:
        records = golden.get("expected") or {}
        key = qualified(hardware or accelerator, dtype)
        if key not in records:
            key = qualified(accelerator, dtype)
        if key in records and not _complete(golden["body"]["questions"], records[key]):
            return GoldenResult(
                "failed",
                reference=key,
                detail=f"malformed {accelerator.upper()} reference",
            )

    result = golden_check(run, compare, goldens, accelerator, hardware, dtype)
    if result.status == "unverified":
        result.detail = f"{runs} {accelerator.upper()} self-checks passed without a matching reference"
    return result
