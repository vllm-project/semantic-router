"""Receipts for the unified RSI control plane."""

from __future__ import annotations

import json
from typing import Any

SCHEMA_VERSION = "vllm-sr.rsi.v1"

STATUS_COMPLETED = "completed"
STATUS_CANDIDATE_FAILURE = "candidate_failure"
STATUS_INCONCLUSIVE = "inconclusive"

EXIT_OK = 0
EXIT_CANDIDATE_FAILURE = 2
EXIT_INCONCLUSIVE = 3


def dump(receipt: dict[str, Any]) -> str:
    return json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True)


def exit_code(receipt: dict[str, Any]) -> int:
    status = receipt.get("status")
    if status == STATUS_INCONCLUSIVE:
        return EXIT_INCONCLUSIVE
    if (
        status == STATUS_CANDIDATE_FAILURE
        or receipt.get("accepted") is False
        or receipt.get("passed") is False
    ):
        return EXIT_CANDIDATE_FAILURE
    return EXIT_OK


def receipt(
    stage: str, *, status: str = STATUS_COMPLETED, **fields: Any
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "status": status,
    }
    payload.update(fields)
    return payload


def inconclusive(stage: str, reason: str, **fields: Any) -> dict[str, Any]:
    return receipt(stage, status=STATUS_INCONCLUSIVE, reason=reason, **fields)


def candidate_failure(stage: str, reason: str, **fields: Any) -> dict[str, Any]:
    return receipt(stage, status=STATUS_CANDIDATE_FAILURE, reason=reason, **fields)
