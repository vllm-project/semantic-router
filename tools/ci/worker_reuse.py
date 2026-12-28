"""Transport test evidence to a scheduled worker, outside the Gate receipt set."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

from ci_plan import digest
from ci_results import actual_platform, make_receipt
from manual_ci import write_outputs

INPUTS = Path(".agent-harness/ci/worker-inputs")


def environment() -> str | None:
    """Unknown or changed runner images and dependencies require fresh tests."""
    image = [os.getenv(key) for key in ("ImageOS", "ImageVersion")]
    if not all(image):
        return None
    try:
        versions = [
            subprocess.check_output(command, text=True, timeout=10).strip()
            for command in (
                ["go", "version"],
                ["node", "--version"],
                ["npm", "--version"],
            )
        ]
        packages = sorted((d.name, d.version) for d in distributions())
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, KeyError):
        return None
    return digest(
        [image, sys.version, os.getenv("GITHUB_WORKSPACE"), packages, versions]
    )


def record_origin(evidence: dict, tools: str | None) -> None:
    """Only fresh tests can supply the immediately following attempt."""
    if (
        tools
        and os.getenv("GITHUB_EVENT_NAME") == "pull_request"
        and os.getenv("GITHUB_RUN_ID")
        and os.getenv("GITHUB_RUN_ATTEMPT")
    ):
        evidence["test_origin"] = {
            "run": os.environ["GITHUB_RUN_ID"],
            "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
            "environment": tools,
            "inventory": digest(evidence["expected_cases"]),
        }


def stage_inputs(
    output: Path, receipts: list[dict], eligible: frozenset, run_id: int, attempt: int
) -> None:
    """Call only for receipts validated against the authorized controller handoff."""
    hashes = {}
    for receipt in receipts:
        name = receipt["id"]
        origin = receipt["evidence"].get("test_origin", {})
        if (
            name not in eligible
            or not isinstance(origin, dict)
            or origin.get("run") != str(run_id)
            or origin.get("attempt") != str(attempt - 1)
        ):
            continue
        directory = output / "workers"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{name}.json").write_text(json.dumps(receipt))
        hashes[name] = digest(receipt)
    if hashes:
        write_outputs({"worker_receipts": json.dumps(hashes, separators=(",", ":"))})


def candidate(record: dict, source: str) -> dict | None:
    """Bind a downloaded input to this Plan and the actual worker before use."""
    name = record["id"]
    try:
        expected = json.loads(os.getenv("CI_WORKER_RECEIPTS") or "{}").get(name)
        if (
            not expected
            or os.getenv("GITHUB_EVENT_NAME") != "pull_request"
            or record["execution"] != "automatic"
            or record["images"]
        ):
            return None
        receipt = json.loads((INPUTS / f"{name}.json").read_text())
        evidence = receipt["evidence"]
        origin = evidence["test_origin"]
        current_attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
        if (
            digest(receipt) != expected
            or receipt["result"] != "success"
            or origin["run"] != os.environ["GITHUB_RUN_ID"]
            or origin["attempt"] != str(current_attempt - 1)
            or not origin["environment"]
            or origin["inventory"] != digest(evidence["expected_cases"])
            or {c["id"] for c in evidence["cases"]} != set(evidence["expected_cases"])
            or receipt
            != make_receipt(
                record,
                evidence,
                source_sha=source,
                execution_platform=actual_platform(),
            )
        ):
            return None
        return evidence
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
