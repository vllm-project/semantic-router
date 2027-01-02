"""Carry Dashboard's offline reports through a verified worker handoff."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import zipfile
import zlib
from pathlib import Path

import worker_reuse
from ci_plan import digest
from manual_ci import PLAN_LIMIT, write_outputs

REPORT_DIR = Path(".agent-harness/dashboard")
REPORTS = (
    "backend.jsonl",
    "inventory.jsonl",
    "frontend.json",
    "frontend.xml",
    "browser.xml",
    "wasm/evidence.json",
    "wasm/go-tests.jsonl",
    "wasm/inventory.jsonl",
    "wasm/node-tests.jsonl",
)
FRAMEWORKS = (
    "github.com/vllm-project/semantic-router/dashboard/backend/",
    "dashboard:vitest:",
    "wasm:go-js-wasm:",
    "wasm:node-wasm:",
    "browser:",
)


def complete(evidence: dict) -> bool:
    expected = evidence.get("expected_cases")
    cases = evidence.get("cases")
    if (
        not isinstance(expected, list)
        or not all(isinstance(name, str) for name in expected)
        or not isinstance(cases, list)
        or not all(
            isinstance(case, dict) and isinstance(case.get("id"), str) for case in cases
        )
    ):
        return False
    if "reused_dashboard_attempt" in evidence and evidence.get(
        "reused_dashboard_inventory"
    ) != digest(sorted(expected)):
        return False
    return (
        all(any(item.startswith(prefix) for item in expected) for prefix in FRAMEWORKS)
        and all(item.startswith(FRAMEWORKS) for item in expected)
        and set(expected) == {case["id"] for case in cases}
    )


def report_digest(reports: dict[str, bytes]) -> str:
    return digest(
        {name: hashlib.sha256(data).hexdigest() for name, data in reports.items()}
    )


def annotate(evidence: dict, directory: Path) -> None:
    """Keep the original attempt visible and never forward a transfer twice."""
    if attempt := os.environ.get("DASHBOARD_TEST_SOURCE"):
        # The fresh browser JUnit report defines its own inventory. Require every
        # prior case as well, even when a partial report contains some passes.
        evidence["reused_dashboard_attempt"] = attempt
        evidence["reused_dashboard_inventory"] = os.getenv("DASHBOARD_TEST_INVENTORY")
        if not complete(evidence):
            raise ValueError("incomplete Dashboard qualification after reuse")
        return
    if not complete(evidence):
        return
    try:
        if sum((directory / name).stat().st_size for name in REPORTS) > PLAN_LIMIT:
            return
        reports = {name: (directory / name).read_bytes() for name in REPORTS}
    except OSError:
        return
    worker_reuse.record_origin(evidence, worker_reuse.environment())
    if "test_origin" in evidence:
        evidence["test_origin"]["reports"] = report_digest(reports)


def restore(record: dict, source: str, directory: Path) -> bool:
    evidence = worker_reuse.candidate(record, source)
    if not evidence or not complete(evidence):
        return False
    origin = evidence["test_origin"]
    if origin["environment"] != worker_reuse.environment():
        return False
    try:
        with zipfile.ZipFile(worker_reuse.INPUTS / "dashboard.zip") as archive:
            names = archive.namelist()
            if (
                any(names.count(name) != 1 for name in REPORTS)
                or sum(entry.file_size for entry in archive.infolist()) > PLAN_LIMIT
            ):
                return False
            reports = {name: archive.read(name) for name in REPORTS}
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, zlib.error):
        return False
    if report_digest(reports) != origin.get("reports"):
        return False
    # Write only fixed report names. Playwright must supply new browser.xml.
    for name, data in reports.items():
        path = directory / ("prior-browser.xml" if name == "browser.xml" else name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    write_outputs(
        {
            "attempt": origin["attempt"],
            "inventory": digest(sorted(evidence["expected_cases"])),
        }
    )
    print(
        f"Validated Dashboard offline reports from run {origin['run']}, attempt {origin['attempt']}."
    )
    return True


if __name__ == "__main__":
    verification = json.loads(os.environ["VERIFICATION"])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    restore(verification, sha, REPORT_DIR)
