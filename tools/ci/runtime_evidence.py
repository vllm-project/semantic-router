#!/usr/bin/env python3
"""Adapt platform, local-stack and Preview framework results for the CI gate."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from http import HTTPStatus
from pathlib import Path

from run_model_tests import required_inventory

ROOT = Path(__file__).resolve().parents[2]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def host_platform() -> str:
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(
        platform.machine(), platform.machine()
    )
    return platform.system().lower() + "/" + arch


def models_evidence(directory: Path) -> dict:
    report = read(directory / "results.json")
    actual_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    if report["source_sha"] != actual_sha:
        raise ValueError("Model evidence source differs from the checked-out commit")
    if (report["runtime"], report["device"]) != ("model-runtime", "cpu"):
        raise ValueError("Model suite qualifies the model runtime on CPU only")
    inventory = [
        (suite["package"], name)
        for suite in report["suites"]
        for name in suite["expected"]
    ]
    if len(inventory) != len(set(inventory)) or set(inventory) != required_inventory():
        raise ValueError(
            "Model evidence case inventory differs from the required inventory"
        )
    cases, expected = [], []
    seen_process = set()
    for suite in report["suites"]:
        prefix = suite["package"] + ":"
        expected.extend(prefix + name for name in suite["expected"])
        for field in ("passed", "skipped", "failed"):
            cases.extend(
                {"id": prefix + name, "status": field} for name in suite[field]
            )
        if suite["exit_code"] and (
            not suite["failed"] or suite.get("package_failed", False)
        ):
            process_id = prefix + "process"
            if process_id not in seen_process:
                seen_process.add(process_id)
                cases.append({"id": process_id, "status": "failed"})
    return {
        "runtime": "model-runtime",
        "device": "cpu",
        "platform": host_platform(),
        "models": report["models"],
        "cases": cases,
        "expected_cases": expected,
        "discovered_cases": [case["id"] for case in cases],
    }


def local_evidence(directory: Path, suite: str) -> dict:
    report = read(directory / f"{suite}-test-report.json")
    if suite == "cli":
        smoke = read(directory / "dev-smoke-report.json")
        case = "tools/test/smoke/test-local-up-router.sh"
        if smoke.get("expected_cases") != [case] or smoke.get("cases") != [
            {"id": case, "status": "passed"}
        ]:
            raise ValueError(
                "local development launcher did not complete its routed request"
            )
        report = {
            **report,
            "expected_cases": [*report["expected_cases"], case],
            "cases": [*report["cases"], *smoke["cases"]],
        }
    return {
        **report,
        "runtime": "model-runtime",
        "device": "cpu",
        "platform": host_platform(),
    }


def recipe_cases(evaluation: dict, prefix: str) -> list[dict]:
    # Probes are observations in an authored evaluation, with per-decision and
    # stress acceptance policies. Preserve those policies rather than silently
    # replacing them with a new 100% accuracy threshold in the receipt adapter.
    cases = [
        {
            "id": prefix + "request:" + item["id"],
            "status": (
                "passed"
                if HTTPStatus.OK
                <= item.get("http_status", 0)
                < HTTPStatus.MULTIPLE_CHOICES
                and not item.get("error")
                else "failed"
            ),
            "matched": item["matched"],
        }
        for item in evaluation["results"]
    ]
    cases.append(
        {
            "id": prefix + "acceptance",
            "status": (
                "passed"
                if evaluation["passed"] and evaluation["execution"]["complete"]
                else "failed"
            ),
        }
    )
    return cases


def planned_recipe_inventories() -> list:
    """The CPU recipes recipe conformance plans, by source: the recipes tree's
    bundles too once make recipes-bundles composed them."""
    sys.path.insert(0, str(ROOT / "tools/calibration/recipe"))
    from recipe_conformance import (  # noqa: PLC0415 - only Preview needs calibration tooling
        cpu_inventory,
        discover_inventory,
    )
    from recipe_conformance_sources import (  # noqa: PLC0415
        RECIPE_BUNDLES_SUBDIR,
        discover_source_inventories,
    )

    bundles = ROOT / RECIPE_BUNDLES_SUBDIR
    return discover_source_inventories(
        ROOT / "config/recipes",
        lambda root: cpu_inventory(discover_inventory(root)),
        bundles if bundles.is_dir() else None,
    )


def recipe_evidence(directory: Path) -> dict:
    sys.path.insert(0, str(ROOT / "tools/calibration/recipe"))
    from recipe_conformance import load_probe_manifest  # noqa: PLC0415
    from recipe_conformance_sources import (  # noqa: PLC0415
        CI_SHARDS_PER_SOURCE,
        source_matrix_payload,
    )

    inventories = planned_recipe_inventories()
    cases, expected, identities = [], [], []
    for job in source_matrix_payload(inventories, CI_SHARDS_PER_SOURCE, ROOT)[
        "include"
    ]:
        identities.extend(read(directory / f"image-{job['shard']}.json"))
    for item in inventories:
        source = item.source
        for recipe in item.recipes:
            _, probes = load_probe_manifest(
                source.recipes_root / recipe.name / "probes.yaml"
            )
            prefix = source.name + ":" + recipe.name + ":"
            expected.extend(prefix + "request:" + probe.probe_id for probe in probes)
            expected.append(prefix + "acceptance")
            report = read(
                directory / source.report_subdir / recipe.name / "eval-report.json"
            )
            cases.extend(recipe_cases(report["evaluation"], prefix))
    return {
        "runtime": "model-runtime",
        "device": "cpu",
        "platform": host_platform(),
        "cases": cases,
        "expected_cases": expected,
        "artifacts": identities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind",
        choices=["local", "recipes", "models"],
    )
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=["cli", "memory"], default="cli")
    args = parser.parse_args()
    if args.kind == "models":
        result = models_evidence(args.directory)
    elif args.kind == "local":
        result = local_evidence(args.directory, args.suite)
    else:
        result = recipe_evidence(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
