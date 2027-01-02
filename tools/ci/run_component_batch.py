#!/usr/bin/env python3
"""Run compatible component contracts with isolated evidence and shared setup."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import worker_reuse
from ci_plan import digest
from ci_results import actual_platform, make_receipt
from execution_batches import contract_minutes, validate_component_batch
from execution_targets import execution_observation
from python_test_evidence import summarize
from verification_catalog import load_catalog
from worker_process import run_command as run_isolated_command
from workflow_evidence import go_cases, junit_cases, plugin_test_cases

ROOT = Path(__file__).resolve().parents[2]


def validate_batch(batch: dict) -> None:
    catalog = load_catalog()
    worker = catalog["component_workers"].get(batch.get("worker"))
    if not worker or batch.get("go") != worker["go"]:
        raise ValueError("component batch has an unknown worker contract")
    records = batch.get("verifications", [])
    for row in records:
        declared = catalog["verifications"].get(row["id"], {})
        if (
            declared.get("executor") != "tools"
            or declared.get("worker") != batch["worker"]
            or row.get("executor") != "tools"
            or row.get("worker") != batch["worker"]
            or row.get("target") != declared.get("target")
            or row.get("contract_sha256")
            != digest(
                {key: value for key, value in row.items() if key != "contract_sha256"}
            )
        ):
            raise ValueError(
                f"component contract differs from its planned worker: {row['id']}"
            )
    validate_component_batch(batch, catalog["component_workers"])


def commands(
    target: str, output: Path, *, reuse_model_runtime: bool = False
) -> list[list[str]]:
    """Keep the maintained Make entrypoints as the owners of discovery."""
    python = str(ROOT / ".venv-agent/bin/python")
    if target == "test-learning-tools":
        return [["make", target], ["make", "test-calibration"]]
    if target == "soak-test":
        return [
            ["make", target, f"SOAK_TEST_REPORT_DIR={output}"],
            [
                python,
                "-m",
                "pytest",
                "bench/test_openai_fault_proxy.py",
                "-q",
                f"--junitxml={output / 'proxy.xml'}",
            ],
        ]
    if target == "test-e2e-unit":
        return [["make", target, f"E2E_UNIT_REPORT_DIR={output}"]]
    if target == "agent-plugins-test":
        return [
            ["make", target, f"AGENT_PLUGINS_TEST_REPORT={output / 'plugin-tests.log'}"]
        ]
    if target == "test-client-matrix":
        return [
            ["make", target, f"CLIENT_MATRIX_REPORT={output / 'client-matrix.json'}"]
        ]
    if target == "model-runtime-test":
        # Resolve dependencies independently of the reference install on every run.
        fresh = ["make", "model-runtime-fresh-check"]
        if reuse_model_runtime:
            return [fresh]
        return [["make", "model-runtime-install"], ["make", target], fresh]
    if target == "recipes-site-test":
        # A change that starts no recipe preview still has its probes' readers,
        # references and compositions checked here.
        return [["make", "recipes-check"], ["make", target]]
    if target in {
        "vllm-sr-test",
        "harness-check",
        "onnx-artifact-test",
        "test-training-contracts",
        "test-provider-mocker",
        "test-bench-tools",
    }:
        return [["make", target]]
    raise ValueError(f"unknown component target: {target}")


def run_command(command: list[str], env: dict, log: Path, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(command, 45 * 60)
    with log.open("a") as stream:
        stream.write("$ " + " ".join(command) + "\n")
        stream.flush()
        result = run_isolated_command(
            command,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=remaining,
        )
    if result.returncode:
        print("\n".join(log.read_text().splitlines()[-100:]), flush=True)
        result.check_returncode()


# Only these offline Python suites can separate discovery from their fresh checks.
# Bench exercises isolated installs. Recipes Site also requires new Node and Go builds.
REQUIRED_SUITES = {
    "learning-tools": (
        "bench/test_agentic_routing_experiment.py::",
        "tools/calibration/recipe/",
        "tools/calibration/tuning/tests/",
        "tools/calibration/systemone_auto/tests/",
        "tools/recipe-lab/tests/",
    ),
    "harness-tools": (
        "tools/ci/tests/",
        "tools/agent/scripts/tests/",
        "tools/test/services/tiny-model/",
    ),
}


def complete_suites(identity: str, evidence: dict) -> bool:
    expected = evidence.get("expected_cases")
    if not expected or expected != evidence.get("discovered_cases"):
        return False
    # Python discovery uses a relative or absolute file before the first "::".
    # Parameters and test names may contain paths from a different suite.
    files = {"/" + item.partition("::")[0].lstrip("/") + "::" for item in expected}
    return all(
        any("/" + prefix in filename for filename in files)
        for prefix in REQUIRED_SUITES[identity]
    )


def same_inventory(record, prior, raw, test_env, log, deadline):
    """Recollect on this worker. Keep probe events out of a fresh fallback."""
    probe = raw / "discovery.jsonl"
    env = {**test_env, "CI_PYTHON_TEST_EVENTS": str(probe)}
    if record["id"] == "learning-tools":
        # Both Make targets keep their normal prerequisites, including the CLI.
        env["PYTEST_ADDOPTS"] = (
            env.get("PYTEST_ADDOPTS", "") + " --collect-only"
        ).strip()
        checks = commands(record["target"], raw)
    else:
        checks = [
            [
                (
                    "python3"
                    if "tiny-model" in suite
                    else str(ROOT / ".venv-agent/bin/python")
                ),
                "-m",
                "python_test_evidence",
                "--discover-unittest",
                suite,
            ]
            for suite in REQUIRED_SUITES["harness-tools"]
        ]
    try:
        for command in checks:
            run_command(command, env, log, deadline)
        current = summarize(probe)["expected_cases"]
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
        return False
    return sorted(current) == sorted(prior["expected_cases"])


def component_evidence(record, source, raw, env, test_env, log, deadline):
    identity = record["id"]
    if identity in REQUIRED_SUITES:
        prior = worker_reuse.candidate(record, source)
        if prior and complete_suites(identity, prior):
            if identity == "harness-tools":
                run_command(["make", "harness-check-static"], env, log, deadline)
            if (
                same_inventory(record, prior, raw, test_env, log, deadline)
                and worker_reuse.environment() == prior["test_origin"]["environment"]
            ):
                print(
                    f"Reusing {identity} tests from attempt {prior['test_origin']['attempt']}"
                )
                return prior

    for command in commands(record["target"], raw):
        run_command(command, test_env, log, deadline)
    evidence = contract_evidence(record, raw)
    if identity in REQUIRED_SUITES and complete_suites(identity, evidence):
        worker_reuse.record_origin(evidence, worker_reuse.environment())
    return evidence


def contract_evidence(record: dict, output: Path) -> dict:
    if record["target"] == "test-e2e-unit":
        return json.loads((output / "evidence.json").read_text())
    if record["target"] == "soak-test":
        cases, expected = go_cases(
            output / "tests.jsonl", output / "inventory.jsonl", set()
        )
        proxy = junit_cases(output / "proxy.xml")
        cases.extend({**case, "id": "proxy:" + case["id"]} for case in proxy)
        expected.extend("proxy:" + case["id"] for case in proxy)
        return {
            "runtime": "none",
            "device": "none",
            "platform": actual_platform(),
            "expected_cases": expected,
            "cases": cases,
        }
    evidence = summarize(output / "python-events.jsonl")
    if record["target"] == "agent-plugins-test":
        # The plugin engine's own cases count beside the plugins' Python tests.
        engine = plugin_test_cases(output / "plugin-tests.log")
        names = [case["id"] for case in engine]
        evidence["expected_cases"] = [*evidence["expected_cases"], *names]
        evidence["discovered_cases"] = [*evidence["discovered_cases"], *names]
        evidence["cases"] = [*evidence["cases"], *engine]
    return evidence


def model_runtime_receipt(record: dict, source: str, env: dict) -> dict | None:
    """Bind the downloaded evidence to Plan's receipt and this worker's observation."""
    expected = env.get("CI_MODEL_RUNTIME_RECEIPT_SHA256")
    if (
        not expected
        or record["id"] != "model-runtime"
        or record["target"] != "model-runtime-test"
        or record["execution"] != "automatic"
        or record["images"]
    ):
        return None
    try:
        path = Path(env["RUNNER_TEMP"]) / "model-runtime-reuse/evidence.json"
        receipt = make_receipt(
            record,
            json.loads(path.read_text()),
            source_sha=source,
            execution_platform=actual_platform(),
            environ=env,
        )
        if receipt["result"] == "success" and digest(receipt) == expected:
            print(
                "Reusing Model Runtime test evidence. Running the fresh-install check."
            )
            return receipt
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    print(
        "::notice::Model Runtime evidence unavailable or invalid. Running all checks."
    )
    return None


def run_batch(batch: dict, output: Path) -> bool:
    validate_batch(batch)
    execution_observation(batch["verifications"][0], actual_platform())
    # A rerun must not qualify stale output from a prior execution.
    output.mkdir(parents=True, exist_ok=False)
    results = output / "results"
    results.mkdir()
    observer = output / "observer"
    observer.mkdir()
    (observer / "sitecustomize.py").write_text(
        "from python_test_evidence import observe_unittest\nobserve_unittest()\n"
    )
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"CI_PYTHON_TEST_EVENTS", "PYTEST_PLUGINS", "PYTHONPATH"}
    }
    failed = []
    for record in batch["verifications"]:
        identity, target = record["id"], record["target"]
        raw = output / "raw" / identity
        raw.mkdir(parents=True)
        (raw / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
        log = raw / "commands.log"
        print(f"::group::{record['display_name']}", flush=True)
        deadline = time.monotonic() + contract_minutes(record) * 60
        try:
            if target == "test-training-contracts":
                python = str(ROOT / ".venv-agent/bin/python")
                for command in (
                    [
                        python,
                        "-m",
                        "pip",
                        "install",
                        "torch==2.10.0",
                        "--index-url",
                        "https://download.pytorch.org/whl/cpu",
                    ],
                    [
                        python,
                        "-m",
                        "pip",
                        "install",
                        "-r",
                        "tools/ci/training-test-requirements.txt",
                    ],
                ):
                    run_command(command, env, log, deadline)
            test_env = dict(env)
            if target not in {"test-e2e-unit", "soak-test"}:
                test_env.update(
                    CI_REPO_ROOT=str(ROOT),
                    CI_PYTHON_TEST_EVENTS=str(raw / "python-events.jsonl"),
                    PYTHONPATH=os.pathsep.join((str(observer), str(ROOT / "tools/ci"))),
                    PYTEST_PLUGINS="python_test_evidence",
                )
            if target == "test-training-contracts":
                test_env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            reused = model_runtime_receipt(record, source, env)
            if reused is not None:
                for command in commands(target, raw, reuse_model_runtime=True):
                    run_command(command, test_env, log, deadline)
                evidence = reused["evidence"]
            else:
                evidence = component_evidence(
                    record, source, raw, env, test_env, log, deadline
                )
            (raw / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            receipt = reused or make_receipt(
                record,
                evidence,
                source_sha=source,
                execution_platform=actual_platform(),
                environ=env,
            )
            (results / f"{identity}.json").write_text(
                json.dumps(receipt, indent=2) + "\n"
            )
            print(
                f"{identity}: {len(evidence['cases'])} required cases passed",
                flush=True,
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as exc:
            failed.append(identity)
            (raw / "failure.txt").write_text(str(exc) + "\n")
            print(f"::error::{identity}: {exc}", flush=True)
        finally:
            print("::endgroup::", flush=True)
    if failed:
        print(f"Failed component contracts: {', '.join(failed)}", flush=True)
    return not failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return 0 if run_batch(json.loads(args.batch), args.output.resolve()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
