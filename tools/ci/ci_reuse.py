"""Carry validated automatic receipts across attempts of the same PR run."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from manual_ci import (
    PLAN_LIMIT,
    GitHubClient,
    ManualCIError,
    read_artifact,
    receipt_handoff_source,
    write_outputs,
)

PAGE_SIZE = 100
WORKER_CONTRACTS = frozenset({"dashboard"})
FRESH_WORKERS = WORKER_CONTRACTS
HANDOFF_COMPONENTS = frozenset({"cli-unit", "model-runtime"})
HANDOFF_CONTRACTS = HANDOFF_COMPONENTS | {"core"} | WORKER_CONTRACTS
ARTIFACT_ERRORS = (
    ManualCIError,
    KeyError,
    TypeError,
    ValueError,
    AttributeError,
    OSError,
    zipfile.BadZipFile,
    subprocess.TimeoutExpired,
)


def handoff_name(run_id: int, attempt: int) -> str:
    return f"ci-manual-reuse-{run_id}-{attempt}"


def select_receipts(plan: dict, previous: dict, receipts: list[dict]) -> list[dict]:
    """Authorization is not part of a contract; source, base and evidence are."""
    # The controller only transports JSON. The Plan job owns contract validation.
    from ci_plan import digest  # noqa: PLC0415
    from ci_results import make_receipt  # noqa: PLC0415

    if (
        previous.get("schema_version") != 1
        or previous.get("profile") != "pr"
        or previous.get("source_sha") != plan["source_sha"]
        or previous.get("base_sha") != plan["base_sha"]
        or previous.get("plan_sha256")
        != digest(
            {key: value for key, value in previous.items() if key != "plan_sha256"}
        )
    ):
        return []
    old = {record["id"]: record for record in previous["verifications"]}
    selected = []
    for record in plan["verifications"]:
        # Automatic contracts currently have no image dependencies. Do not reuse
        # image consumers without also preserving their exact build receipts.
        if (
            record["execution"] != "automatic"
            or record["images"]
            or old.get(record["id"]) != record
            or record["contract_sha256"]
            != digest(
                {
                    key: value
                    for key, value in record.items()
                    if key != "contract_sha256"
                }
            )
        ):
            continue
        matches = [receipt for receipt in receipts if receipt.get("id") == record["id"]]
        if len(matches) != 1:
            continue
        receipt = matches[0]
        if not isinstance(receipt.get("evidence"), dict):
            continue
        try:
            # Rebuild through the existing evidence validator, requiring hosted
            # Actions observations and exact receipt identity, not just success.
            expected = make_receipt(
                record,
                receipt["evidence"],
                source_sha=plan["source_sha"],
                execution_platform=record["platform"],
                environ={
                    "GITHUB_ACTIONS": "true",
                    "CI_RUNNER_ENVIRONMENT": record["runner_environment"],
                },
            )
            if receipt == expected and receipt["result"] == "success":
                selected.append(receipt)
        except (KeyError, ValueError, TypeError):
            continue
    return selected


def run_artifacts(client, repo: str, run_id: int, name: str) -> list[dict]:
    artifacts = client.request(
        f"repos/{repo}/actions/runs/{run_id}/artifacts?name={name}&per_page={PAGE_SIZE}"
    )["artifacts"]
    return [
        artifact
        for artifact in artifacts
        if artifact.get("name") == name
        and artifact.get("workflow_run", {}).get("id") == run_id
        and not artifact.get("expired")
    ]


def previous_receipts(
    client, repo: str, run_id: int, previous: dict, *, sources: dict | None = None
) -> list[dict]:
    receipts = []
    if sources is None:
        from check_ci_gate import receipt_artifact_names  # noqa: PLC0415

        names = receipt_artifact_names(previous)
    else:
        names = sources.keys()
    page = 1
    while True:
        artifacts = client.request(
            f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page={PAGE_SIZE}&page={page}"
        )["artifacts"]
        for artifact in artifacts:
            if artifact.get("name") not in names or artifact.get("expired"):
                continue
            if (
                artifact.get("workflow_run", {}).get("id") != run_id
                or not 0 < artifact.get("size_in_bytes", 0) <= PLAN_LIMIT
            ):
                continue
            raw = client.raw(
                f"repos/{repo}/actions/artifacts/{int(artifact['id'])}/zip"
            )
            if len(raw) > PLAN_LIMIT:
                continue
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                entries = archive.infolist()
                if sum(entry.file_size for entry in entries) > PLAN_LIMIT:
                    continue
                # Never extract archive paths or execute artifact contents.
                for entry in entries:
                    if entry.filename.endswith(".json"):
                        receipt = json.loads(archive.read(entry))
                        if isinstance(receipt, dict) and (
                            sources is None
                            or receipt.get("id") in sources[artifact["name"]]
                        ):
                            receipts.append(receipt)
        if len(artifacts) < PAGE_SIZE:
            return receipts
        page += 1


def dashboard_reports(client, repo: str, run_id: int) -> str:
    """Keep the original diagnostics with the handoff, without unpacking them here."""
    try:
        artifacts = run_artifacts(client, repo, run_id, "dashboard-framework-evidence")
        if len(artifacts) == 1 and 0 < artifacts[0]["size_in_bytes"] <= PLAN_LIMIT // 2:
            raw = client.raw(
                f"repos/{repo}/actions/artifacts/{int(artifacts[0]['id'])}/zip"
            )
            if 0 < len(raw) <= PLAN_LIMIT // 2:
                return base64.b64encode(raw).decode("ascii")
    except ARTIFACT_ERRORS:
        pass
    return ""


def capture_receipt_handoff(client, record: dict) -> dict | None:
    """Read the completed attempt before Actions removes its artifacts."""
    repo, run_id = record["repository"], record["pr_run_id"]
    endpoint = f"repos/{repo}/actions/runs/{run_id}"
    run = client.request(endpoint)
    attempt = run.get("run_attempt")
    if (
        type(attempt) is not int
        or attempt < 1
        or run.get("id") != run_id
        or run.get("status") != "completed"
        or run.get("event") != "pull_request"
        or run.get("path") != ".github/workflows/pr.yml"
        or run.get("repository", {}).get("full_name") != repo
        or run.get("head_sha") != record["head_sha"]
    ):
        return None
    candidates = run_artifacts(client, repo, run_id, "ci-plan")
    if len(candidates) != 1:
        return None
    previous = read_artifact(client, repo, candidates[0], "plan.json", PLAN_LIMIT)
    if any(
        previous.get(field) != record[field]
        for field in ("plan_sha256", "source_sha", "base_sha")
    ):
        return None
    scheduled = {row["id"] for row in previous["verifications"]} - set(
        previous.get("reused_verification_ids", [])
    )
    if not scheduled & HANDOFF_CONTRACTS:
        return None

    jobs = client.request(f"{endpoint}/attempts/{attempt}/jobs?per_page={PAGE_SIZE}")[
        "jobs"
    ]
    names = Counter(job["name"] for job in jobs)
    passed = {
        job["name"]
        for job in jobs
        if names[job["name"]] == 1
        and job.get("run_id") == run_id
        and job.get("run_attempt") == attempt
        and job.get("status") == "completed"
        and job.get("conclusion") == "success"
    }
    sources = {}
    if (
        "core" in scheduled
        and "CI / Tests / Components / Router / Router Contracts" in passed
    ):
        sources["ci-result-core"] = {"core"}
    components = scheduled & HANDOFF_COMPONENTS
    for batch in previous["component_batches"]:
        name = f"CI / Tests / Components ({batch['display_name']}) / Execute Contracts"
        contracts = components.intersection(row["id"] for row in batch["verifications"])
        if name in passed and contracts:
            sources[f"ci-result-components-{batch['id']}"] = contracts
    if (
        "dashboard" in scheduled
        and "CI / Tests / Components / Dashboard / Application Contracts" in passed
    ):
        sources["ci-result-dashboard"] = {"dashboard"}
    if not sources:
        return None
    # Qualifying receipts are checked again against the current Plan by the reader.
    candidates = previous_receipts(client, repo, run_id, previous, sources=sources)
    counts = Counter(receipt["id"] for receipt in candidates)
    receipts = [
        receipt
        for receipt in candidates
        if counts[receipt["id"]] == 1
        and receipt.get("result") == "success"
        and receipt.get("source_sha") == record["source_sha"]
    ]
    reports = ""
    if any(receipt["id"] == "dashboard" for receipt in receipts):
        reports = dashboard_reports(client, repo, run_id)
        if not reports:
            receipts = [item for item in receipts if item["id"] != "dashboard"]
    current = client.request(endpoint)
    if (
        not receipts
        or current.get("run_attempt") != attempt
        or current.get("status") != "completed"
    ):
        return None
    return {
        "schema_version": 1,
        "repository": repo,
        "pr_number": record["pr_number"],
        "pr_run_id": run_id,
        "head_sha": record["head_sha"],
        "base_sha": record["base_sha"],
        "source_sha": record["source_sha"],
        "from_attempt": attempt,
        "to_attempt": attempt + 1,
        "authorization": receipt_handoff_source(record),
        "plan": previous,
        "receipts": receipts,
        "dashboard_reports": reports,
    }


def controller_receipts(
    client,
    repo: str,
    run_id: int,
    attempt: int,
    plan: dict,
    event: dict,
    sources: list[dict],
    *,
    output: Path | None = None,
) -> list[dict]:
    name = handoff_name(run_id, attempt)
    trusted = {source["controller_run_id"]: source for source in sources}
    artifacts = client.request(
        f"repos/{repo}/actions/artifacts?name={name}&per_page={PAGE_SIZE}"
    )["artifacts"]
    candidates = [
        artifact
        for artifact in artifacts
        if artifact.get("name") == name
        and artifact.get("workflow_run", {}).get("id") in trusted
        and not artifact.get("expired")
    ]
    if len(candidates) != 1:
        return []
    artifact = candidates[0]
    source = trusted[artifact["workflow_run"]["id"]]
    handoff = read_artifact(client, repo, artifact, "handoff.json", PLAN_LIMIT)
    expected = {
        "schema_version": 1,
        "repository": repo,
        "pr_number": event["number"],
        "pr_run_id": run_id,
        "head_sha": event["pull_request"]["head"]["sha"],
        "base_sha": plan["base_sha"],
        "source_sha": plan["source_sha"],
        "from_attempt": attempt - 1,
        "to_attempt": attempt,
        "authorization": source,
    }
    previous = handoff["plan"]
    if (
        any(handoff.get(key) != value for key, value in expected.items())
        or previous.get("plan_sha256") != source["plan_sha256"]
    ):
        return []
    eligible = [
        receipt
        for receipt in handoff["receipts"]
        if receipt.get("id") in HANDOFF_CONTRACTS
    ]
    selected = select_receipts(plan, previous, eligible)
    if output is not None and any(item["id"] == "dashboard" for item in selected):
        directory = output / "workers"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "dashboard.zip").write_bytes(
            base64.b64decode(handoff["dashboard_reports"], validate=True)
        )
    return selected


def reuse_automatic_results(
    plan: dict, output: Path, *, client=None, environ=None, authorization_sources=()
) -> str | None:
    """Stage Gate receipts and return the optional Model Runtime receipt digest."""
    from ci_plan import component_batches, digest  # noqa: PLC0415
    from execution_batches import (  # noqa: PLC0415
        e2e_batches,
        expected_dispatch_jobs,
        platform_batches,
        scheduled_verifications,
    )

    env = os.environ if environ is None else environ
    client = GitHubClient() if client is None else client
    try:
        repo = env["GITHUB_REPOSITORY"]
        run_id, attempt = int(env["GITHUB_RUN_ID"]), int(env["GITHUB_RUN_ATTEMPT"])
        event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
        run = client.request(
            f"repos/{repo}/actions/runs/{run_id}/attempts/{attempt - 1}"
        )
        workflow = client.request(f"repos/{repo}/actions/workflows/pr.yml")
        if (
            env.get("GITHUB_EVENT_NAME") != "pull_request"
            or plan["profile"] != "pr"
            or run.get("id") != run_id
            or run.get("run_attempt") != attempt - 1
            or run.get("status") != "completed"
            or run.get("event") != "pull_request"
            or run.get("repository", {}).get("full_name") != repo
            or run.get("path") != ".github/workflows/pr.yml"
            or run.get("workflow_id") != workflow.get("id")
            or run.get("head_sha") != event["pull_request"]["head"]["sha"]
            or env.get("GITHUB_SHA") != plan["source_sha"]
        ):
            return None
        receipts = []
        model_digest = None
        if authorization_sources and HANDOFF_CONTRACTS.intersection(
            row["id"] for row in plan["verifications"]
        ):
            receipts = controller_receipts(
                client,
                repo,
                run_id,
                attempt,
                plan,
                event,
                authorization_sources,
                output=output,
            )
            if receipts:
                from worker_reuse import stage_inputs  # noqa: PLC0415

                print("Loaded validated CI receipts from the trusted /ci run handoff.")
                stage_inputs(output, receipts, WORKER_CONTRACTS, run_id, attempt)
            # Only the controller checked the producer job in the previous attempt.
            # Pass its test evidence to the worker, outside the Gate's *.json set.
            for receipt in receipts:
                if receipt["id"] == "model-runtime":
                    directory = output / "model-runtime"
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "evidence.json").write_text(
                        json.dumps(receipt["evidence"])
                    )
                    model_digest = digest(receipt)
        if not receipts:
            candidates = run_artifacts(client, repo, run_id, "ci-plan")
            if len(candidates) != 1:
                return None
            previous = read_artifact(
                client, repo, candidates[0], "plan.json", PLAN_LIMIT
            )
            receipts = select_receipts(
                plan, previous, previous_receipts(client, repo, run_id, previous)
            )
    except ARTIFACT_ERRORS:
        # Cache availability must never weaken qualification or block execution.
        print("::notice::Prior CI receipts unavailable; executing automatic checks.")
        return None
    # Prior receipts cannot replace the fresh install or other live worker checks.
    receipts = [
        receipt
        for receipt in receipts
        if receipt["id"] != "model-runtime" and receipt["id"] not in FRESH_WORKERS
    ]
    if not receipts:
        return model_digest
    output.mkdir(parents=True, exist_ok=True)
    for receipt in receipts:
        # Contracts, not archive paths, own these filenames.
        (output / f"{receipt['id']}.json").write_text(json.dumps(receipt) + "\n")
    plan["reused_verification_ids"] = sorted(receipt["id"] for receipt in receipts)
    scheduled = scheduled_verifications(plan)
    plan["component_batches"] = component_batches(scheduled)
    plan["platform_batches"] = platform_batches(scheduled)
    plan["e2e_batches"] = e2e_batches(scheduled)
    plan["expected_dispatch_jobs"] = expected_dispatch_jobs(plan)
    plan["plan_sha256"] = digest(
        {key: value for key, value in plan.items() if key != "plan_sha256"}
    )
    print(f"Reusing {len(receipts)} validated automatic CI receipts from this PR run.")
    return model_digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        record = json.loads(args.authorization.read_text())
        if (
            record["repository"] != os.environ["GITHUB_REPOSITORY"]
            or record["controller_run_id"] != int(os.environ["GITHUB_RUN_ID"])
            or record["controller_run_attempt"] != int(os.environ["GITHUB_RUN_ATTEMPT"])
        ):
            return
        snapshot = capture_receipt_handoff(GitHubClient(), record)
        if snapshot is None:
            return
        payload = json.dumps(snapshot, separators=(",", ":"))
        if len(payload) > PLAN_LIMIT:
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
        write_outputs(
            {"artifact": handoff_name(snapshot["pr_run_id"], snapshot["to_attempt"])}
        )
    except ARTIFACT_ERRORS:
        print("::notice::Could not save prior CI receipts; proceeding with /ci run.")


if __name__ == "__main__":
    main()
