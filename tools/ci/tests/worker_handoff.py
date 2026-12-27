"""Synthetic Actions transport around the real controller, Plan and worker."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import worker_reuse
from ci_plan import digest
from ci_results import make_receipt
from ci_reuse import capture_receipt_handoff, reuse_automatic_results
from manual_ci import receipt_handoff_source
from test_ci_reuse import ENVIRONMENT, archive, plans, transport

RUN = {
    **ENVIRONMENT,
    "GITHUB_EVENT_NAME": "pull_request",
    "GITHUB_RUN_ID": "42",
    "GITHUB_OUTPUT": "",
    "DASHBOARD_TEST_SOURCE": "",
    "GITHUB_RUN_ATTEMPT": "2",
}
TOOLS = "c" * 64


def producer(record, ids):
    evidence = {
        "runtime": "none",
        "device": "none",
        "platform": "linux/amd64",
        "expected_cases": ids,
        "discovered_cases": ids,
        "cases": [{"id": item, "status": "passed"} for item in ids],
    }
    with patch.dict(os.environ, {**RUN, "GITHUB_RUN_ATTEMPT": "1"}):
        worker_reuse.record_origin(evidence, TOOLS)
    return make_receipt(
        record,
        evidence,
        source_sha=record["source_sha"],
        execution_platform="linux/amd64",
        environ=ENVIRONMENT,
    )


def handoff(
    root, paths, producers, *, failed=(), duplicate="", authorized=True, extra=None
):
    previous, plan, _ = plans(paths)
    _, _, env, run, client = transport(root, paths)
    event = Path(env["GITHUB_EVENT_PATH"])
    event.write_text(json.dumps({**json.loads(event.read_text()), "number": 35}))
    record = {
        "repository": "owner/repo",
        "pr_run_id": 42,
        "pr_number": 35,
        "head_sha": run["head_sha"],
        "base_sha": previous["base_sha"],
        "source_sha": previous["source_sha"],
        "plan_sha256": previous["plan_sha256"],
        "controller_run_id": 99,
        "controller_run_attempt": 1,
        "comment_id": 12,
    }
    jobs, artifacts, blobs = [], [], {}

    def add(name, run_id, contents):
        index = len(blobs) + 1
        artifacts.append(
            {
                "id": index,
                "name": name,
                "workflow_run": {"id": run_id},
                "size_in_bytes": 1000,
            }
        )
        blobs[index] = archive(contents)

    add("ci-plan", 42, {"plan.json": previous})
    for name, (job, artifact, receipt) in producers.items():
        jobs.append(
            {
                "name": job,
                "run_id": 42,
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "failure" if name in failed else "success",
            }
        )
        contents = {"result.json": receipt}
        if duplicate == name:
            contents["second.json"] = receipt
        add(artifact, 42, contents)

    for label, data in (extra or {}).items():
        add(label, 42, {})
        blobs[len(blobs)] = data

    def request(endpoint):
        if "/jobs?" in endpoint:
            return {"jobs": jobs}
        if "/artifacts?" in endpoint:
            return {"artifacts": artifacts}
        if endpoint.endswith("workflows/pr.yml"):
            return {"id": 7}
        return run

    client.request.side_effect = request
    client.raw.side_effect = lambda path: blobs[int(path.split("/")[-2])]
    snapshot = capture_receipt_handoff(client, record)
    artifacts.clear()
    if snapshot:
        add("ci-manual-reuse-42-2", 99, {"handoff.json": snapshot})
    output = root / "outputs"
    output.write_text("")
    with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}):
        reuse_automatic_results(
            plan,
            root / "reused",
            client=client,
            environ=env,
            authorization_sources=(
                [receipt_handoff_source(record)] if authorized else []
            ),
        )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return plan, outputs.get("worker_receipts", "{}")


def inputs(root, receipts):
    directory = root / "workers"
    directory.mkdir(exist_ok=True)
    for receipt in receipts:
        (directory / (receipt["id"] + ".json")).write_text(json.dumps(receipt))
    return json.dumps({r["id"]: digest(r) for r in receipts})
