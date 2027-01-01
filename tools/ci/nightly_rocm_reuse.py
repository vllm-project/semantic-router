#!/usr/bin/env python3
"""Adopt the published Main ROCm build for the same scheduled Nightly revision."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import image_artifacts as artifacts
from nightly_tags import OURS, ownership, registry_manifest

REPO = "vllm-project/semantic-router"
IMAGE = "vllm-sr-rocm"


def github_json(endpoint: str) -> dict:
    return json.loads(
        subprocess.check_output(["gh", "api", f"repos/{REPO}/{endpoint}"], timeout=30)
    )


def download(run_id: int, name: str, directory: Path) -> None:
    subprocess.run(
        [
            "gh",
            "run",
            "download",
            str(run_id),
            "--repo",
            REPO,
            "--name",
            name,
            "--dir",
            str(directory),
        ],
        check=True,
        timeout=720 if name == f"ci-image-{IMAGE}" else 60,
    )


def successful_main(run: dict, sha: str) -> bool:
    return (
        run["path"] == ".github/workflows/main.yml"
        and run["head_sha"] == sha
        and run["head_branch"] == "main"
        and run["event"] == "push"
        and run["status"] == "completed"
        and run["conclusion"] == "success"
        and run["run_attempt"] == 1
        and run["repository"]["full_name"] == REPO
        and run["head_repository"]["full_name"] == REPO
    )


def adopt(output: Path) -> None:
    sha = artifacts.source_sha()
    date = artifacts.run_date()
    build_args = os.environ["CI_IMAGE_BUILD_ARGS"].splitlines()
    runs = github_json(
        f"actions/workflows/main.yml/runs?branch=main&event=push&head_sha={sha}&per_page=20"
    )["workflow_runs"]
    run = next((item for item in runs if successful_main(item, sha)), None)
    if run is None:
        raise ValueError("No successful first-attempt Main run for this revision")
    run_id = run["id"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging)
        summary = root / "receipt"
        download(run_id, f"ci-build-image-{IMAGE}", summary)
        original_receipt = summary / "manifest.json"
        original_bytes = original_receipt.read_bytes()
        receipt = json.loads(original_bytes)
        if (
            receipt["schema"] != 1
            or receipt["id"] != IMAGE
            or receipt["source_sha"] != sha
            or receipt["mode"] != "main"
            or receipt["tag"] != ""
            or "reused_from" in receipt
            or receipt["build_args"] != build_args
            or [image["platform"] for image in receipt["images"]] != ["linux/amd64"]
        ):
            raise ValueError(
                "Main ROCm receipt does not match the Nightly build inputs"
            )
        if (
            ownership(
                registry_manifest(f"ghcr.io/{REPO}/{IMAGE}:{sha}", timeout=60), receipt
            )
            != OURS
        ):
            raise ValueError(
                "Published Main ROCm digest differs from the build receipt"
            )
        candidate = root / "candidate"
        download(run_id, f"ci-image-{IMAGE}", candidate)
        manifest = candidate / "manifest.json"
        if manifest.read_bytes() != original_bytes:
            raise ValueError("Main ROCm archive and standalone receipt disagree")
        artifacts.verify(candidate, IMAGE)
        # Re-runs can replace the named artifacts in a run. Accept first attempts only.
        if not successful_main(github_json(f"actions/runs/{run_id}"), sha):
            raise ValueError("Main run changed while downloading its ROCm artifact")
        manifest.rename(candidate / "main-manifest.json")
        adopted = {
            **receipt,
            "mode": "nightly",
            "date": date,
            "reused_from": {
                "run_id": run_id,
                "run_attempt": run["run_attempt"],
                "receipt_sha256": artifacts.sha256(original_receipt),
            },
        }
        artifacts.verify_rocm_provenance(candidate, IMAGE, adopted)
        manifest.write_text(json.dumps(adopted, indent=2) + "\n", encoding="utf-8")
        candidate.rename(output)
        print(
            f"Reusing Main run {run_id} ROCm image {receipt['images'][0]['manifest']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reused = False
    try:
        adopt(args.output)
        reused = True
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as error:
        print(f"Building ROCm for Nightly: {error}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"reused={str(reused).lower()}\n")


if __name__ == "__main__":
    main()
