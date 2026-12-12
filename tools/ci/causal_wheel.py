#!/usr/bin/env python3
"""Reuse an input-matched causal-conv1d wheel from a successful Main run."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

ARTIFACT = "ci-causal-conv1d-rocm-wheel"
MANIFEST = "manifest.json"
WHEEL_NAME = re.compile(r"causal_conv1d-.+-cp312-cp312-linux_x86_64\.whl")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_wheel(bundle, inputs=None):
    record = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if (
        record["schema"] != 1
        or not isinstance(record["inputs"], dict)
        or (inputs is not None and record["inputs"] != inputs)
    ):
        raise ValueError("wheel build inputs do not match")
    name = record["wheel"]
    if Path(name).name != name or not WHEEL_NAME.fullmatch(name):
        raise ValueError("unexpected wheel name")
    wheel = bundle / name
    if wheel.is_symlink() or not wheel.is_file() or sha256(wheel) != record["sha256"]:
        raise ValueError("wheel SHA-256 does not match")
    return wheel


def choose_or_build(cache, output, inputs, build):
    output.mkdir(parents=True, exist_ok=True)
    try:
        wheel = checked_wheel(cache, inputs)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Building causal-conv1d from source: {error}", flush=True)
        build(output)
        (wheel,) = output.glob("causal_conv1d-*.whl")
        reused = False
    else:
        shutil.copyfile(wheel, output / wheel.name)
        wheel = output / wheel.name
        print(f"Reusing verified causal-conv1d wheel {wheel.name}", flush=True)
        reused = True
    record = {
        "schema": 1,
        "inputs": inputs,
        "wheel": wheel.name,
        "sha256": sha256(wheel),
    }
    (output / MANIFEST).write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    return reused


def fetch(output):
    # Use the same protected-branch and first-attempt policy as whole-image reuse.
    # The BuildKit build subcommand runs with only this script mounted.
    from nightly_rocm_reuse import (  # noqa: PLC0415
        download,
        github_json,
        successful_main,
    )

    runs = github_json(
        "actions/workflows/main.yml/runs?branch=main&event=push&status=success&per_page=5"
    )["workflow_runs"]
    for run in runs:
        if not successful_main(run, run["head_sha"]):
            continue
        run_id = run["id"]
        artifacts = github_json(f"actions/runs/{run_id}/artifacts?name={ARTIFACT}")[
            "artifacts"
        ]
        if not any(
            item["name"] == ARTIFACT and not item["expired"] for item in artifacts
        ):
            continue
        with TemporaryDirectory() as staging:
            bundle = Path(staging)
            download(run_id, ARTIFACT, bundle)
            wheel = checked_wheel(bundle)
            current = github_json(f"actions/runs/{run_id}")
            if not successful_main(current, run["head_sha"]):
                continue
            output.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wheel, output / wheel.name)
            shutil.copyfile(bundle / MANIFEST, output / MANIFEST)
            print(f"Found causal-conv1d wheel from successful Main run {run_id}")
            return True
    return False


def build_inputs(source, torch_wheel, dockerfile):
    runtime = os.environ["ROCM_TORCH_IMAGE"]
    if not re.search(r"@sha256:[a-f0-9]{64}$", runtime):
        raise ValueError("ROCm runtime image is not pinned by digest")
    # Identical package tags alone do not identify pip wheels or a refreshed SDK.
    packages = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${binary:Package}=${Version}\\n"], text=True
    )
    distributions = [
        (dist.metadata["Name"], dist.version, dist.read_text("RECORD") or "")
        for dist in importlib.metadata.distributions()
    ]
    digest = hashlib.sha256()
    for path in sorted(Path("/var/lib/dpkg/info").glob("*.md5sums")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return {
        "source_sha256": sha256(source),
        "torch_sha256": sha256(torch_wheel),
        "recipe_sha256": sha256(dockerfile),
        "builder_sha256": sha256(Path(__file__)),
        "python": sys.version,
        "python_sha256": sha256(Path(sys.executable)),
        "abi": sysconfig.get_config_var("SOABI"),
        "packages": sorted(packages.splitlines()),
        "package_checksums_sha256": digest.hexdigest(),
        "python_packages_sha256": hashlib.sha256(
            json.dumps(sorted(distributions), separators=(",", ":")).encode()
        ).hexdigest(),
        "runtime_image": runtime,
        "sdk": os.environ["ROCM_SDK"],
        "gpu_archs": os.environ["HIP_ARCHITECTURES"],
        "hipcc_flags": os.environ["HIPCC_COMPILE_FLAGS_APPEND"],
    }


def build(cache, output, torch_wheel, dockerfile, requirement):
    pip = [sys.executable, "-m", "pip"]
    options = ["--no-build-isolation", "--no-deps", "--no-binary", "causal-conv1d"]

    def compile_wheel(destination, source):
        subprocess.run(
            [*pip, "wheel", *options, "--wheel-dir", str(destination), str(source)],
            check=True,
        )

    with TemporaryDirectory() as staging:
        try:
            subprocess.run(
                [*pip, "download", *options, "--dest", staging, requirement],
                check=True,
            )
            (source,) = Path(staging).glob("causal_conv1d-*.tar.gz")
            inputs = build_inputs(source, torch_wheel, dockerfile)
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            subprocess.SubprocessError,
        ) as error:
            print(f"Using ordinary causal-conv1d build: {error}", flush=True)
            compile_wheel(output, requirement)
            return
        choose_or_build(
            cache, output, inputs, lambda directory: compile_wheel(directory, source)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_args = commands.add_parser("fetch")
    fetch_args.add_argument("output", type=Path)
    build_args = commands.add_parser("build")
    for argument in ("cache", "output", "torch_wheel", "dockerfile"):
        build_args.add_argument(argument, type=Path)
    build_args.add_argument("requirement")
    args = parser.parse_args()
    if args.command == "fetch":
        try:
            fetch(args.output)
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            subprocess.SubprocessError,
        ) as error:
            print(f"No verified Main causal-conv1d wheel: {error}")
    else:
        build(
            args.cache, args.output, args.torch_wheel, args.dockerfile, args.requirement
        )


if __name__ == "__main__":
    main()
