#!/usr/bin/env python3
"""Build definitions and immutable handoff for CI container images."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import provider_mocker_image as mocker

DUAL = ["linux/amd64", "linux/arm64"]
ROUTER_DOCKERFILE = "tools/docker/Dockerfile.extproc"
ATTACHED_DOCKERFILE = "tools/docker/Dockerfile.attached"
DEFINITIONS = {
    "dashboard": (".", "dashboard/backend/Dockerfile", DUAL),
    mocker.IMAGE: (mocker.CONTEXT, mocker.CONTEXT + "/Dockerfile", DUAL),
    "model-runtime": ("src/model-runtime", "src/model-runtime/Dockerfile", DUAL),
    "operator": (".", "deploy/operator/Dockerfile", DUAL),
    "operator-bundle": ("deploy/operator", "deploy/operator/bundle/Dockerfile", DUAL),
    "vllm-sr": (".", ROUTER_DOCKERFILE, DUAL),
    "vllm-sr-riscv64": (".", ATTACHED_DOCKERFILE, ["linux/riscv64"]),
    "vllm-sr-cuda": (".", ROUTER_DOCKERFILE, DUAL),
    "vllm-sr-rocm": (".", ROUTER_DOCKERFILE, ["linux/amd64"]),
}
# Router images are one Dockerfile target per accelerator: (target, accelerator).
ROUTER_BUILDS = {
    "vllm-sr": ("vllm-sr", "cpu"),
    "vllm-sr-riscv64": ("vllm-sr-attached", "cpu"),
    "vllm-sr-cuda": ("vllm-sr", "cuda"),
    "vllm-sr-rocm": ("vllm-sr", "rocm"),
}
# Names the router images were published under before they merged. Each one is
# pushed with the same digests as its image for one release, then removed.
PUBLICATION_ALIASES = {
    "vllm-sr": ["extproc"],
    "vllm-sr-rocm": ["extproc-rocm"],
}
IMAGE_ENV = {
    # One router image serves every Kind profile and the CLI stack. The first
    # variable is the one the E2E framework requires.
    "vllm-sr": ["E2E_PREBUILT_EXT_PROC_IMAGE", "VLLM_SR_IMAGE", "VLLM_SR_ROUTER_IMAGE"],
    "dashboard": ["VLLM_SR_DASHBOARD_IMAGE"],
    "operator": ["E2E_PREBUILT_OPERATOR_IMAGE"],
    "operator-bundle": ["E2E_PREBUILT_OPERATOR_BUNDLE_IMAGE"],
    mocker.IMAGE: ["E2E_PREBUILT_PROVIDER_MOCKER_IMAGE", "PROVIDER_MOCKER_IMAGE"],
    "model-runtime": ["E2E_PREBUILT_MODEL_RUNTIME_IMAGE"],
}


def file_digest(stream, digest="sha256"):
    """Compute digest of a binary file stream with Python 3.10 fallback."""
    if hasattr(hashlib, "file_digest"):
        return hashlib.file_digest(stream, digest)
    hasher = hashlib.new(digest) if isinstance(digest, str) else digest()
    while chunk := stream.read(65536):
        hasher.update(chunk)
    return hasher


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run_date() -> str:
    """The run's publication date: CI_RUN_DATE when the caller set one, else today (UTC)."""
    date = os.environ.get("CI_RUN_DATE", "")
    if not date:
        return datetime.now(timezone.utc).strftime("%Y%m%d")
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError("CI_RUN_DATE must be YYYYMMDD")
    return date


def source_sha() -> str:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if os.environ.get("GITHUB_SHA", actual) != actual:
        raise ValueError("Checkout differs from the workflow source revision")
    return actual


def oci_images(path: Path) -> list[dict]:
    """Inspect descriptors without extracting untrusted archive paths."""
    with tarfile.open(path) as archive:

        def document(name: str, digest: str | None = None) -> dict:
            stream = archive.extractfile(name)
            if stream is None:
                raise ValueError(f"Missing OCI document: {name}")
            raw = stream.read()
            if digest and "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"OCI descriptor digest mismatch: {name}")
            return json.loads(raw)

        def blob(digest: str) -> dict:
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                raise ValueError("Unsupported OCI digest")
            return document("blobs/sha256/" + digest.split(":")[1], digest)

        images = []

        def visit(descriptor: dict) -> None:
            value = blob(descriptor["digest"])
            if "manifests" in value:
                for child in value["manifests"]:
                    visit(child)
                return
            config = blob(value["config"]["digest"])
            platform = f"{config['os']}/{config['architecture']}"
            images.append(
                {
                    "platform": platform,
                    "manifest": descriptor["digest"],
                    "config": value["config"]["digest"],
                }
            )

        for descriptor in document("index.json")["manifests"]:
            visit(descriptor)
        if not images or len({item["platform"] for item in images}) != len(images):
            raise ValueError("Empty or duplicate OCI platform inventory")
        return sorted(images, key=lambda item: item["platform"])


def verify(directory: Path, image: str) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    archive = directory / "image.tar"
    context, dockerfile, _ = DEFINITIONS[image]
    if manifest["source_sha"] != source_sha() or manifest["id"] != image:
        raise ValueError("Image belongs to a different source revision or definition")
    if (
        manifest["context"] != context
        or manifest["dockerfile"] != dockerfile
        or manifest.get("target", "") != ROUTER_BUILDS.get(image, ("", ""))[0]
    ):
        raise ValueError("Image build definition changed")
    if manifest["sha256"] != sha256(archive) or manifest["images"] != oci_images(
        archive
    ):
        raise ValueError("Image artifact content differs from its receipt")
    if "reused_from" in manifest:
        verify_rocm_provenance(directory, image, manifest)
    if image == mocker.IMAGE:
        if manifest.get("inputs_sha256") != mocker.input_fingerprint():
            raise ValueError("provider-mocker build inputs differ from this checkout")
        if manifest.get("acquisition") == "published":
            mocker.validate_acquisition(manifest, manifest)
            if manifest["images"] != manifest.get("published_images"):
                raise ValueError(
                    "imported provider-mocker content differs from registry receipt"
                )
    return manifest


def verify_rocm_provenance(directory: Path, image: str, manifest: dict) -> None:
    origin = manifest["reused_from"]
    main_receipt = directory / "main-manifest.json"
    if (
        image != "vllm-sr-rocm"
        or manifest["mode"] != "nightly"
        or manifest["tag"] != ""
        or origin["run_attempt"] != 1
        or type(origin["run_id"]) is not int
        or origin["run_id"] <= 0
    ):
        raise ValueError("Invalid Nightly ROCm reuse provenance")
    if sha256(main_receipt) != origin["receipt_sha256"]:
        raise ValueError("Original Main receipt digest differs")
    original = json.loads(main_receipt.read_bytes())
    if (
        original["mode"] != "main"
        or original["tag"] != ""
        or "reused_from" in original
        or {
            **original,
            "mode": "nightly",
            "date": manifest["date"],
            "reused_from": origin,
        }
        != manifest
    ):
        raise ValueError("Nightly publication does not match the original Main receipt")


def verify_loaded_image(archive: Path, expected: dict, actual: dict) -> None:
    """Compare executable content across classic and containerd Docker stores.

    Docker image IDs can identify a config or a manifest, and importing through
    docker-daemon may change the manifest encoding. Layer diff IDs and the full
    runtime configuration remain stable through that import.
    """
    with tarfile.open(archive) as source:
        member = source.extractfile("blobs/sha256/" + expected["config"].split(":")[1])
        if member is None:
            raise ValueError("Missing qualified image configuration")
        raw = member.read()
    if "sha256:" + hashlib.sha256(raw).hexdigest() != expected["config"]:
        raise ValueError("Qualified image configuration digest differs")
    config = json.loads(raw)

    def runtime_config(value: dict) -> dict:
        # Classic Docker includes optional zero-value fields which containerd
        # omits. Keep nonempty values (including nested labels and numeric zero).
        return {
            key: item
            for key, item in value.items()
            if item is not None and item is not False and item not in ("", [], {})
        }

    if (
        f"{actual['Os']}/{actual['Architecture']}" != expected["platform"]
        or actual["RootFS"]["Type"] != config["rootfs"]["type"]
        or (actual["RootFS"].get("Layers") or []) != config["rootfs"]["diff_ids"]
        or runtime_config(actual["Config"]) != runtime_config(config.get("config", {}))
    ):
        raise ValueError(
            "Loaded image layers, runtime configuration or platform differ"
        )


def publication_tags(
    image: str, mode: str, tag: str, latest: bool, date: str
) -> list[str]:
    if image == mocker.IMAGE:
        if mode != "main":
            raise ValueError(
                "provider-mocker is only published after main qualification"
            )
        return [mocker.input_tag(mocker.input_fingerprint())]
    if mode == "release":
        if not re.fullmatch(r"v\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?", tag):
            raise ValueError("Release publication requires a semantic version tag")
        tags = [tag]
    elif mode == "nightly":
        tags = ["nightly-" + date]
    elif mode == "main":
        tags = [source_sha()]
    else:
        raise ValueError("PR artifacts cannot be published")
    if latest:
        if mode != "release":
            # latest_tags.py moves it once main's complete image set exists.
            raise ValueError("only a release publishes latest with its images")
        tags.append("latest")
    return tags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["definition", "seal", "load", "promote", "verify", "acquire"],
    )
    parser.add_argument("--image", choices=sorted(DEFINITIONS))
    parser.add_argument("--images", default="[]", help="JSON list, used by load")
    parser.add_argument("--directory", type=Path, default=Path(".agent-harness/images"))
    parser.add_argument("--multiarch", action="store_true")
    parser.add_argument(
        "--mode", default="pr", choices=["pr", "main", "nightly", "release"]
    )
    parser.add_argument("--tag", default="")
    parser.add_argument("--latest", action="store_true")
    args = parser.parse_args()
    if args.command == "acquire":
        acquire_published(args.directory)
        return
    if args.command == "load":
        names = json.loads(args.images)
        if not isinstance(names, list) or not names or len(set(names)) != len(names):
            raise ValueError("Image inventory must be a nonempty unique list")
        receipts = []
        for name in names:
            if name not in DEFINITIONS:
                raise ValueError(f"Unknown image {name}")
            directory = args.directory / name
            subprocess.run(
                [
                    "gh",
                    "run",
                    "download",
                    os.environ["GITHUB_RUN_ID"],
                    "--repo",
                    os.environ["GITHUB_REPOSITORY"],
                    "--name",
                    f"ci-image-{name}",
                    "--dir",
                    str(directory),
                ],
                check=True,
            )
            manifest = verify(directory, name)
            receipts.append({"id": "image:" + name, "sha256": manifest["sha256"]})
            expected = next(
                item for item in manifest["images"] if item["platform"] == "linux/amd64"
            )
            target = f"semantic-router-ci/{name}:{manifest['source_sha']}"
            subprocess.run(
                [
                    "skopeo",
                    "copy",
                    "--override-os",
                    "linux",
                    "--override-arch",
                    "amd64",
                    f"oci-archive:{directory / 'image.tar'}",
                    f"docker-daemon:{target}",
                ],
                check=True,
            )
            actual = json.loads(
                subprocess.check_output(
                    ["docker", "image", "inspect", target], text=True
                )
            )[0]
            verify_loaded_image(directory / "image.tar", expected, actual)
            with Path(os.environ["GITHUB_ENV"]).open("a") as env:
                for variable in IMAGE_ENV.get(name, []):
                    env.write(f"{variable}={target}\n")
        receipts_path = (args.directory / "receipts.json").resolve()
        receipts_path.write_text(json.dumps(receipts, indent=2) + "\n")
        with Path(os.environ["GITHUB_ENV"]).open("a") as env:
            env.write("PREBUILT_RUNTIME_IMAGES=1\n")
            env.write(f"CI_IMAGE_RECEIPTS={receipts_path}\n")
        return
    if not args.image:
        parser.error("--image is required")
    context, dockerfile, supported = DEFINITIONS[args.image]
    target, accelerator = ROUTER_BUILDS.get(args.image, ("", ""))
    platforms = supported if args.multiarch else supported[:1]
    if args.command == "definition":
        values = {
            "context": context,
            "dockerfile": dockerfile,
            "target": target,
            "accelerator": accelerator,
            "platforms": ",".join(platforms),
            "date": run_date(),
        }
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            for key, value in values.items():
                output.write(f"{key}={value}\n")
            output.write("labels<<IMAGE_LABELS\n")
            if args.image == mocker.IMAGE:
                for key, value in mocker.labels(args.mode, source_sha()).items():
                    output.write(f"{key}={value}\n")
            output.write("IMAGE_LABELS\n")
    elif args.command == "seal":
        archive = args.directory / "image.tar"
        images = oci_images(archive)
        if {item["platform"] for item in images} != set(platforms):
            raise ValueError("Built platform inventory differs from the plan")
        manifest = {
            "schema": 1,
            "id": args.image,
            "source_sha": source_sha(),
            "context": context,
            "dockerfile": dockerfile,
            "target": target,
            "build_args": os.environ["CI_IMAGE_BUILD_ARGS"].splitlines(),
            "mode": args.mode,
            "tag": args.tag,
            "date": os.environ.get("CI_IMAGE_BUILD_DATE", ""),
            "sha256": sha256(archive),
            "images": images,
        }
        if args.image == mocker.IMAGE:
            manifest["inputs_sha256"] = mocker.input_fingerprint()
            manifest["acquisition"] = "candidate"
        (args.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
    else:
        manifest = verify(args.directory, args.image)
        if args.command == "promote":
            if (
                args.image == mocker.IMAGE
                and manifest.get("acquisition") != "candidate"
            ):
                raise ValueError("A reused provider-mocker cannot be republished")
            if manifest["mode"] != args.mode or manifest["tag"] != args.tag:
                raise ValueError(
                    "Publication context differs from the tested candidate"
                )
            if args.image == mocker.IMAGE:
                publication_tags(args.image, args.mode, args.tag, args.latest, "")
                try:
                    existing = mocker.resolve_published(
                        {
                            "id": mocker.IMAGE,
                            "source": "published",
                            "inputs_sha256": manifest["inputs_sha256"],
                        }
                    )
                except mocker.PublicationUnavailableError:
                    pass
                else:
                    print(json.dumps({"reused_qualified_publication": existing["ref"]}))
                    return
            owner = os.environ["GITHUB_REPOSITORY_OWNER"].lower()
            tags = publication_tags(
                args.image, args.mode, args.tag, args.latest, manifest["date"]
            )
            aliases = PUBLICATION_ALIASES.get(args.image, [])
            for name in [args.image, *aliases]:
                digest = "published-digest.txt"
                if name != args.image:
                    digest = f"published-digest-{name}.txt"
                for tag in tags:
                    subprocess.run(
                        [
                            "skopeo",
                            "copy",
                            "--retry-times",
                            "3",
                            "--all",
                            "--preserve-digests",
                            "--digestfile",
                            str(args.directory / digest),
                            f"oci-archive:{args.directory / 'image.tar'}",
                            f"docker://ghcr.io/{owner}/semantic-router/{name}:{tag}",
                        ],
                        check=True,
                    )
            for name in aliases:
                published = (args.directory / "published-digest.txt").read_text()
                alias = (args.directory / f"published-digest-{name}.txt").read_text()
                if alias.strip() != published.strip():
                    raise ValueError(f"{name} was published with a different digest")
        print(json.dumps(manifest, indent=2))


def acquire_published(directory: Path) -> None:
    """Import a planned registry digest into the existing immutable OCI handoff."""
    record = json.loads(os.environ["PUBLISHED_IMAGE"])
    mocker.validate_acquisition(record, record)
    if (
        record["id"] != mocker.IMAGE
        or record["inputs_sha256"] != mocker.input_fingerprint()
    ):
        raise ValueError("published image does not match provider-mocker build inputs")
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "image.tar"
    subprocess.run(
        [
            "skopeo",
            "copy",
            "--retry-times",
            "3",
            "--all",
            "--preserve-digests",
            "docker://" + record["ref"],
            "oci-archive:" + str(archive),
        ],
        check=True,
    )
    images = oci_images(archive)
    if images != record["images"]:
        raise ValueError(
            "downloaded provider-mocker differs from planned registry content"
        )
    manifest = {
        **record,
        "schema": 1,
        "acquisition": "published",
        "source_sha": source_sha(),
        "context": mocker.CONTEXT,
        "dockerfile": mocker.CONTEXT + "/Dockerfile",
        "sha256": sha256(archive),
        "published_images": record["images"],
        "images": images,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
