#!/usr/bin/env python3
"""Produce one immutable verification and build plan for every CI entrypoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ci_policy import partition
from classify_pr_changes import (
    NIGHTLY_IMAGES,
    PRODUCTION_RELEASE_IMAGES,
    classify,
    git_changed_files,
    select_profiles,
)
from domain_registry import domain_records, load_domain_registry, matching_domains
from execution_batches import (
    EXECUTOR_JOBS,
    dispatch_job,
    e2e_batches,
    expected_dispatch_jobs,
    image_producers,
    platform_batches,
    scheduled_verifications,
)
from execution_batches import (
    component_batches as build_component_batches,
)
from provider_mocker_image import (
    IMAGE as MOCKER_IMAGE,
)
from provider_mocker_image import (
    PublicationMissingError,
    acquisition,
    published_from_plan,
    resolve_published,
)
from release_guard_waiver import planned_waiver
from verification_catalog import (
    catalog_errors,
    full_cpu_ids,
    load_catalog,
    verification_records,
)

PROFILES = ("pr", "main", "nightly", "release")
# The development CLI that a main publication uploads is the one this builds.
PUBLISHED_PACKAGE = "cli-package"
GIT_SHA_LENGTH = 40
EXECUTORS = (
    "quality",
    "generated",
    "security",
    "core",
    "storage",
    "dashboard",
    "operator",
    "operator-source",
    "local",
    "recipes",
    "platform",
    "performance",
    "package",
    "tools",
    "e2e",
)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def resolve_image_sources(plan: dict) -> None:
    """Reuse exact-input fixtures when available, otherwise qualify them here."""
    published = published_from_plan(plan)
    if not published:
        return
    try:
        plan["image_sources"][MOCKER_IMAGE] = resolve_published(published)
    except PublicationMissingError:
        if plan["profile"] not in {"pr", "main", "nightly"}:
            # Explicit release qualification requires a published fixture.
            raise
        # Only main publishes fixtures. PRs and nightly qualification can test
        # exact fixture inputs before that publication, without promoting them.
        published["source"] = "candidate"
        plan["build_images"] = sorted({*plan["build_images"], MOCKER_IMAGE})
        if plan["profile"] == "main":
            # The next successful main gate promotes this sealed candidate.
            plan["publish_images"] = sorted({*plan["publish_images"], MOCKER_IMAGE})
            plan["multiarch"] = True
    plan["plan_sha256"] = digest(
        {key: value for key, value in plan.items() if key != "plan_sha256"}
    )


def e2e_scope(name: str, reasons: list[str], paths: list[str], full: bool) -> str:
    """The case scope an E2E profile runs: full on a full run, p0 when only a
    domain marked e2e_scope p0 selected it, and standard otherwise, including
    when the profile's own paths changed."""
    if full:
        return "full"
    p0_reasons = {
        f"domain:{name}"
        for name, domain in domain_records().items()
        if domain.get("e2e_scope") == "p0"
    }
    changed = tuple(sorted(set(paths)))
    direct = name.removeprefix("e2e.") in select_profiles(
        changed, full=False, suppress_expensive=False
    )
    if reasons and not direct and set(reasons) <= p0_reasons:
        return "p0"
    return "standard"


def make_plan(
    paths: list[str],
    *,
    source_sha: str,
    profile: str = "pr",
    full: bool = False,
    draft: bool = False,
    base_sha: str = "",
    requested: tuple[str, ...] = (),
    require_approval: bool = False,
    authorization: dict | None = None,
    publish: bool = False,
) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown CI profile: {profile}")
    if len(source_sha) != GIT_SHA_LENGTH or any(
        c not in "0123456789abcdef" for c in source_sha
    ):
        raise ValueError("plan requires a full lowercase source SHA")
    registry = load_domain_registry()
    errors = catalog_errors(registry)
    if errors:
        raise ValueError("; ".join(errors))
    authorization = authorization or {}
    if publish and profile != "main":
        raise ValueError("development publication requires the main profile")
    # Publishing doesn't imply full qualification; a publication dispatch
    # requests both.
    full = full or profile in {"nightly", "release"}
    if (
        require_approval
        and authorization.get("authorized")
        and authorization.get("full")
    ):
        full = True
    selection = classify(paths, full=full)
    records = verification_records(registry)
    ids = [] if draft and profile == "pr" else list(selection.selected_jobs)
    if requested:
        if profile != "pr" or full or draft or paths:
            raise ValueError(
                "explicit verification selection requires an isolated manual plan"
            )
        if len(requested) != len(set(requested)) or set(requested) - set(records):
            raise ValueError("explicit verification inventory is unknown or duplicated")
        ids = list(requested)
    required_ids = list(ids)
    deferred = []
    if profile == "main" and not full:
        # Main continuously checks source. Reviewed PRs own affected product
        # qualification; a full Main dispatch and nightly/release own full runs.
        ids = [name for name in ids if records[name]["execution"] == "automatic"]
        if publish:
            ids = [name for name in records if name in {*ids, PUBLISHED_PACKAGE}]
        required_ids = list(ids)
    elif require_approval and profile == "pr" and not requested:
        ids, deferred = partition(ids, records, authorization)
    verifications = []
    for name in ids:
        record = {"id": name, **records[name], "source_sha": source_sha}
        reasons = [
            f"domain:{domain}"
            for domain in matching_domains(paths)
            if name in domain_records()[domain].get("verifications", [])
            or name
            in domain_records()[domain].get("escalation", {}).get("verifications", [])
        ]
        if full and name in full_cpu_ids():
            reasons.append(f"full-cpu-v{load_catalog()['full_cpu']['version']}")
        record["reasons"] = (
            ["manual-selection"]
            if requested
            else reasons or ["always" if record.get("always") else "explicit-consumer"]
        )
        if record["executor"] == "e2e":
            record["baseline_suite"] = e2e_scope(name, reasons, paths, full)
        if waiver := planned_waiver(profile, name):
            record["known_issue_waiver"] = waiver
        record["dispatch_job"] = dispatch_job(record)
        record["contract_sha256"] = digest(record)
        verifications.append(record)
    publish_python = profile == "release" or (profile == "main" and publish)
    publish_images = []
    if profile == "main" and publish:
        # Every main publication is a complete commit-addressed CLI/image set.
        publish_images = list(PRODUCTION_RELEASE_IMAGES)
    elif profile == "nightly":
        publish_images = list(NIGHTLY_IMAGES)
    elif profile == "release":
        publish_images = list(PRODUCTION_RELEASE_IMAGES)
    path_images = list(selection.pr_images if required_ids else ())
    if profile == "main" and not full:
        path_images = []
    deferred_images = []
    if require_approval and profile == "pr" and not requested:
        image_approval = authorization.get("authorized") and (
            authorization.get("full") or "affected" in authorization.get("scopes", [])
        )
        if not image_approval:
            deferred_images, path_images = path_images, []
    images = sorted(
        set(path_images)
        | set(publish_images)
        | {image for record in verifications for image in record["images"]}
    )
    deferred_images = sorted(set(deferred_images) - set(images))
    image_sources = (
        {MOCKER_IMAGE: acquisition(paths if profile in {"pr", "main"} else [])}
        if MOCKER_IMAGE in images
        else {}
    )
    if (
        profile == "main"
        and publish
        and image_sources.get(MOCKER_IMAGE, {}).get("source") == "candidate"
    ):
        publish_images = sorted({*publish_images, MOCKER_IMAGE})
    reused = [
        name
        for name, record in image_sources.items()
        if record["source"] == "published"
    ]
    build_images = [name for name in images if name not in reused]
    plan = {
        "schema_version": 1,
        "source_sha": source_sha,
        "base_sha": base_sha,
        "profile": profile,
        "full_cpu": full,
        "full_cpu_version": load_catalog()["full_cpu"]["version"],
        "draft": draft,
        "paths": sorted(set(paths)),
        "requested_verifications": list(requested),
        "domains": list(selection.domains),
        "verifications": verifications,
        "expected_verification_ids": ids,
        "required_verification_ids": required_ids,
        "deferred_verifications": deferred,
        "deferred_images": deferred_images,
        "approval_required": require_approval,
        "publication": publish,
        "images": images,
        "build_images": build_images,
        "image_sources": image_sources,
        "publish_images": publish_images,
        # The development chart only changes with its source, so a push
        # publishes it when the chart changed; a full dispatch always does.
        "publish_helm": profile in {"nightly", "release"}
        or (profile == "main" and publish and (full or selection.signals["helm"])),
        "publish_python": publish_python,
        "multiarch": bool(publish_images),
        "not_applicable": load_catalog()["full_cpu"]["excluded"],
        "quality_context": dict(selection.signals),
    }
    plan["component_batches"] = component_batches(verifications)
    plan["platform_batches"] = platform_batches(verifications)
    plan["e2e_batches"] = e2e_batches(verifications)
    plan["image_producers"] = image_producers(images)
    plan["expected_dispatch_jobs"] = expected_dispatch_jobs(plan)
    plan["plan_sha256"] = digest(plan)
    return plan


def component_batches(verifications: list[dict]) -> list[dict]:
    return build_component_batches(verifications, load_catalog()["component_workers"])


def dispatch_records(plan: dict) -> dict[str, list[dict]]:
    """Map stable physical caller IDs to contracts or bounded workers."""
    result = {job: [] for job in EXECUTOR_JOBS}
    for record in scheduled_verifications(plan):
        if record["executor"] not in {"tools", "platform", "e2e"}:
            result[record["dispatch_job"]].append(record)
    result["tools"] = plan["component_batches"]
    for batch in [*plan["platform_batches"], *plan["e2e_batches"]]:
        result[batch["dispatch_job"]].append(batch)
    return result


def display_dispatch(plan: dict) -> dict[str, dict]:
    """Only scalar worker labels enter Actions matrices."""
    records = dispatch_records(plan)
    dispatch = {
        job: records_by_display_name(rows)
        for job, rows in records.items()
        if job != "local"
    }
    dispatch["local"] = {
        f"Shard {index}": row
        for index, row in enumerate(
            sorted(records["local"], key=lambda row: row["id"]), 1
        )
    }
    return dispatch


def github_outputs(plan: dict) -> dict[str, str]:
    records = dispatch_records(plan)
    dispatch = display_dispatch(plan)
    published = published_from_plan(plan)
    producers = {
        job: {
            "images": selected,
            "build_images": [
                image for image in selected if image in plan["build_images"]
            ],
            "published_images": (
                [published] if published and published["id"] in selected else []
            ),
        }
        for job, selected in plan["image_producers"].items()
    }
    values = {
        # The complete plan is uploaded as ci-plan for the gate. Passing it as a
        # job output exceeds GitHub's 1 MiB UTF-16 limit for release profiles;
        # callers only need these fields to select their workflow behavior.
        "plan": {
            "profile": plan["profile"],
            "draft": plan["draft"],
            "base_sha": plan["base_sha"],
            "quality_context": plan["quality_context"],
        },
        "dispatch": dispatch,
        "worker_labels": {job: list(rows) for job, rows in dispatch.items()},
        "image_producers": producers,
        "images": plan["images"],
        "build_images": plan["build_images"],
        "published_images": [published] if published else [],
        "publish_images": plan["publish_images"],
        "multiarch": plan["multiarch"],
        "publish_helm": plan["publish_helm"],
        "publish_python": plan["publish_python"],
        "component_batches": plan["component_batches"],
    }
    values.update(records)
    return {
        key: json.dumps(value, separators=(",", ":")) for key, value in values.items()
    }


def records_by_display_name(records: list[dict]) -> dict[str, dict]:
    indexed = {}
    for record in records:
        label = record.get("display_name")
        if not isinstance(label, str) or not label.strip() or label in indexed:
            raise ValueError("CI matrix display names must be nonempty and unique")
        indexed[label] = record
    return indexed


def render_plan_summary(plan: dict) -> str:
    paths = {
        "quality": "Quality",
        "components": "Tests / Components",
        "integration": "Tests / Integration",
        "conformance": "Tests / Conformance",
        "runtime": "Tests / Runtime",
        "e2e": "Tests / E2E",
        "performance": "Tests / Performance",
        "packages": "Tests / Packages",
    }
    workers = {}
    for job, rows in display_dispatch(plan).items():
        for label, row in rows.items():
            for record in row.get("verifications", [row]):
                workers[record["id"]] = job + " / " + label
    lines = [
        "| Category | Planned contract | Worker | Runtime / device / platform |",
        "| --- | --- | --- | --- |",
    ]
    for record in sorted(
        plan["verifications"], key=lambda row: (row["category"], row["id"])
    ):
        lines.append(
            f"| {paths[record['category']]} | {record['display_name']} | "
            f"{workers.get(record['id'], 'Reused successful receipt')} | {record['runtime']} / {record['device']} / {record['platform']} |"
        )
    deferred = plan.get("deferred_verifications", [])
    deferred_images = plan.get("deferred_images", [])
    if deferred or deferred_images:
        lines.extend(
            [
                "",
                "Awaiting committer authorization: `/ci run`.",
                f"Required contracts: {', '.join(deferred) or 'none'}.",
                f"Required image builds: {', '.join(deferred_images) or 'none'}.",
            ]
        )
    return "\n".join(lines) + "\n"


def previous_release(version: str, tags: list[str]) -> str:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", version)
    if not match:
        raise ValueError("release version is not semantic version syntax")
    current = tuple(map(int, match.groups()))
    candidates = []
    for tag in tags:
        parsed = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag)
        if parsed:
            value = tuple(map(int, parsed.groups()))
            if value[0] == current[0] and value < current:
                candidates.append((value, tag))
    if not candidates:
        raise ValueError(
            "no compatible previous stable release for paired performance; declare a supported comparison baseline before release qualification"
        )
    return max(candidates)[1]


# Reviewed paired-performance bases for development cycles whose previous
# release can't run the current harness. Each is a main commit whose
# Production Benchmarks job passed with the harness that cycle measures.
PERFORMANCE_BASES = {
    # v0.3.0 predates the Vela benchmark contract and pkg/embedding, so the
    # current harness cannot compile there. #3852 introduced the paired Vela
    # CPU benchmarks.
    "0.4.0": "12597be5ffae2319d856f230d61ca26248eb9b3b",
    # v0.4.0 predates the model runtime, and every earlier main commit predates
    # the decision model's preset questions, so compare-model-baseline.sh could
    # only record a reset. #5886 answers the classify benchmarks' signals with
    # the decision model, and its own Production Benchmarks job passed with it.
    "0.5.0": "4952ca055d0f99adf746b67aa61cfb7223d0739b",
}
# The first release that serves the model benchmarks through the model
# runtime. An older previous release can't be measured, only reset.
MODEL_RUNTIME_RELEASE = (0, 5, 0)


def performance_base(version: str, tags: list[str]) -> str:
    """Choose an implementation that can run the current paired model harness.

    A cycle with a declared base uses it. Every other cycle compares with its
    previous release, which must include the model runtime; one that doesn't
    must declare a base instead of resetting the comparison.
    """
    if version in PERFORMANCE_BASES:
        return PERFORMANCE_BASES[version]
    base = previous_release(version, tags)
    released = tuple(map(int, base.removeprefix("v").split(".")))
    if released < MODEL_RUNTIME_RELEASE:
        raise ValueError(
            f"{base} predates the model runtime, so the paired model benchmarks "
            f"could only record a reset; declare the {version} base in "
            "PERFORMANCE_BASES: a main commit whose Production Benchmarks job "
            "passed with the current harness"
        )
    return base


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in {"previous-release", "performance-base"}:
        command = sys.argv[1]
        parser = argparse.ArgumentParser(
            description="Resolve an ancestor stable release in the same major version"
        )
        parser.add_argument("--version", required=True)
        parser.add_argument(
            "--github-output", type=Path, help="Append ref=... here; else print it"
        )
        args = parser.parse_args(sys.argv[2:])
        tags = subprocess.check_output(
            ["git", "tag", "--merged", "HEAD"], text=True
        ).splitlines()
        try:
            ref = (
                performance_base(args.version, tags)
                if command == "performance-base"
                else previous_release(args.version, tags)
            )
        except ValueError as exc:
            parser.exit(1, str(exc) + "\n")
        if args.github_output is None:
            print(ref)
            return 0
        with args.github_output.open("a") as stream:
            stream.write(f"ref={ref}\n")
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="pr")
    parser.add_argument("--base", default="")
    parser.add_argument("--head", required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--require-approval", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--verification", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    authorization = (
        json.loads(args.authorization.read_text()) if args.authorization else {}
    )
    paths = args.paths
    if not paths and not args.verification:
        # An absent comparison base is an explicit full inventory, not a
        # change to every optional deployment in the repository.
        scheduled = args.profile in {"nightly", "release"} and not args.base
        publication = args.publish and not args.base
        if not scheduled and not publication:
            paths = git_changed_files(args.base, args.head)
    plan = make_plan(
        paths,
        source_sha=args.head,
        base_sha=args.base,
        profile=args.profile,
        full=args.full,
        draft=args.draft,
        requested=tuple(args.verification),
        require_approval=args.require_approval,
        authorization=authorization,
        publish=args.publish,
    )
    resolve_image_sources(plan)
    model_runtime_digest = None
    if (
        args.require_approval
        and authorization.get("authorized")
        and os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
        and int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")) > 1
    ):
        from ci_reuse import (  # noqa: PLC0415 - ci_reuse imports this module
            reuse_automatic_results,
        )

        model_runtime_digest = reuse_automatic_results(
            plan,
            args.output.parent / "reused",
            authorization_sources=authorization.get("receipt_sources", []),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    if args.github_output:
        with args.github_output.open("a") as stream:
            for key, value in github_outputs(plan).items():
                stream.write(f"{key}={value}\n")
            if model_runtime_digest:
                stream.write(f"model_runtime_receipt_sha256={model_runtime_digest}\n")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            stream.write(render_plan_summary(plan))
    print(
        f"Planned {len(plan['verifications'])} verifications; {len(plan['build_images'])} image builds; full CPU={plan['full_cpu']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
