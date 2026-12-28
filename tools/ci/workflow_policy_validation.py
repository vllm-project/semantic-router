"""Repository-specific GitHub Actions lifecycle and safety policy checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import yaml
from classify_pr_changes import NIGHTLY_IMAGES, PRODUCTION_RELEASE_IMAGES
from domain_registry import job_records, load_domain_registry
from execution_batches import ALL_DISPATCH_JOBS, dispatch_job
from image_artifacts import publication_tags
from verification_catalog import catalog_errors

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
LOCAL_WORKFLOW_PREFIX = "./.github/workflows/"
REQUIRED_APPROVAL_CONDITION = "#approved-reviews-by >= 2"
RELEASE_IMAGES = set(PRODUCTION_RELEASE_IMAGES)
STATUS_PUBLISHER_TIMEOUT_MINUTES = 5
STATUS_PUBLISHER_SCRIPTS = (
    "tools/ci/manual_ci.py",
    "tools/ci/manual_ci_feedback.py",
    "tools/ci/pr_ci_events.py",
    "tools/ci/pr_ci_pending.py",
    "tools/ci/pr_ci_shared.py",
    "tools/ci/pr_ci_status.py",
    "tools/ci/pr_ci_status_suites.py",
)
PR_EXECUTION_NAME = (
    "${{ needs.ci.outputs.publisher_ready == 'true' "
    "&& 'CI Execution' || 'PR Gate' }}"
)


class WorkflowLike(Protocol):
    path: Path
    relative_path: str
    data: dict[str, Any]
    events: dict[str, Any]
    jobs: dict[str, Any]


def local_target(job: dict[str, Any]) -> str | None:
    uses = job.get("uses")
    if isinstance(uses, str) and uses.startswith(LOCAL_WORKFLOW_PREFIX):
        return uses.removeprefix(LOCAL_WORKFLOW_PREFIX)
    return None


def needs(job: dict[str, Any]) -> set[str]:
    value = job.get("needs", [])
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {item for item in value if isinstance(item, str)}
    return set()


def validate_gate_transport(gate: dict[str, Any], errors: list[str]) -> None:
    steps = gate.get("steps", [])
    reconciliations = [
        step for step in steps if "check_ci_gate.py" in step.get("run", "")
    ]
    expected = {
        name: {"result": "${{ needs." + name + ".result }}"}
        for name in ALL_DISPATCH_JOBS
    }
    try:
        actual = json.loads(
            reconciliations[0].get("env", {}).get("EXECUTOR_RESULTS", "")
        )
    except (ValueError, TypeError, IndexError):
        actual = None
    if len(reconciliations) != 1 or actual != expected:
        errors.append(
            "ci.yml gate must pass only every prerequisite's result, without job outputs"
        )
    if not any(
        step.get("uses", "").startswith("actions/download-artifact@")
        and step.get("with", {}).get("name") == "ci-plan"
        and step.get("with", {}).get("path") == ".agent-harness/ci"
        for step in steps
    ) or not any(
        "--plan .agent-harness/ci/plan.json" in step.get("run", "")
        for step in reconciliations
    ):
        errors.append(
            "ci.yml gate must read the independently downloaded ci-plan artifact"
        )
    reconciliation = reconciliations[0] if len(reconciliations) == 1 else {}
    if reconciliation.get("env", {}).get("PUBLISHER_READY") != (
        "${{ needs.plan.outputs.publisher_ready }}"
    ) or 'if [[ "$PUBLISHER_READY" == true ]]; then flags+=(--allow-deferred); fi' not in (
        reconciliation.get("run", "")
    ):
        errors.append(
            "ci.yml gate may defer approval only with a trusted base publisher"
        )
    if "--output .agent-harness/ci/gate.json" not in reconciliation.get(
        "run", ""
    ) or not any(
        step.get("uses", "").startswith("actions/upload-artifact@")
        and step.get("if") == "always()"
        and step.get("with", {}).get("name") == "ci-gate"
        and step.get("with", {}).get("path") == ".agent-harness/ci/gate.json"
        and step.get("with", {}).get("overwrite") is True
        for step in steps
    ):
        errors.append(
            "ci.yml gate must always publish its reconciled execution outcome"
        )


def validate_status_publisher(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    publisher = workflows.get("ci-status.yml")
    if publisher is None:
        errors.append("missing trusted PR CI status publisher")
        return
    trigger = publisher.events.get("workflow_run", {})
    if trigger.get("workflows") != ["Pull Request", "Community"] or set(
        trigger.get("types", [])
    ) != {"in_progress", "completed"}:
        errors.append(
            "ci-status.yml must observe PR reruns and completions and Community"
        )
    workflow_run = "github.event_name == 'workflow_run'"
    trusted_dispatch = (
        "(github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main')"
    )
    community_filter = (
        "github.event.workflow_run.path == '.github/workflows/community.yml' "
        "&& github.event.action == 'completed' "
        "&& github.event.workflow_run.conclusion == 'success' "
        "&& (github.event.workflow_run.event == 'pull_request' "
        "|| github.event.workflow_run.event == 'pull_request_review')"
    )
    expected_conditions = {
        "publish-pr": (
            f"{workflow_run} && github.event.workflow_run.path == '.github/workflows/pr.yml' "
            "&& github.event.workflow_run.event == 'pull_request'"
        ),
        "resolve": f"({workflow_run} && {community_filter}) || {trusted_dispatch}",
        "publish": f"needs.resolve.outputs.run_id != '' && ({workflow_run} || {trusted_dispatch})",
    }
    resolve_command = 'python3 tools/ci/pr_ci_status.py --resolve-event --event "$GITHUB_EVENT_PATH" --output "$GITHUB_OUTPUT"'
    publish_command = 'python3 tools/ci/pr_ci_status.py --event "$GITHUB_EVENT_PATH" --run-id "$QUALIFICATION_RUN_ID" --mode "$STATUS_MODE"'
    commands = {
        "publish-pr": [resolve_command, publish_command],
        "resolve": [resolve_command],
        "publish": [publish_command],
    }
    resolver_permissions = {
        "contents": "read",
        "actions": "read",
        "pull-requests": "read",
    }
    publisher_permissions = {
        "contents": "read",
        "actions": "read",
        "checks": "write",
        "statuses": "write",
        "issues": "write",
        "pull-requests": "write",
    }
    for name, condition in expected_conditions.items():
        job = publisher.jobs.get(name, {})
        if " ".join(job.get("if", "").split()) != condition:
            errors.append(
                f"ci-status.yml {name} must enforce its event filter to execute only trusted main code"
            )
        permissions = (
            resolver_permissions if name == "resolve" else publisher_permissions
        )
        if job.get("permissions") != permissions:
            errors.append(
                "ci-status.yml must limit resolver and publisher token permissions"
            )
        steps = job.get("steps", [])
        checkout = steps[0] if steps else {}
        if not checkout.get("uses", "").startswith("actions/checkout@") or checkout.get(
            "with"
        ) != {
            "ref": "${{ github.sha }}",
            "persist-credentials": False,
            "sparse-checkout-cone-mode": False,
            "sparse-checkout": "\n".join(STATUS_PUBLISHER_SCRIPTS),
        }:
            errors.append(
                f"ci-status.yml {name} must use a sparse checkout of the trusted "
                "publisher scripts and must never check out or execute PR contents"
            )
        if [step.get("run") for step in steps[1:]] != commands[name]:
            errors.append(
                "ci-status.yml must use only the trusted publisher entrypoint"
            )
        if job.get("timeout-minutes") != STATUS_PUBLISHER_TIMEOUT_MINUTES:
            errors.append(
                "ci-status.yml must finish without occupying a waiting runner"
            )
    resolve = publisher.jobs.get("resolve", {})
    if resolve.get("outputs") != {
        "run_id": "${{ steps.qualification.outputs.run_id }}",
        "mode": "${{ steps.qualification.outputs.mode }}",
    } or not any(
        step.get("id") == "qualification" for step in resolve.get("steps", [])
    ):
        errors.append("ci-status.yml resolver must expose typed qualification outputs")
    direct = publisher.jobs.get("publish-pr", {})
    job = publisher.jobs.get("publish", {})
    if (
        "needs" in direct
        or job.get("needs") != "resolve"
        or direct.get("concurrency")
        != {
            "group": "ci-status-${{ github.event.workflow_run.id }}",
            "cancel-in-progress": False,
            "queue": "max",
        }
        or job.get("concurrency")
        != {
            "group": "ci-status-${{ needs.resolve.outputs.run_id }}",
            "cancel-in-progress": False,
            "queue": "max",
        }
        or publisher.data.get("concurrency")
    ):
        errors.append(
            "ci-status.yml must serialize observations and keep queued jobs "
            "for the same qualification run"
        )
    direct_steps = direct.get("steps", [])
    expected_direct_step_count = 3
    if len(direct_steps) == expected_direct_step_count:
        _, direct_resolve, direct_publish = direct_steps
        direct_condition = (
            "steps.qualification.outputs.mode == 'publish' "
            "&& steps.qualification.outputs.run_id == format('{0}', github.event.workflow_run.id)"
        )
        direct_env = direct_publish.get("env", {})
        if (
            direct_resolve.get("id") != "qualification"
            or " ".join(direct_publish.get("if", "").split()) != direct_condition
            or direct_env.get("QUALIFICATION_RUN_ID")
            != "${{ steps.qualification.outputs.run_id }}"
            or direct_env.get("STATUS_MODE")
            != "${{ steps.qualification.outputs.mode }}"
        ):
            errors.append(
                "ci-status.yml Pull Request publisher must consume the qualification identity and mode for its lock"
            )
    executions = [step for step in job.get("steps", []) if "run" in step]
    env = executions[0].get("env", {}) if len(executions) == 1 else {}
    if (
        env.get("QUALIFICATION_RUN_ID") != "${{ needs.resolve.outputs.run_id }}"
        or env.get("STATUS_MODE") != "${{ needs.resolve.outputs.mode }}"
    ):
        errors.append(
            "ci-status.yml publisher must consume the resolver identity and mode"
        )


def validate_publisher_bootstrap(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    for filename, owner in (("ci-changes.yml", "plan"), ("ci.yml", "plan")):
        workflow = workflows.get(filename)
        output = (
            workflow.events.get("workflow_call", {})
            .get("outputs", {})
            .get("publisher_ready", {})
            if workflow
            else {}
        )
        if output.get("value") != "${{ jobs." + owner + ".outputs.publisher_ready }}":
            errors.append(f"{filename}: must forward trusted publisher readiness")
    planner = workflows.get("ci-changes.yml")
    job = planner.jobs.get("plan", {}) if planner else {}
    if (
        job.get("outputs", {}).get("publisher_ready")
        != "${{ steps.publisher.outputs.ready }}"
    ):
        errors.append("ci-changes.yml must expose the base publisher probe result")
    probe = next(
        (step for step in job.get("steps", []) if step.get("id") == "publisher"), {}
    ).get("run", "")
    if not all(
        fragment in probe
        for fragment in (
            "ready=false",
            '"$GITHUB_EVENT_NAME" == pull_request',
            'git rev-parse --verify "$GITHUB_SHA^1"',
            'git cat-file -e "$base:.github/workflows/ci-status.yml"',
            'git cat-file -e "$base:tools/ci/pr_ci_status.py"',
        )
    ):
        errors.append(
            "ci-changes.yml must probe the actual merge first parent's publisher"
        )


def validate_pr_contract(workflows: dict[str, WorkflowLike], errors: list[str]) -> None:
    dispatcher = workflows.get("pr.yml")
    if not dispatcher or "pull_request" not in dispatcher.events:
        errors.append("missing pull-request dispatcher")
        return
    gate = dispatcher.jobs.get("pr-gate", {})
    if gate.get("name") != PR_EXECUTION_NAME or needs(gate) != {"ci"}:
        errors.append(
            "pr.yml must retain strict execution and a legacy PR Gate until the base publisher exists"
        )
    if gate.get("if") != "${{ !cancelled() }}":
        errors.append(
            "pr.yml gate must reconcile failures without blocking workflow cancellation"
        )
    validate_status_publisher(workflows, errors)
    validate_publisher_bootstrap(workflows, errors)
    for filename, profile in (
        ("pr.yml", "pr"),
        ("main.yml", "main"),
        ("nightly-build.yml", "nightly"),
    ):
        workflow = workflows.get(filename)
        call = workflow.jobs.get("ci", {}) if workflow else {}
        if (
            local_target(call) != "ci.yml"
            or call.get("with", {}).get("profile") != profile
        ):
            errors.append(
                f"{filename}: must use the single CI planner/executor with profile {profile}"
            )
        for job in workflow.jobs.values() if workflow else ():
            if local_target(job) in {
                record["workflow"].split("/")[-1] for record in job_records().values()
            }:
                errors.append(
                    f"{filename}: duplicated verification dispatch outside ci.yml"
                )
    shared = workflows.get("ci.yml")
    if not shared:
        errors.append("missing shared ci.yml")
        return
    expected = set(ALL_DISPATCH_JOBS)
    gate = shared.jobs.get("gate", {})
    if needs(gate) != expected:
        errors.append(
            "ci.yml gate must aggregate every executor and build prerequisite"
        )
    if gate.get("if") != "${{ !cancelled() }}":
        errors.append(
            "ci.yml gate must reconcile failures without blocking workflow cancellation"
        )
    validate_gate_transport(gate, errors)
    text = shared.path.read_text()
    if (
        "check_ci_gate.py" not in text
        or "--plan" not in text
        or "ci-result-*" not in text
    ):
        errors.append(
            "ci.yml must reconcile execution artifacts against the pre-execution plan"
        )
    for record in job_records().values():
        call = shared.jobs.get(dispatch_job(record), {})
        if local_target(call) != Path(record["workflow"]).name:
            errors.append(f"ci.yml: no executor for {record['workflow']}")
    errors.extend(catalog_errors(load_domain_registry()))
    planner = workflows.get("ci-changes.yml")
    if not planner or "tools/ci/ci_plan.py" not in planner.path.read_text():
        errors.append("ci-changes.yml must call the tested plan generator")
    builder = workflows.get("build-artifacts.yml")
    if not builder:
        errors.append("missing shared read-only image producer")
    elif any(
        word in builder.path.read_text()
        for word in ("docker/login-action", "push: true")
    ):
        errors.append("shared image producer must not authenticate or publish")
    if builder and any(
        {"cache-from", "cache-to"} & set(step.get("with") or {})
        for job in builder.jobs.values()
        for step in job.get("steps", [])
        if "docker/build-push-action" in str(step.get("uses", ""))
    ):
        errors.append("shared image producer must not import or export a layer cache")
    community = workflows.get("community.yml")
    trigger = community.events.get("pull_request", {}) if community else {}
    if "synchronize" in (trigger or {}).get("types", []):
        errors.append("community metadata must not repeat on every synchronization")


def validate_main_publishers(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    """A development CLI defaults to its commit's images, so they come first."""
    main = workflows.get("main.yml")
    pypi = main.jobs.get("pypi", {}) if main else {}
    if "images" not in needs(pypi) or "needs.images.result == 'success'" not in (
        pypi.get("if", "")
    ):
        errors.append(
            ".github/workflows/main.yml: 'pypi' must wait for the successful "
            "publication of its commit's images"
        )


def validate_main_latest(workflows: dict[str, WorkflowLike], errors: list[str]) -> None:
    """latest moves only forward, once its commit's complete image set exists."""
    main = workflows.get("main.yml")
    jobs = main.jobs if main else {}
    if jobs.get("images", {}).get("with", {}).get("publish_latest"):
        errors.append(
            ".github/workflows/main.yml: 'images' publishes commit tags only; "
            "'latest' moves latest"
        )
    latest = jobs.get("latest", {})
    if (
        "images" not in needs(latest)
        or "needs.images.result == 'success'" not in latest.get("if", "")
        or "tools/ci/latest_tags.py" not in json.dumps(latest.get("steps", []))
        or latest.get("concurrency")
        != {"group": "main-latest", "cancel-in-progress": False}
    ):
        errors.append(
            ".github/workflows/main.yml: 'latest' must move latest one run at a "
            "time, after its commit's complete image set is published"
        )
    qualification = jobs.get("ci", {}).get("concurrency", {}).get("group")
    for job_id in ("images", "helm", "pypi"):
        concurrency = jobs.get(job_id, {}).get("concurrency", {})
        cancels = concurrency.get("cancel-in-progress") is not False
        if cancels or concurrency.get("group") in {None, qualification}:
            errors.append(
                f".github/workflows/main.yml: '{job_id}' must queue in its own "
                "group, so a newer push never cancels a publication that started"
            )


def validate_release_contract(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    release = workflows.get("release.yml")
    if not release:
        errors.append("missing release orchestrator")
        return
    validate_release_publishers(release, errors)
    validate_release_images(release, errors)
    validate_stable_tag_owner(workflows, errors)
    validate_nightly_docker_owner(workflows, errors)
    validate_nightly_qualification(workflows, errors)
    validate_fixture_tag_policy(workflows, errors)


def validate_release_publishers(release: WorkflowLike, errors: list[str]) -> None:
    expected_jobs = {
        "validate",
        "images",
        "helm-build",
        "python-build",
        "client-matrix",
        "docker",
        "helm",
        "pypi",
        "release-notes",
    }
    if set(release.jobs) != expected_jobs:
        errors.append(
            ".github/workflows/release.yml: publish graph must contain only "
            "version validation, artifact builds, the client matrix check of "
            "the staged artifacts, and publishers"
        )
    if not {"images", "python-build"} <= needs(release.jobs.get("client-matrix", {})):
        errors.append(
            ".github/workflows/release.yml: client-matrix must check the staged "
            "wheel and the Router image built beside it"
        )
    builder = release.jobs.get("images", {})
    if (
        local_target(builder) != "build-artifacts.yml"
        or needs(builder) != {"validate"}
        or builder.get("with", {}).get("mode") != "release"
        or builder.get("with", {}).get("multiarch") is not True
    ):
        errors.append(
            ".github/workflows/release.yml: images must build from the "
            "validated release source without CI tests"
        )
    expected_publishers = {
        "docker": "docker-publish.yml",
        "helm": "helm-publish.yml",
        "pypi": "pypi-publish.yml",
    }
    expected_prebuilds = {
        "helm-build": ("helm-publish.yml", "prebuilt-chart"),
        "python-build": ("pypi-publish.yml", "prebuilt-dist"),
    }
    for job_id, (target, prebuilt_input) in expected_prebuilds.items():
        job = release.jobs.get(job_id, {})
        if (
            local_target(job) != target
            or needs(job) != {"validate"}
            or job.get("with", {}).get("build-only") is not True
            or job.get("with", {}).get(prebuilt_input, False)
        ):
            errors.append(
                f".github/workflows/release.yml: '{job_id}' must build "
                "the validated release artifact without publishing"
            )
    for job_id, target in expected_publishers.items():
        job = release.jobs.get(job_id)
        if not isinstance(job, dict):
            errors.append(f".github/workflows/release.yml: missing '{job_id}' job")
            continue
        if local_target(job) != target or "validate" not in needs(job):
            errors.append(
                f".github/workflows/release.yml: '{job_id}' must call '{target}' "
                "after validate"
            )
        if "github.event_name == 'push'" not in job.get("if", ""):
            errors.append(
                f".github/workflows/release.yml: '{job_id}' may publish only "
                "on a tag push"
            )
        if "images" not in needs(
            job
        ) or "needs.images.result == 'success'" not in job.get("if", ""):
            errors.append(
                f".github/workflows/release.yml: '{job_id}' must wait for "
                "successful release image builds"
            )
        for prebuild in expected_prebuilds:
            if prebuild not in needs(
                job
            ) or f"needs.{prebuild}.result == 'success'" not in job.get("if", ""):
                errors.append(
                    f".github/workflows/release.yml: '{job_id}' must wait for "
                    f"successful {prebuild}"
                )
        if "client-matrix" not in needs(
            job
        ) or "needs.client-matrix.result == 'success'" not in job.get("if", ""):
            errors.append(
                f".github/workflows/release.yml: '{job_id}' must wait for the "
                "client matrix to pass on the staged release"
            )
    pypi_job = release.jobs.get("pypi", {})
    if pypi_job.get("with", {}).get("prebuilt-dist") is not True or pypi_job.get(
        "with", {}
    ).get("build-only", False):
        errors.append(
            ".github/workflows/release.yml: Python publisher must promote "
            "the validated prebuilt distribution"
        )
    helm_job = release.jobs.get("helm", {})
    if helm_job.get("with", {}).get("prebuilt-chart") is not True or helm_job.get(
        "with", {}
    ).get("build-only", False):
        errors.append(
            ".github/workflows/release.yml: Helm publisher must promote "
            "the validated prebuilt chart"
        )
    notes = release.jobs.get("release-notes", {})
    if needs(notes) != {"validate", *expected_publishers}:
        errors.append(
            ".github/workflows/release.yml: GitHub Release must wait for "
            "all publishers"
        )


def validate_release_images(release: WorkflowLike, errors: list[str]) -> None:
    docker_job = release.jobs.get("docker", {})
    images = (
        docker_job.get("with", {}).get("images")
        if isinstance(docker_job, dict)
        else None
    )
    builder = release.jobs.get("images", {})
    built_images = (
        builder.get("with", {}).get("images") if isinstance(builder, dict) else None
    )
    expected = "${{ needs.validate.outputs.images }}"
    if images != expected or built_images != expected:
        errors.append(
            "release image builds and publishers must consume the validated "
            "publication inventory"
        )
    release_text = release.path.read_text(encoding="utf-8")
    fixture_bullets = {
        "- `provider-mocker`",
    }
    if any(bullet in release_text for bullet in fixture_bullets):
        errors.append(
            ".github/workflows/release.yml: release notes include a test fixture "
            "or developer companion image"
        )


def validate_stable_tag_owner(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    stable_tag_workflows = []
    for workflow in workflows.values():
        push = workflow.events.get("push", {})
        tags = push.get("tags", []) if isinstance(push, dict) else []
        if any(isinstance(tag, str) and tag.startswith("v[0-9]") for tag in tags):
            stable_tag_workflows.append(workflow.path.name)
    if stable_tag_workflows != ["release.yml"]:
        errors.append(
            "Stable release tags must trigger only release.yml; found: "
            + ", ".join(sorted(stable_tag_workflows))
        )


def validate_nightly_docker_owner(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    nightly_docker_calls = []
    for workflow in workflows.values():
        for job_id, job in workflow.jobs.items():
            if not isinstance(job, dict) or local_target(job) != "docker-publish.yml":
                continue
            if job.get("with", {}).get("mode") == "nightly":
                nightly_docker_calls.append(f"{workflow.path.name}:{job_id}")
    if nightly_docker_calls != ["nightly-build.yml:docker"]:
        errors.append(
            "Exactly one nightly Docker publisher is required; found: "
            + ", ".join(sorted(nightly_docker_calls))
        )
    nightly = workflows.get("nightly-build.yml")
    docker = nightly.jobs.get("docker", {}) if nightly else {}
    if docker.get("with", {}).get("images") != "${{ needs.ci.outputs.publish_images }}":
        errors.append("nightly images must consume the planner publication inventory")


def validate_nightly_qualification(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    """Every day publishes the newest qualified main commit, whatever came before."""
    nightly = workflows.get("nightly-build.yml")
    if nightly is None:
        errors.append("missing nightly qualification")
        return
    schedules = nightly.events.get("schedule") or []
    crons = [entry.get("cron", "") for entry in schedules if isinstance(entry, dict)]
    if len(crons) != 1 or crons[0].split()[2:] != ["*", "*", "*"]:
        errors.append("nightly-build.yml must qualify main once every day")
    if "concurrency" in nightly.data:
        errors.append(
            "nightly-build.yml must not let a newer run cancel an older run's publication"
        )
    ci = nightly.jobs.get("ci", {})
    if ci.get("concurrency") != {
        "group": "nightly-qualification",
        "cancel-in-progress": "${{ github.event_name == 'workflow_dispatch' }}",
    } or "head" not in needs(ci):
        errors.append(
            "nightly-build.yml: a dispatch must cancel the qualification it supersedes, "
            "and a scheduled run must wait for it"
        )
    reserve = json.dumps(nightly.jobs.get("reserve", {}))
    for job_id in ("docker", "helm"):
        job = nightly.jobs.get(job_id, {})
        if "concurrency" in job:
            errors.append(
                f"nightly-build.yml: '{job_id}' publication must not be cancelled"
            )
        if (
            "tools/ci/nightly_tags.py" not in reserve
            or "reserve" not in needs(job)
            or "needs.reserve.outputs.publish == 'true'" not in job.get("if", "")
        ):
            errors.append(
                f"nightly-build.yml: '{job_id}' may publish only a date that is free "
                "or the run's own"
            )
    for job_id in ("ci", "helm"):
        if nightly.jobs.get(job_id, {}).get("with", {}).get("date") != (
            "${{ needs.head.outputs.date }}"
        ):
            errors.append(
                f"nightly-build.yml: '{job_id}' must use the run's one publication date"
            )
    retry = workflows.get("nightly-retry.yml")
    trigger = retry.events.get("workflow_run", {}) if retry else {}
    job = retry.jobs.get("retry", {}) if retry else {}
    if trigger.get("workflows") != [nightly.data.get("name")] or trigger.get(
        "types"
    ) != ["completed"]:
        errors.append("nightly-retry.yml must observe Nightly Qualification runs")
    elif "github.event.workflow_run.run_attempt == 1" not in job.get("if", ""):
        errors.append("nightly-retry.yml may re-run a qualification only once")


def validate_fixture_tag_policy(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    if "provider-mocker" in set(NIGHTLY_IMAGES) | RELEASE_IMAGES:
        errors.append("provider-mocker cannot follow product publication schedules")
    for mode in ("pr", "nightly", "release"):
        try:
            publication_tags("provider-mocker", mode, "", False, "20260101")
        except ValueError:
            continue
        errors.append(f"provider-mocker cannot be published in {mode} mode")


def validate_security_boundary(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    ast_owners = {
        workflow.path.name
        for workflow in workflows.values()
        if "ast_security_scanner.py" in workflow.path.read_text(encoding="utf-8")
    }
    if ast_owners != {"security-scan.yml"}:
        errors.append(
            "AST scanning must have one workflow owner; found: "
            + ", ".join(sorted(ast_owners))
        )
    for workflow in workflows.values():
        if "pull_request_target" in workflow.events:
            errors.append(
                f"{workflow.relative_path}: pull_request_target is not allowed"
            )
        text = workflow.path.read_text(encoding="utf-8")
        if "SPAM_DETECTION_SCRIPT" in text or "eval(" in text:
            errors.append(
                f"{workflow.relative_path}: hidden moderation code execution remains"
            )


def validate_removed_workflows(errors: list[str]) -> None:
    removed = {
        "cleanup-existing-spam.yml",
        "bindings-test.yml",
        "check-linked-issue.yml",
        "docker-release.yml",
        "issue-manager.yml",
        "owner-notification.yml",
        "anti-spam-filter.yml",
        "performance-nightly.yml",
        "skill-review.yml",
        "paper-build.yml",
        "router-learning-eval.yml",
        "recipe-distribution.yml",
        "docker-validate.yml",
    }
    existing = sorted(name for name in removed if (WORKFLOW_DIR / name).exists())
    if existing:
        errors.append("Obsolete workflows still exist: " + ", ".join(existing))


def validate_mergify_contract(errors: list[str]) -> None:
    path = REPO_ROOT / ".mergify.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sections = ("queue_conditions", "merge_conditions")
    queue_rules = data.get("queue_rules", [])
    default_rule = queue_rules[0] if queue_rules else {}
    for section in sections:
        conditions = default_rule.get(section, [])
        for context in ("PR Qualification", "CI Execution"):
            qualified_context = f"@github-actions/{context}"
            if (
                not isinstance(conditions, list)
                or f"check-success = {qualified_context}" not in conditions
            ):
                errors.append(
                    f".mergify.yml: {section} must require {qualified_context}"
                )
        serialized = json.dumps(conditions)
        obsolete = (
            "PR Gate",
            "@github-actions/PR Gate",
            "test-and-build",
            "Lint",
            "Unit Tests",
            "Verify Manifests",
            "Validate OLM Bundle",
        )
        if any(f"check-success = {context}" in serialized for context in obsolete):
            errors.append(f".mergify.yml: {section} retains compatibility contexts")
    if not default_rule.get("max_checks_retries"):
        errors.append(
            ".mergify.yml: the default queue rule must set max_checks_retries "
            "above 0, or Mergify checks in place and the queue waits for /ci run"
        )
    pull_request_rules = data.get("pull_request_rules", [])
    queue_rules = [
        rule
        for rule in pull_request_rules
        if isinstance(rule, dict)
        and isinstance(rule.get("actions"), dict)
        and "queue" in rule["actions"]
    ]
    if not any(
        REQUIRED_APPROVAL_CONDITION in rule.get("conditions", [])
        for rule in queue_rules
    ):
        errors.append(
            ".mergify.yml: pull request queue must require at least two "
            "approving reviews"
        )


def validate_workflow_policies(
    workflows: dict[str, WorkflowLike], errors: list[str]
) -> None:
    validate_pr_contract(workflows, errors)
    validate_main_publishers(workflows, errors)
    validate_main_latest(workflows, errors)
    validate_release_contract(workflows, errors)
    validate_security_boundary(workflows, errors)
    validate_removed_workflows(errors)
    validate_mergify_contract(errors)
