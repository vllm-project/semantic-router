"""Offline Router Learning recipe analysis command."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import click
import yaml

from cli.commands.common import exit_with_logged_error
from cli.commands.eval_rendering import render_recipe_learning_artifact
from cli.commands.recipe_learning_artifacts import (
    build_candidate_recipes,
    build_experience_seed_pack,
    build_recipe_learning_experiments,
    build_recipe_patch_suggestions,
    empty_recipe_patch,
)
from cli.commands.recipe_learning_findings import (
    build_recipe_learning_findings,
    build_run_findings,
)
from cli.commands.recipe_learning_metrics import (
    DecisionMetrics,
    DecisionScope,
    EvalCase,
    ExperienceCounts,
    optional_numeric,
    record_decision,
    record_decision_tier,
    tier_metrics_key,
    update_experience_counts,
    update_metrics,
)
from cli.commands.recipe_learning_runs import build_run_model_choice
from cli.consts import DEFAULT_API_PORT
from cli.router_management_client import (
    OBSERVABILITY_REPLAYS_PATH,
    RouterManagementClient,
)
from cli.terminal import echo
from cli.utils import get_logger

log = get_logger(__name__)

_DEFAULT_REPLAY_LIMIT = 100
_MAX_REPLAY_LIMIT = 100_000


def load_replay_records(
    replay_file: Path | None, endpoint: str | None, limit: int, timeout: int
) -> list[dict[str, Any]]:
    if replay_file is not None and endpoint:
        raise ValueError("Provide only one of --replay-file or --endpoint")
    if replay_file is not None:
        payload = json.loads(replay_file.read_text(encoding="utf-8"))
    else:
        limit = min(limit, _MAX_REPLAY_LIMIT)
        payload = fetch_replay_payload(endpoint or "", limit, timeout)
    return normalize_replay_payload(payload)


def fetch_replay_payload(
    endpoint: str, limit: int, timeout: float, filters: dict[str, str] | None = None
) -> Any:
    """Fetch up to limit records the list filters select, following next_offset
    past the Router's page cap.

    The list is newest first, so a record stored between two pages shifts the
    next one and repeats a record; records are kept once by id."""
    client = RouterManagementClient(endpoint or None, timeout=timeout)
    limit = max(1, limit)
    filters = filters or {}
    records: dict[Any, dict[str, Any]] = {}
    params = {**filters, "limit": str(limit)}
    offset = 0
    while True:
        payload = client.request(
            "GET", OBSERVABILITY_REPLAYS_PATH, params=params
        ).payload
        for record in normalize_replay_payload(payload):
            records.setdefault(record.get("id") or len(records), record)
        next_offset = payload.get("next_offset") if isinstance(payload, dict) else None
        stalled = not isinstance(next_offset, int) or next_offset <= offset
        if stalled or len(records) >= limit:
            break
        offset = next_offset
        params = {**filters, "limit": str(limit - len(records)), "offset": str(offset)}
    return {"object": "router_replay.list", "data": list(records.values())[:limit]}


def normalize_replay_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            records = payload["data"]
        elif isinstance(payload.get("records"), list):
            records = payload["records"]
        else:
            records = [payload]
    else:
        raise ValueError(
            "Replay input must be a record, a record list, or a router_replay.list payload"
        )

    normalized = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Replay record {index} must be an object")
        normalized.append(record)
    return normalized


def load_eval_cases(cases_file: Path | None) -> dict[str, EvalCase]:
    if cases_file is None:
        return {}
    payload = json.loads(cases_file.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        payload = payload["cases"]
    if not isinstance(payload, list):
        raise ValueError(
            "--cases-file must contain a JSON array or an object with cases[]"
        )

    cases: dict[str, EvalCase] = {}
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Eval case {index} must be an object")
        case = EvalCase(
            replay_id=str(item.get("replay_id") or item.get("id") or "").strip(),
            request_id=str(item.get("request_id") or "").strip(),
            expected_decision=str(item.get("expected_decision") or "").strip(),
            expected_model=str(item.get("expected_model") or "").strip(),
            max_cost=optional_numeric(
                item.get("max_cost")
                if "max_cost" in item
                else item.get("expected_max_cost")
            ),
            max_latency_ms=optional_numeric(
                item.get("max_latency_ms")
                if "max_latency_ms" in item
                else item.get("expected_max_latency_ms")
            ),
        )
        for key in (case.replay_id, case.request_id):
            if key:
                cases[key] = case
    return cases


def build_recipe_learning_artifact(
    records: list[dict[str, Any]],
    cases: dict[str, EvalCase] | None = None,
    recipe: dict[str, Any] | None = None,
    *,
    generate_patches: bool = True,
    values_per_success: list[float] | None = None,
) -> dict[str, Any]:
    metrics_payload, experience_counts = build_metrics_payload(records, cases or {})
    metrics_payload["runs"] = build_run_model_choice(records, values_per_success)
    findings = build_recipe_learning_findings(metrics_payload) + build_run_findings(
        metrics_payload["runs"], recipe
    )
    recipe_patch = (
        build_recipe_patch_suggestions(findings)
        if generate_patches
        else empty_recipe_patch("report_only")
    )
    candidate_recipes = build_candidate_recipes(recipe, recipe_patch)
    return {
        "object": "router_learning.recipe_learning",
        "metrics": metrics_payload,
        "findings": findings,
        "candidate_recipes": candidate_recipes,
        "experiment_results": build_recipe_learning_experiments(
            metrics_payload,
            candidate_recipes,
        ),
        "recipe_patch": recipe_patch,
        "experience_seed_pack": build_experience_seed_pack(experience_counts),
    }


def build_metrics_payload(
    records: list[dict[str, Any]], case_index: dict[str, EvalCase]
) -> tuple[dict[str, Any], ExperienceCounts]:
    global_metrics = DecisionMetrics()
    per_decision: dict[DecisionScope, DecisionMetrics] = {}
    per_tier: dict[str, DecisionMetrics] = {}
    experience_counts: ExperienceCounts = {}

    for record in records:
        scope = DecisionScope(
            str(record.get("recipe") or "").strip(), record_decision(record)
        )
        metrics = per_decision.setdefault(scope, DecisionMetrics())
        tier = tier_metrics_key(record_decision_tier(record))
        tier_metrics = per_tier.setdefault(tier, DecisionMetrics())
        update_metrics(global_metrics, record, case_index)
        update_metrics(metrics, record, case_index)
        update_metrics(tier_metrics, record, case_index)
        update_experience_counts(experience_counts, scope, record)

    return (
        {
            "records": len(records),
            "overall": global_metrics.to_json(),
            "per_decision": {
                scope.key: {
                    "recipe": scope.recipe,
                    "decision": scope.decision,
                    **metrics.to_json(),
                }
                for scope, metrics in sorted(per_decision.items())
            },
            "per_tier": {
                tier: metrics.to_json() for tier, metrics in sorted(per_tier.items())
            },
        },
        experience_counts,
    )


def _report_files(artifact: dict[str, Any]) -> dict[str, bytes]:
    """Reproduce the exact output files from a recipe-learning summary."""
    sections = {
        "metrics.json": artifact["metrics"],
        "findings.json": artifact["findings"],
        "recipe_patch.json": artifact["recipe_patch"],
        "experiment_results.json": artifact["experiment_results"],
        "experience_seed_pack.json": artifact["experience_seed_pack"],
    }
    files = {
        name: (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode()
        for name, payload in sections.items()
    }
    for index, candidate in enumerate(artifact["candidate_recipes"], start=1):
        # A previous summary is input. Never use its IDs as filesystem paths.
        candidate_id = f"candidate_{index:02d}"
        if candidate["id"] == candidate_id and candidate["recipe"] is not None:
            # Expand YAML aliases just as summary.json does, so the next run
            # can reproduce these bytes even when recipes share YAML anchors.
            recipe = json.loads(json.dumps(candidate["recipe"]))
            files[f"{candidate_id}.yaml"] = yaml.safe_dump(
                recipe, sort_keys=False
            ).encode()
    files["summary.json"] = (
        json.dumps(artifact, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    return files


def _previous_report(output_dir: Path) -> dict[str, bytes]:
    summary = output_dir / "summary.json"
    if summary.is_symlink() or not summary.is_file():
        return {}
    try:
        previous = json.loads(summary.read_bytes())
        if previous["object"] == "router_learning.recipe_learning":
            return _report_files(previous)
    except (KeyError, TypeError, ValueError):
        pass
    raise click.ClickException(
        f"Unrecognized report in {summary}. Choose a different --output-dir."
    )


def write_recipe_learning_artifacts(
    artifact: dict[str, Any], output_dir: Path, *, inputs: tuple[Path | None, ...] = ()
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    previous = _previous_report(output_dir)
    current = _report_files(artifact)
    protected = [source for source in inputs if source is not None]
    # Check every destination before replacing any part of the previous report.
    owned: dict[str, int] = {}
    for name, data in previous.items():
        path = output_dir / name
        if path.is_symlink() or not path.is_file():
            continue
        if any(path.samefile(source) for source in protected):
            continue
        if path.read_bytes() == data:
            owned[name] = path.stat().st_mode
    for name in sorted(current.keys() - owned.keys()):
        path = output_dir / name
        if path.is_symlink() or path.exists():
            raise click.ClickException(
                f"Refusing to overwrite {path}. Choose a different --output-dir."
            )

    with TemporaryDirectory(dir=output_dir) as staging:
        for name, data in current.items():
            staged = Path(staging) / name
            staged.write_bytes(data)
            if name in owned:
                # Replacing the inode must not widen access to a private report.
                staged.chmod(staged.stat().st_mode & owned[name] & 0o666)
        for name in owned.keys() - current.keys():
            (output_dir / name).unlink()
        for name in current:
            (Path(staging) / name).replace(output_dir / name)


@click.command("recipe-learning")
@click.option(
    "--replay-file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Router replay JSON file. Accepts a router_replay.list payload or a record array.",
)
@click.option(
    "--endpoint",
    default=None,
    help=(
        "Router management base URL (origin or /api/v1). "
        f"Defaults to http://localhost:{DEFAULT_API_PORT}, with VLLM_SR_PORT_OFFSET "
        "added to the port, when --replay-file is omitted."
        " Uses VSR_MGMT_TOKEN for bearer auth when set."
    ),
)
@click.option(
    "--cases-file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Optional eval cases JSON with replay_id/request_id plus expected_decision or expected_model.",
)
@click.option(
    "--recipe-file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Optional current recipe YAML used to materialize complete candidate recipe variants.",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help=(
        f"Replay records to fetch from the endpoint, in pages of 100. Defaults to "
        f"{_DEFAULT_REPLAY_LIMIT}, or with --value-per-success to every record up "
        f"to {_MAX_REPLAY_LIMIT}, so runs are not cut short."
    ),
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    help="Directory for metrics/findings/patch/seed-pack artifacts.",
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    help="Print the full recipe-learning artifact.",
)
@click.option(
    "--report-only",
    is_flag=True,
    help="Compute metrics and findings without generating recipe patches.",
)
@click.option(
    "--value-per-success",
    "values_per_success",
    type=float,
    multiple=True,
    help=(
        "Value of one successful run (an agent task whose outcome was reported), in the "
        "replay cost currency. Repeat to compare several. Enables default-model "
        "recommendations from run outcomes and realized run cost."
    ),
)
@click.option(
    "--timeout", default=15, show_default=True, help="HTTP request timeout in seconds."
)
@exit_with_logged_error(log)
def recipe_learning(
    replay_file: Path | None,
    endpoint: str | None,
    cases_file: Path | None,
    recipe_file: Path | None,
    limit: int | None,
    output_dir: Path | None,
    output_json: bool,
    report_only: bool,
    values_per_success: tuple[float, ...],
    timeout: int,
) -> None:
    """Analyze replay and outcomes to produce recipe-learning artifacts."""

    if limit is None:
        limit = _MAX_REPLAY_LIMIT if values_per_success else _DEFAULT_REPLAY_LIMIT
    records = load_replay_records(replay_file, endpoint, limit, timeout)
    cases = load_eval_cases(cases_file)
    recipe = load_recipe_file(recipe_file)
    artifact = build_recipe_learning_artifact(
        records,
        cases,
        recipe,
        generate_patches=not report_only,
        values_per_success=list(values_per_success),
    )
    if output_dir is not None:
        write_recipe_learning_artifacts(
            artifact, output_dir, inputs=(recipe_file, replay_file, cases_file)
        )
    if output_json:
        echo(json.dumps(artifact, indent=2, ensure_ascii=False))
        return
    render_recipe_learning_artifact(artifact, output_dir)


def load_recipe_file(recipe_file: Path | None) -> dict[str, Any] | None:
    if recipe_file is None:
        return None
    payload = yaml.safe_load(recipe_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("--recipe-file must contain a YAML object")
    return payload
