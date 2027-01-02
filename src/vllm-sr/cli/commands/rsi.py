"""Unified RSI control plane for agent-driven project optimization."""

from __future__ import annotations

import json
from pathlib import Path

import click

from cli.rsi.agent_entry import prepare_agent_config
from cli.rsi.contract import candidate_failure, dump, exit_code, receipt
from cli.rsi.model.service import ModelService
from cli.rsi.session import RsiSession


def _emit(payload: dict) -> None:
    click.echo(dump(payload))
    code = exit_code(payload)
    if code:
        raise click.exceptions.Exit(code)


def _session(workdir: Path) -> RsiSession:
    return RsiSession(workdir)


def _model(workdir: Path) -> ModelService:
    return ModelService(workdir)


@click.group()
def rsi() -> None:
    """Judge an agent campaign for Routing, System, or Model RSI.

    Commands print vllm-sr.rsi.v1 JSON receipts. Follow cli/rsi/AGENT.md.
    The kernel freezes, measures, accepts, and restores. Codex, InferRSI, or a
    human proposes. Recipe-lab recipe evolution stays on
    `python -m recipe_lab.rsi.cli`.
    """


@rsi.command("init")
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--name", default="default", show_default=True)
@click.option(
    "--layer",
    type=click.Choice(["recipe", "system", "model"]),
    default="system",
    show_default=True,
)
@click.option(
    "--backend",
    type=click.Choice(["local", "native", "fixture"]),
    default="native",
    show_default=True,
)
@click.option(
    "--metric", default=None, help="Primary metric, for example latency_p50_s."
)
@click.option(
    "--direction",
    type=click.Choice(["minimize", "maximize"]),
    default=None,
)
@click.option(
    "--profile",
    type=click.Choice(["smoke", "quick", "standard"]),
    default="quick",
    show_default=True,
    help="Official sr-bench profile.",
)
@click.option(
    "--manifest",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Frozen sr-bench plan from `vllm-sr benchmark plan`.",
)
@click.option(
    "--source-root", default=".", show_default=True, type=click.Path(path_type=Path)
)
@click.option(
    "--config",
    "config_path",
    default="config.yaml",
    show_default=True,
    type=click.Path(path_type=Path),
)
@click.option("--model-root", type=click.Path(path_type=Path))
@click.option("--router-bin", type=click.Path(path_type=Path, dir_okay=False))
@click.option("--rounds", default=8, show_default=True, type=int)
@click.option("--min-accuracy", type=float, default=None)
@click.option("--max-error-rate", type=float, default=None)
@click.option(
    "--proposer",
    type=click.Choice(["workspace", "command"]),
    default="workspace",
    show_default=True,
    help="workspace: the agent writes the candidate. command: invoke VLLM_SR_RSI_PROPOSER.",
)
def rsi_init(
    output: Path,
    name: str,
    layer: str,
    backend: str,
    metric: str | None,
    direction: str | None,
    profile: str,
    manifest: Path | None,
    source_root: Path,
    config_path: Path,
    model_root: Path | None,
    router_bin: Path | None,
    rounds: int,
    min_accuracy: float | None,
    max_error_rate: float | None,
    proposer: str,
) -> None:
    """Write an IntentSpec for this project."""
    _emit(
        RsiSession.init(
            output,
            name=name,
            layer=layer,
            backend=backend,
            metric=metric,
            direction=direction,
            profile=profile,
            manifest=manifest,
            source_root=source_root,
            config=config_path,
            model_root=model_root,
            router_bin=router_bin,
            rounds=rounds,
            min_accuracy=min_accuracy,
            max_error_rate=max_error_rate,
            proposer=proposer,
        )
    )


@rsi.command("start")
@click.option(
    "--intent",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_start(intent: Path, workdir: Path) -> None:
    """Freeze identity, scope, and the measurement contract."""
    _emit(_session(workdir).start(intent))


@rsi.command("baseline")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_baseline(workdir: Path) -> None:
    """Measure the current incumbent."""
    _emit(_session(workdir).baseline())


@rsi.command("status")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_status(workdir: Path) -> None:
    """Show the frozen intent, incumbent, and round count."""
    _emit(_session(workdir).status())


@rsi.command("diagnose")
@click.option(
    "--file",
    "diagnosis_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option("--summary", default=None, help="Short diagnosis when no file is given.")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_diagnose(
    diagnosis_path: Path | None, summary: str | None, workdir: Path
) -> None:
    """Record an optional diagnosis before proposing a candidate."""
    if diagnosis_path is None and not (summary or "").strip():
        raise click.ClickException("diagnose requires --file or --summary")
    _emit(_session(workdir).diagnose(diagnosis_path=diagnosis_path, summary=summary))


@rsi.command("propose")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_propose(workdir: Path) -> None:
    """Ask the configured proposer adapter for one candidate."""
    _emit(_session(workdir).propose())


@rsi.command("ceiling")
@click.option(
    "--ledger",
    "ledger_path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Recipe-lab Routing RSI ledger.jsonl.",
)
@click.option("--window", default=3, show_default=True, type=int)
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_ceiling(ledger_path: Path, window: int, workdir: Path) -> None:
    """Detect a Routing RSI plateau and recommend an inner plane."""
    _emit(_session(workdir).ceiling(ledger_path, window=window))


@rsi.command("round")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_round(workdir: Path) -> None:
    """Evaluate the current candidate and accept or reject it."""
    _emit(_session(workdir).round())


@rsi.command("final")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_final(workdir: Path) -> None:
    """Independently retest the retained incumbent."""
    _emit(_session(workdir).final())


@rsi.command("rollback")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_rollback(workdir: Path) -> None:
    """Restore the last accepted incumbent snapshot."""
    _emit(_session(workdir).rollback())


@rsi.command("ledger")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
@click.option("--limit", default=50, show_default=True, type=int)
def rsi_ledger(workdir: Path, limit: int) -> None:
    """Show recent RSI ledger events."""
    _emit(_session(workdir).show_ledger(limit))


@rsi.group("data")
def rsi_data() -> None:
    """Export frozen training snapshots for the model layer."""


@rsi_data.command("export")
@click.option(
    "--source", type=click.Choice(["labels", "replay", "bench"]), required=True
)
@click.option(
    "--input", "input_path", required=True, type=click.Path(path_type=Path, exists=True)
)
@click.option("--out", "output_dir", required=True, type=click.Path(path_type=Path))
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_data_export(
    source: str,
    input_path: Path,
    output_dir: Path,
    workdir: Path,
) -> None:
    """Export a development snapshot. Holdout data is rejected."""
    _emit(_model(workdir).export_data(source, input_path, output_dir))


@rsi.group("adapter")
def rsi_adapter() -> None:
    """Train, load, and qualify a signal-model adapter."""


@rsi_adapter.command("train")
@click.option("--adapter-name", required=True)
@click.option("--snapshot", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--out", "destination", required=True, type=click.Path(path_type=Path))
@click.option("--base-revision", default="local", show_default=True)
@click.option("--params", default="{}")
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_adapter_train(
    adapter_name: str,
    snapshot: Path,
    destination: Path,
    base_revision: str,
    params: str,
    workdir: Path,
) -> None:
    """Run an external GPU trainer; vllm-sr only checks the adapter package."""
    try:
        parsed = json.loads(params)
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"params must be JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise click.ClickException("params must be a JSON object")
    _emit(
        _model(workdir).train_adapter(
            adapter_name=adapter_name,
            snapshot=snapshot,
            destination=destination,
            base_revision=base_revision,
            params=parsed,
        )
    )


@rsi_adapter.command("load")
@click.option("--artifact", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--model-root", type=click.Path(path_type=Path, exists=True))
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_adapter_load(artifact: Path, model_root: Path | None, workdir: Path) -> None:
    """Bind a candidate signal-model adapter without rewriting config."""
    _emit(_model(workdir).load_adapter(artifact, model_root))


@rsi_adapter.command("qualify")
@click.option("--snapshot", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--artifact", type=click.Path(path_type=Path, exists=True))
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_adapter_qualify(snapshot: Path, artifact: Path | None, workdir: Path) -> None:
    """Score the candidate adapter on a frozen labeled snapshot."""
    _emit(_model(workdir).qualify(snapshot, artifact))


@rsi.command("agent-config")
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(path_type=Path, exists=True),
)
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option(
    "--workdir", default=".rsi", show_default=True, type=click.Path(path_type=Path)
)
def rsi_agent_config(config_path: Path, output: Path, workdir: Path) -> None:
    """Publish the optimizer gateway entrypoint used by an RSI agent."""
    try:
        payload = prepare_agent_config(config_path, output)
    except (OSError, ValueError) as exc:
        _emit(candidate_failure("agent-config", str(exc)))
        return
    _emit(receipt("agent-config", **payload))
