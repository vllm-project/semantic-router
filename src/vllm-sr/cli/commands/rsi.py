"""Thin vllm-sr facade over recipe_lab.rsi (issue #8428).

Installation: install recipe-lab editable from tools/recipe-lab, or set
PYTHONPATH to include tools/recipe-lab. This module does not reimplement
orchestration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click


def _delegate(argv: list[str]) -> None:
    try:
        from recipe_lab.rsi.cli import main as rsi_main
    except ImportError as exc:  # pragma: no cover - env dependent
        raise click.ClickException(
            "recipe-lab is required for `vllm-sr rsi`. "
            "Install with: pip install -e tools/recipe-lab "
            f"(import error: {exc})"
        ) from exc
    code = rsi_main(argv)
    if code:
        sys.exit(code)


def _common_options(fn):
    fn = click.option(
        "--evidence",
        default=None,
        help="JSONL evidence file for diagnose",
    )(fn)
    fn = click.option(
        "--model",
        multiple=True,
        help="Inventory model (repeatable)",
    )(fn)
    fn = click.option(
        "--workdir",
        default=".rsi",
        show_default=True,
        type=click.Path(),
        help="RSI state directory",
    )(fn)
    fn = click.option(
        "--intent",
        required=True,
        type=click.Path(exists=True, dir_okay=False),
        help="IntentSpec YAML",
    )(fn)
    return fn


@click.group()
def rsi() -> None:
    """Router Self-Improvement control plane (see issue #8428)."""


@rsi.command("init")
@click.option("--output", required=True, type=click.Path(), help="Write IntentSpec YAML")
@click.option("--name", default="default")
@click.option("--provider-name", default="local")
@click.option("--base-url", default="http://127.0.0.1:8000/v1")
@click.option("--autonomy", default="shadow")
def rsi_init(output, name, provider_name, base_url, autonomy) -> None:
    """Write a minimal IntentSpec."""
    _delegate(
        [
            "init",
            "--output",
            output,
            "--name",
            name,
            "--provider-name",
            provider_name,
            "--base-url",
            base_url,
            "--autonomy",
            autonomy,
        ]
    )


@rsi.command("plan")
@_common_options
def rsi_plan(intent, workdir, model, evidence) -> None:
    """Resolve IntentSpec and print effective RSI plan."""
    argv = ["plan", "--intent", intent, "--workdir", workdir]
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)


@rsi.command("status")
@_common_options
def rsi_status(intent, workdir, model, evidence) -> None:
    """Show active version, graduation, and ledger tail."""
    argv = ["status", "--intent", intent, "--workdir", workdir]
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)


@rsi.command("bootstrap")
@_common_options
def rsi_bootstrap(intent, workdir, model, evidence) -> None:
    """Create Version 0 BootstrapRecipe if missing."""
    argv = ["bootstrap", "--intent", intent, "--workdir", workdir]
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)


@rsi.command("run")
@_common_options
def rsi_run(intent, workdir, model, evidence) -> None:
    """Run one RSI long-loop iteration."""
    argv = ["run", "--intent", intent, "--workdir", workdir]
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)


@rsi.command("ledger")
@_common_options
def rsi_ledger(intent, workdir, model, evidence) -> None:
    """Show recent RSI ledger events."""
    argv = ["ledger", "--intent", intent, "--workdir", workdir]
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)


@rsi.command("set-autonomy")
@click.argument("mode", type=click.Choice(["observe", "propose", "shadow", "canary", "auto"]))
@_common_options
def rsi_set_autonomy(mode, intent, workdir, model, evidence) -> None:
    """Set autonomy mode (auto/canary fail closed on graduation)."""
    argv = ["set-autonomy", "--intent", intent, "--workdir", workdir, mode]
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)


@rsi.command("rollback")
@click.option("--to", "version_id", default=None)
@_common_options
def rsi_rollback(version_id, intent, workdir, model, evidence) -> None:
    """Rollback to a prior Version."""
    argv = ["rollback", "--intent", intent, "--workdir", workdir]
    if version_id:
        argv.extend(["--to", version_id])
    for m in model:
        argv.extend(["--model", m])
    if evidence:
        argv.extend(["--evidence", evidence])
    _delegate(argv)
