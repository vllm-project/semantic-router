"""User-facing offline commands for the built-in routing recipe bundles."""

from __future__ import annotations

import json
from functools import wraps
from pathlib import Path

import click
import yaml

from cli.builtin_recipes import export_builtin_bundle, list_builtin_recipes
from cli.model_catalog import DEFAULT_CHANNEL
from cli.parser import ConfigParseError

RETIRED_INIT = (
    "recipe builtin init was retired with the MoM recipes: start a routing recipe"
    " with `vllm-sr serve --recipe <id>` and set up its models in the Dashboard, or"
    " write its config with `vllm-sr recipe export '<link>'`"
)


def _command(function):
    @wraps(function)
    def run(*args, **kwargs):
        try:
            result = function(*args, **kwargs)
        except (OSError, ValueError, ConfigParseError, yaml.YAMLError) as error:
            raise click.ClickException(str(error)) from error
        click.echo(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))

    return click.option(
        "--catalog-version", default=DEFAULT_CHANNEL, show_default=True
    )(run)


@click.group()
def builtin() -> None:
    """List or export the installed routing recipe bundles without a running Router."""


@builtin.command("list")
@_command
def list_recipes(catalog_version: str):
    """List the installed bundles, their recipes and each decision's algorithm as JSON."""
    return list_builtin_recipes(catalog_version)


@builtin.command("export")
@click.argument("bundle")
@click.option(
    "--output-dir", required=True, type=click.Path(path_type=Path, file_okay=False)
)
@_command
def export(bundle: str, output_dir: Path, catalog_version: str):
    """Export an exact five-file BUNDLE to a new directory."""
    return export_builtin_bundle(bundle, output_dir, catalog_version)


@builtin.command(
    "init",
    hidden=True,
    add_help_option=False,
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
def retired_init() -> None:
    """Retired with the MoM recipes."""
    raise click.ClickException(RETIRED_INIT)
