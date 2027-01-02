"""`vllm-sr recipe export`: a recipe's configuration as YAML, for config as code."""

from __future__ import annotations

from pathlib import Path

import click

from cli import recipe_link as rl
from cli.config_yaml import safe_load_router_config
from cli.parser import ConfigParseError, parse_user_config_data
from cli.validator import validate_user_config


def _validate(text: str) -> list[str]:
    """What the CLI's own checks find wrong with the configuration, read from the
    text the file will hold."""
    try:
        parsed = parse_user_config_data(
            safe_load_router_config(text), log_summary=False
        )
    except ConfigParseError as exc:
        return [str(exc)]
    return [str(error) for error in validate_user_config(parsed, log_summary=False)]


def _said(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


@click.command("export")
@click.argument("recipe_ref", metavar="ID|LINK")
@click.option(
    "--output",
    "-o",
    default="config.yaml",
    show_default=True,
    help="Where to write the configuration; - writes it to standard output.",
)
@click.option(
    "--style",
    default=None,
    help="The recommendation style (a model pack) whose models it binds, in place"
    " of the link's.",
)
@click.option(
    "--decision-model",
    default=None,
    help="The decision model, by slug or model id, in place of the link's.",
)
@click.option(
    "--platform",
    type=click.Choice(sorted(rl.TAXONOMY_PLATFORMS)),
    default=None,
    help="Where the decision model runs, in place of the link's hardware"
    " (default: the device the Router finds).",
)
@click.option("--force", is_flag=True, help="Replace an existing output file.")
def export(recipe_ref, output, style, decision_model, platform, force):
    """Write a recipe's configuration to a YAML file, for configuration as code.

    Its decisions are bound to the recommendation style's models, which read
    their credentials from the variables it names; no key is written.
    ID|LINK is a recipe ID, such as software-engineering, or its page on
    recipes.vllm-sr.ai. Serve the file with vllm-sr serve --config, or deploy
    it as code, as Kubernetes does. Nothing is fetched: the recipes come with
    this vllm-sr.
    """
    destination = None if output == "-" else Path(output)
    if destination is not None and destination.exists() and not force:
        raise click.ClickException(
            f"{destination} already exists; pass --force to replace it."
        )
    try:
        catalog = rl.RecipeCatalog.find()
        resolved = rl.resolve(
            recipe_ref,
            catalog=catalog,
            platform=platform,
            decision_model=decision_model,
            style=style,
        )
    except rl.RecipeError as exc:
        raise click.ClickException(str(exc)) from exc
    text = catalog.render(resolved.config)
    errors = _validate(text)
    if errors:
        raise click.ClickException(
            f"{resolved.id} composed a configuration this vllm-sr refuses, which is a"
            f" bug in the recipe: {'; '.join(errors)}"
        )
    if destination is None:
        click.echo(text, nl=False)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")

    def say(line: str) -> None:
        click.echo(line, err=True)

    device = (
        f"on {resolved.platform}"
        if resolved.platform
        else "on the device the Router finds"
    )
    say(
        f"{resolved.recipe} {resolved.version}: style {resolved.style}, decision model"
        f" {resolved.decision_model} {device}."
    )
    for note in resolved.notes:
        say(note)
    if destination is not None:
        say(f"Wrote {destination}.")
    names = resolved.key_names()
    if names:
        say(
            f"Its providers read their keys from {_said(names)}: set them where the"
            " Router runs (the file holds none)."
        )
    say(
        "Change any model it binds there, then vllm-sr config validate --config"
        f" {output if destination else 'config.yaml'} and vllm-sr serve --config"
        " with it, or deploy it as code."
    )
