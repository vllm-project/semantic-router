"""The installed routing recipe bundles are listed and exported without a live
Router, and the retired MoM paths name what replaced them."""

import json

import pytest
from cli import builtin_recipes_json
from cli.builtin_recipes import list_builtin_recipes
from cli.commands.recipe_builtin import RETIRED_INIT
from cli.main import main as cli
from cli.model_bundle import model_bundle_digest
from cli.retired_recipes import MIGRATION
from click.testing import CliRunner

ROUTING_RECIPES = (
    "business",
    "hardware-engineering",
    "information-technology",
    "operations",
    "private-assistant",
    "research",
    "sales-marketing",
    "software-engineering",
    "solutions",
)


def test_list_names_each_routing_recipe_and_its_decisions():
    listing = list_builtin_recipes()
    assert listing["catalog_version"] == "latest"
    bundles = {bundle["name"]: bundle for bundle in listing["bundles"]}
    assert sorted(bundles) == sorted(ROUTING_RECIPES)
    for name, bundle in bundles.items():
        recipe = next(item for item in bundle["recipes"] if item["name"] == name)
        assert recipe["decisions"], name
        for decision in recipe["decisions"]:
            assert decision["minimum_candidates"] >= 0
            if decision["minimum_candidates"]:
                assert decision["algorithm"]


def test_export_writes_the_verified_five_files(tmp_path):
    runner = CliRunner()
    result = runner.invoke(cli, ["recipe", "builtin", "list"])
    assert result.exit_code == 0, result.output
    bundle = next(
        item
        for item in json.loads(result.output)["bundles"]
        if item["name"] == "software-engineering"
    )
    destination = tmp_path / "bundle"
    command = [
        "recipe",
        "builtin",
        "export",
        "software-engineering",
        "--output-dir",
        str(destination),
    ]
    result = runner.invoke(cli, command)
    assert result.exit_code == 0, result.output
    assert model_bundle_digest(destination) == bundle["sha256"]
    assert sorted(path.name for path in destination.iterdir()) == sorted(
        bundle["files"]
    )
    repeated = runner.invoke(cli, command)
    assert repeated.exit_code != 0
    assert model_bundle_digest(destination) == bundle["sha256"]


def test_the_mom_bundle_names_its_replacement(tmp_path):
    result = CliRunner().invoke(
        cli,
        ["recipe", "builtin", "export", "mom-v1", "--output-dir", str(tmp_path / "x")],
    )
    assert result.exit_code == 1
    assert "mom-v1 was the MoM built-in bundle" in result.output
    assert "software-engineering" in result.output
    assert MIGRATION in result.output
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["balance", "--bundle", "mom-v1", "--config", "c.yaml", "--bindings", "b.yaml"],
        ["--help"],
    ],
)
def test_init_is_retired_with_a_pointer_to_its_replacements(tmp_path, arguments):
    result = CliRunner().invoke(cli, ["recipe", "builtin", "init", *arguments])
    assert result.exit_code == 1
    assert result.output.strip() == f"Error: {RETIRED_INIT}"
    assert "vllm-sr serve --recipe" in RETIRED_INIT
    assert "vllm-sr recipe export" in RETIRED_INIT


def test_help_lists_only_list_and_export():
    result = CliRunner().invoke(cli, ["recipe", "builtin", "--help"])
    assert result.exit_code == 0, result.output
    commands = result.output.split("Commands:", 1)[1].split()
    assert "list" in commands and "export" in commands
    assert "init" not in commands


def test_json_interface_lists_the_bundles(capsys):
    assert builtin_recipes_json.main(["list"]) == 0
    assert json.loads(capsys.readouterr().out) == list_builtin_recipes()
    with pytest.raises(SystemExit) as refused:
        builtin_recipes_json.main(["compose"])
    assert refused.value.code == 2
