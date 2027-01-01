from __future__ import annotations

import json
from pathlib import Path

import pytest
from cli import recipe_link
from cli.config_schema import routing_surface_catalog, schema_document, surface_types
from cli.config_schema.validation import validate_config_structure
from cli.config_schema.views import schema_view
from cli.config_yaml import safe_load_router_config
from cli.main import main
from cli.parser import parse_user_config_data
from cli.validator import validate_user_config
from click.testing import CliRunner
from jsonschema import Draft202012Validator


def test_bundled_schema_exposes_router_surface_catalog() -> None:
    document = schema_document()
    Draft202012Validator.check_schema(document)
    catalog = routing_surface_catalog()

    assert document["$id"].endswith("router-config-v0.5.schema.json")
    assert "setup" not in document["properties"]
    assert "hallucination" in surface_types("signals")
    assert "multi_factor" in surface_types("algorithms")
    assert "router_replay" in surface_types("plugins")
    assert "shadow_dispatch" not in surface_types("plugins")
    assert catalog["validation"]["endpoint"] == "/api/v1/config/validate"


def test_config_schema_command_defaults_to_compact_index() -> None:
    result = CliRunner().invoke(main, ["config", "schema"])

    assert result.exit_code == 0, result.output
    document = json.loads(result.output)
    assert document["contract_version"] == "vllm-sr/config-schema/v1"
    assert document["default_view"] == "index"
    assert document["schema_etag"].startswith('"sha256:')
    assert "signals" not in document


def test_config_schema_command_supports_full_section_and_surface_views() -> None:
    runner = CliRunner()

    full = runner.invoke(main, ["config", "schema", "--full"])
    assert full.exit_code == 0, full.output
    assert json.loads(full.output)["x-vllm-sr"]["contract_version"] == (
        "vllm-sr/config-schema/v1"
    )

    section = runner.invoke(
        main, ["config", "schema", "--section", "global.router.learning"]
    )
    assert section.exit_code == 0, section.output
    section_document = json.loads(section.output)
    assert section_document["x-vllm-sr-view"]["path"] == "global.router.learning"
    assert section_document["x-vllm-sr-view"]["detail"] == "summary"
    assert section_document["fields"]
    assert "$defs" not in section_document
    assert len(section.output) < len(full.output)

    expanded = runner.invoke(
        main,
        [
            "config",
            "schema",
            "--section",
            "global.router.learning",
            "--expanded",
        ],
    )
    assert expanded.exit_code == 0, expanded.output
    expanded_document = json.loads(expanded.output)
    assert expanded_document["x-vllm-sr-view"]["detail"] == "expanded"
    assert "$defs" in expanded_document

    surface = runner.invoke(main, ["config", "schema", "--surface", "algorithm:static"])
    assert surface.exit_code == 0, surface.output
    assert json.loads(surface.output)["x-vllm-sr-surface"]["type"] == "static"

    incompatible = runner.invoke(
        main, ["config", "schema", "--full", "--section", "global"]
    )
    assert incompatible.exit_code != 0
    assert "use only one" in incompatible.output


def test_config_schema_command_uses_management_origin_and_auth_client(
    monkeypatch,
) -> None:
    captured = {}

    class Client:
        def __init__(self, endpoint, *, timeout, token_env):
            captured.update(
                endpoint=endpoint,
                timeout=timeout,
                token_env=token_env,
            )

        def get_config_schema(self, **kwargs):
            captured["view"] = kwargs
            return type("Response", (), {"payload": {"remote": True}})()

    monkeypatch.setattr("cli.commands.config.RouterManagementClient", Client)

    result = CliRunner().invoke(
        main,
        [
            "config",
            "schema",
            "--endpoint",
            "https://router.example",
            "--token-env",
            "ROUTER_TOKEN",
            "--timeout",
            "7",
            "--surface",
            "algorithm:multi_factor",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"remote": True}
    assert captured == {
        "endpoint": "https://router.example",
        "timeout": 7.0,
        "token_env": "ROUTER_TOKEN",
        "view": {
            "view": "surface",
            "path": None,
            "surface_kind": "algorithm",
            "surface_name": "multi_factor",
            "expanded": False,
        },
    }


def test_config_init_creates_valid_minimal_template_without_overwriting(
    tmp_path: Path,
) -> None:
    output = tmp_path / "nested" / "config.yaml"
    runner = CliRunner()

    created = runner.invoke(main, ["config", "init", "--output", str(output)])

    assert created.exit_code == 0, created.output
    config = safe_load_router_config(output.read_text(encoding="utf-8"))
    assert validate_config_structure(config) == []
    assert config["recipes"][0]["decisions"][0]["modelRefs"][0]["model"] == (
        config["providers"]["models"][0]["name"]
    )

    original = output.read_text(encoding="utf-8")
    refused = runner.invoke(main, ["config", "init", "--output", str(output)])
    assert refused.exit_code != 0
    assert "already exists" in refused.output
    assert output.read_text(encoding="utf-8") == original


def test_python_progressive_index_covers_every_surface_catalog() -> None:
    index = schema_view(schema_document())

    assert {"signal", "algorithm", "plugin", "projection"} == set(index["surfaces"])
    assert "global" in {entry["path"] for entry in index["sections"]}


def test_reference_config_matches_generated_structure() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    with (repository_root / "config" / "config.yaml").open(encoding="utf-8") as stream:
        config = safe_load_router_config(stream)

    assert validate_config_structure(config) == []


def test_protection_cache_economics_matches_generated_structure() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    with (repository_root / "config" / "config.yaml").open(encoding="utf-8") as stream:
        config = safe_load_router_config(stream)
    tuning = config["global"]["router"]["learning"]["protection"]["tuning"]

    assert tuning["cache_economics"] == {
        "enabled": True,
        "cache_ttl_seconds": 300,
        "default_remaining_turns": 3,
    }
    assert validate_config_structure(config) == []
    tuning["cache_economics"]["cache_ttl_seconds"] = 0
    assert validate_config_structure(config)
    tuning["cache_economics"] = {"remaining_turns": 3}
    assert validate_config_structure(config)


RECIPES_ROOT = Path(__file__).resolve().parents[3] / "recipes"


def _routing_recipes() -> list[str]:
    if not (RECIPES_ROOT / "routing").is_dir():
        return []
    return sorted(recipe_link.RecipeCatalog(RECIPES_ROOT).recipes)


@pytest.mark.parametrize("recipe", _routing_recipes())
def test_routing_recipes_match_generated_structure(recipe: str) -> None:
    catalog = recipe_link.RecipeCatalog(RECIPES_ROOT)
    config = recipe_link.resolve(recipe, catalog=catalog).config

    assert validate_config_structure(config) == []


# The Router loads these deploy configs in its maintained asset contract test.
@pytest.mark.parametrize(
    "relative_path",
    [
        "deploy/kubernetes/istio/config.yaml",
        "deploy/kubernetes/llmd-base/llmd+public-llm/config.yaml.local",
        "deploy/kubernetes/llmd-base/llmd+public-llm/config.yaml.openai",
        "deploy/kubernetes/observability/dashboard/config.yaml",
        "deploy/openshift/config-openshift.yaml",
    ],
)
def test_maintained_deploy_configs_match_generated_structure(
    relative_path: str,
) -> None:
    config_path = Path(__file__).resolve().parents[3] / relative_path
    with config_path.open(encoding="utf-8") as stream:
        config = safe_load_router_config(stream)

    assert validate_config_structure(config) == []


@pytest.mark.parametrize(
    "persistence",
    [
        None,
        {
            "timeout_seconds": 10,
            "concurrency": 2,
            "queue": 8,
            "shutdown_grace_seconds": 3,
        },
    ],
)
def test_memory_integration_config_matches_generated_structure(
    persistence: dict[str, int] | None,
) -> None:
    repository_root = Path(__file__).resolve().parents[3]
    config_path = repository_root / "e2e" / "config" / "config.memory-user.yaml"
    with config_path.open(encoding="utf-8") as stream:
        config = safe_load_router_config(stream)
    if persistence is not None:
        config["global"]["stores"]["memory"]["persistence"] = persistence

    assert validate_config_structure(config) == []


@pytest.mark.parametrize(("field", "maximum"), [("concurrency", 64), ("queue", 1024)])
@pytest.mark.parametrize(
    "boundary", ["negative", "zero", "one", "max", "above", "huge"]
)
def test_memory_persistence_resource_bounds_in_generated_schema(
    field: str,
    maximum: int,
    boundary: str,
) -> None:
    value = {
        "negative": -1,
        "zero": 0,
        "one": 1,
        "max": maximum,
        "above": maximum + 1,
        "huge": 2**63 - 1,
    }[boundary]
    config = {
        "version": "v0.5",
        "global": {"stores": {"memory": {"persistence": {field: value}}}},
    }
    errors = validate_config_structure(config)
    if 0 <= value <= maximum:
        assert errors == []
    else:
        assert errors
        assert any(field in error for error in errors)


@pytest.mark.parametrize("field", ["timeout_seconds", "shutdown_grace_seconds"])
def test_memory_persistence_schema_rejects_negative_durations(field: str) -> None:
    config = {
        "version": "v0.5",
        "global": {"stores": {"memory": {"persistence": {field: -1}}}},
    }
    errors = validate_config_structure(config)
    assert errors
    assert any(field in error for error in errors)


@pytest.mark.parametrize(
    ("document", "path"),
    [
        ({"listeners": [{"name": "http", "port": "${PORT}"}]}, "listeners.0.port"),
        (
            {"global": {"router": {"streamed_body": {"enabled": "${STREAMED}"}}}},
            "global.router.streamed_body.enabled",
        ),
    ],
)
def test_environment_reference_is_refused_in_a_number_or_boolean_field(
    document: dict, path: str
) -> None:
    # The Router expands a reference to text, which no number or boolean
    # field decodes, so the config never loads.
    errors = validate_config_structure({"version": "v0.5", **document})

    assert any(error.startswith(f"{path}: ") for error in errors), errors


@pytest.mark.parametrize(
    "plugin",
    [
        {"type": "request_params", "configuration": {"default_max_tokens": "${MAX}"}},
        {
            "type": "context",
            "configuration": {
                "enabled": True,
                "compress": {},
                "budget": {"max_tokens": "${MAX}", "reserve_output_tokens": "${OUT}"},
            },
        },
    ],
)
def test_environment_reference_is_accepted_in_a_number_or_auto_field(
    plugin: dict,
) -> None:
    # These fields also take text, "auto", so the Router loads a reference
    # that expands to it.
    model = {"name": "a", "backend_refs": [{"name": "a", "endpoint": "127.0.0.1:8000"}]}
    decision = {"name": "r", "priority": 1, "modelRefs": [{"model": "a"}]}
    config = parse_user_config_data(
        {
            "version": "v0.5",
            "providers": {"models": [model]},
            "recipes": [
                {"name": "default", "decisions": [{**decision, "plugins": [plugin]}]}
            ],
        },
        log_summary=False,
    )

    assert validate_user_config(config, log_summary=False) == []


def test_budgets_validate_and_refuse_what_cannot_be_enforced() -> None:
    budgets = {
        "currency": "USD",
        "unpriced": "refuse",
        "output_reserve_tokens": 4096,
        "run": {"limit": 2.5, "idle_timeout_seconds": 3600},
        "users": [
            {"name": "daily", "match": {"group": "eng"}, "limit": 10, "window": "day"}
        ],
    }
    config = {"version": "v0.5", "global": {"services": {"budgets": budgets}}}
    assert validate_config_structure(config) == []

    for bad, field in [
        ({"run": {"limit": 0}}, "global.services.budgets.run.limit"),
        (
            {"users": [{"name": "a", "limit": 1, "window": "fortnight"}]},
            "global.services.budgets.users.0.window",
        ),
        (
            {"users": [{"name": "a", "window": "day"}]},
            "global.services.budgets.users.0",
        ),
        ({"unpriced": "ignore"}, "global.services.budgets.unpriced"),
    ]:
        errors = validate_config_structure(
            {"version": "v0.5", "global": {"services": {"budgets": bad}}}
        )
        assert any(error.startswith(field) for error in errors), (bad, errors)


@pytest.mark.parametrize("strategy", ["routing_sampling", "success_constrained"])
def test_schema_takes_every_learning_strategy_the_router_runs(strategy: str) -> None:
    """The Router's validator takes both, and RSI's short loop writes
    success_constrained, so a schema-checked config takes both too."""
    definitions = schema_document()["$defs"]
    validator = Draft202012Validator(
        {"$ref": "#/$defs/RouterLearningAdaptationConfig", "$defs": definitions}
    )
    assert list(validator.iter_errors({"strategy": strategy})) == []


def test_schema_refuses_experience_share() -> None:
    """No Router starts with the key, because its loader never accepted it."""
    store = {"backend": "redis", "redis": {"address": "redis:6379"}}
    learning = {"state_store": {**store, "experience_share": True}}
    errors = validate_config_structure(
        {"version": "v0.5", "global": {"router": {"learning": learning}}}
    )
    assert len(errors) == 1 and "experience_share" in errors[0], errors
