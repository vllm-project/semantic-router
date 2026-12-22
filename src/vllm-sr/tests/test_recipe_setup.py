"""`vllm-sr serve --recipe`: placeholders, the setup marker, the Dashboard's
describe and compose, and the serve command's handoff."""

import io
import json
from types import SimpleNamespace

import pytest
import yaml
from cli import recipe_setup_json
from cli.commands import runtime, runtime_recipe
from cli.main import main
from cli.recipe_setup import (
    RecipeSetup,
    RecipeSource,
    _styles,
    bind_running_config,
    clear_marker,
    has_bound_model,
    marker_file,
    placeholder_config,
    read_marker,
    write_marker,
)
from click.testing import CliRunner

RECIPE = "software-engineering"


@pytest.fixture(scope="module")
def source():
    return RecipeSource()


@pytest.fixture(scope="module")
def setup(source):
    return source.resolve(RECIPE, platform="cpu")


def test_the_marker_sits_beside_the_runtime_config_and_round_trips(tmp_path):
    runtime_config = tmp_path / "runtime-config.yaml"
    assert marker_file(runtime_config) == tmp_path / "runtime-config.recipe-setup.json"
    assert read_marker(runtime_config) is None
    selection = RecipeSetup(
        recipe=RECIPE,
        title="Software Engineering",
        version="1.0.0",
        style="frontier-api",
        decision_model="vllm-sr/d3-turbo",
        decisions=21,
    )
    write_marker(runtime_config, selection)
    assert read_marker(runtime_config) == selection
    stored = json.loads(marker_file(runtime_config).read_text())
    assert "platform" not in stored, "empty choices stay out of the marker"
    clear_marker(runtime_config)
    clear_marker(runtime_config)
    assert read_marker(runtime_config) is None


def test_a_placeholder_keeps_the_name_and_card_facts_and_drops_the_transport():
    config = {
        "providers": {
            "models": [
                {
                    "name": "anthropic/claude-sonnet-5.5",
                    "catalog": "anthropic/claude-sonnet-5.5",
                    "api_format": "messages",
                    "backend_refs": [
                        {
                            "name": "anthropic",
                            "provider": "anthropic",
                            "auth": {"api_key_env": "ANTHROPIC_API_KEY"},
                        }
                    ],
                },
                {"name": "facts-only", "context_window_size": 8192},
            ]
        }
    }
    cards = {
        "anthropic/claude-sonnet-5.5": {
            "display_name": "Claude Sonnet 5.5",
            "capabilities": ["chat", "tools"],
            "limits": {"context_window_size": 1000000, "max_output_tokens": 128000},
        }
    }
    placeholders = placeholder_config(config, cards)
    first = placeholders["providers"]["models"][0]
    assert first == {
        "name": "anthropic/claude-sonnet-5.5",
        "display_name": "Claude Sonnet 5.5",
        "context_window_size": 1000000,
        "max_output_tokens": 128000,
        "capabilities": ["chat", "tools"],
    }
    assert placeholders["providers"]["models"][1] == {
        "name": "facts-only",
        "context_window_size": 8192,
    }
    assert has_bound_model(config) and not has_bound_model(placeholders)
    assert config["providers"]["models"][0][
        "backend_refs"
    ], "the source config is left as it was"


def test_a_recipe_resolves_offline_with_no_credential(setup, source):
    assert setup.recipe == RECIPE and setup.style
    assert setup.decision_model == source.tree.default_decision_model(RECIPE, "cpu")
    assert setup.platform == "cpu" and setup.decisions > 0
    config = source.placeholders(setup)
    assert not has_bound_model(config)
    rendered = source.render(config)
    assert "api_key" not in rendered, "a placeholder config names no key"


def test_a_renamed_recipes_link_reaches_it_and_says_so(
    source, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(
        runtime_recipe, "recipe_workspace_directory", lambda recipe: tmp_path / recipe
    )
    setup, _ = runtime_recipe.prepare_recipe(
        "https://recipes.vllm-sr.ai/r/hybrid-ai",
        platform="cpu",
        decision_model=None,
        source=source,
    )
    assert setup.recipe == "private-assistant"
    assert setup.link.startswith("https://recipes.vllm-sr.ai/r/private-assistant")
    assert (
        "hybrid-ai is now private-assistant (Private Assistant); using"
        " private-assistant." in capsys.readouterr().err
    )
    assert "notes" not in setup.to_dict(), "the marker keeps no notes"


def test_the_setup_document_names_every_step_by_a_group_it_lists(setup, source):
    document = source.document(setup)
    assert document["schema"] == "vllm-sr/recipe-setup/v1"
    groups = {group["id"]: group for group in document["groups"]}
    assert groups, "the recipe has levels to bind"
    for decision in document["decisions"]:
        assert decision["kind"] in ("fresh", "moves", "pool", "blocks")
        if decision["kind"] == "blocks":
            continue
        assert decision["steps"]
        for step in decision["steps"]:
            group = groups[step["group"]]
            for slot in step["slots"]:
                name, _, index = slot.partition(".")
                assert name == step["group"] and int(index or 0) < len(
                    group["positions"]
                )
    first = next(
        position
        for group in document["groups"]
        for position in group["positions"]
        if position
    )
    assert first["model"] and first.get(
        "facts"
    ), "a recommendation carries its card's facts"
    assert document["recipe"]["model_names"][1] == "vllm-sr/auto"


def test_the_recipes_default_style_comes_first_whatever_the_datas_order():
    ids = ("closed-models", "open-weights", "hybrid-ai")
    tree = SimpleNamespace(
        styles={style: {"id": style, "title": style} for style in ids}
    )
    recipe = {"packs": {"default": "open-weights", "supported": list(ids)}}
    assert [style["id"] for style in _styles(tree, recipe)] == [
        "open-weights",
        "closed-models",
        "hybrid-ai",
    ]


def test_switching_the_style_changes_the_recommendations(setup, source):
    styles = [style["id"] for style in source.document(setup)["styles"]]
    other = next(style for style in styles if style != setup.style)

    def recommended(style):
        groups = source.document(setup, style)["groups"]
        return [p.get("model") for g in groups for p in g["positions"]]

    assert recommended(setup.style) != recommended(other)


def bound_groups(document, *, skip=()):
    groups = {}
    for group in document["groups"]:
        if group["id"] in skip:
            groups[group["id"]] = []
            continue
        groups[group["id"]] = [
            {
                "name": f"lab/{group['id']}-{index}",
                "provider_model_id": f"{group['id']}-{index}",
                "api_format": "chat_completions",
                "provider": "openai-compatible",
                "base_url": "http://host.docker.internal:8000/v1",
                "api_key_file": "/state/provider-keys/key-1",
                "facts": {
                    "context_window_size": 131072,
                    "capabilities": ["chat", "tools", "vision"],
                },
            }
            for index, _ in enumerate(group["positions"])
        ]
    return groups


def test_composing_with_live_models_reaches_them_through_their_connection(
    setup, source
):
    document = source.document(setup)
    config = source.compose(setup, setup.style, bound_groups(document))
    models = config["providers"]["models"]
    assert models and all(
        model["backend_refs"][0]["auth"]
        == {"api_key_file": "/state/provider-keys/key-1"}
        for model in models
    )
    assert all(
        "catalog" not in model for model in models
    ), "a model the catalog doesn't know names no card"
    names = {model["name"] for model in models}
    for decision in config["recipes"][0]["decisions"]:
        for ref in decision.get("modelRefs") or []:
            assert ref["model"] in names
    assert config["providers"]["defaults"]["model"] in names


def test_a_source_model_named_vllm_sr_auto_leaves_that_name_out_of_the_entrypoint(
    setup, source
):
    """A gateway that serves its own vllm-sr/auto, bound to every level: the
    model is named by its source and reached as vllm-sr/auto, and the recipe is
    published under its own name only, since the Router refuses an entrypoint
    name that is a model's provider_model_id."""
    document = source.document(setup)
    groups = bound_groups(document)
    for models in groups.values():
        for model in models:
            model.update(name="gateway/vllm-sr/auto", provider_model_id="vllm-sr/auto")
    config = source.compose(setup, setup.style, groups)
    models = config["providers"]["models"]
    assert [model["name"] for model in models] == ["gateway/vllm-sr/auto"]
    assert models[0]["provider_model_id"] == "vllm-sr/auto"
    entrypoint = config["entrypoints"][0]
    assert entrypoint["model_names"] == [document["recipe"]["entrypoint"]]
    taken = {models[0]["name"], models[0]["provider_model_id"]}
    assert not taken & set(entrypoint["model_names"])
    # One model at one reasoning setting is a ladder of one rung, which nothing
    # can move along: the decisions that move keep their model.
    decisions = config["recipes"][0]["decisions"]
    moving = [d for d in decisions if (d.get("retention") or {}).get("move")]
    assert moving and all(d["retention"]["move"] == "keep" for d in moving)


def test_a_ladder_of_two_rungs_still_moves(setup, source):
    document = source.document(setup)
    config = source.compose(setup, setup.style, bound_groups(document))
    moves = [
        (d["name"], d["retention"]["move"], {r.get("rung", 0) for r in d["modelRefs"]})
        for d in config["recipes"][0]["decisions"]
        if (d.get("retention") or {}).get("move") in ("up", "down", "next_model")
    ]
    assert moves, "a model per level keeps the recipe's moves"
    assert all(len(rungs) >= 2 for _, _, rungs in moves)


def test_an_entrypoint_left_with_no_name_is_refused(setup, source):
    document = source.document(setup)
    groups = bound_groups(document)
    for index, models in enumerate(groups.values()):
        for model in models:
            model["provider_model_id"] = document["recipe"]["model_names"][index % 2]
    with pytest.raises(ValueError, match="is also the name of a model"):
        source.compose(setup, setup.style, groups)


def test_a_level_with_no_live_model_has_its_ladder_steps_skipped(setup, source):
    document = source.document(setup)
    top = [group["id"] for group in document["groups"] if group["kind"] == "level"][-1]
    users = [
        d
        for d in document["decisions"]
        if d["kind"] == "fresh" and any(s["group"] == top for s in d["steps"])
    ]
    if users:
        with pytest.raises(ValueError, match="has no live model"):
            source.compose(setup, setup.style, bound_groups(document, skip=(top,)))
        return
    config = source.compose(setup, setup.style, bound_groups(document, skip=(top,)))
    assert not any(
        model["name"].startswith(f"lab/{top}-")
        for model in config["providers"]["models"]
    )


def test_binding_keeps_the_running_listeners_and_decision_model():
    running = {
        "version": "v0.5",
        "listeners": [{"name": "http", "port": 28899}],
        "providers": {"models": [{"name": "placeholder"}]},
        "recipes": [{"name": "old"}],
        "entrypoints": [{"model_names": ["vllm-sr/x"], "recipe": "old"}],
        "global": {"model_catalog": {"deployments": {"primary": {"device": "rocm:0"}}}},
    }
    composed = {
        "version": "v0.5",
        "listeners": [{"name": "http", "port": 8899}],
        "providers": {
            "models": [{"name": "live", "backend_refs": [{"provider": "vllm"}]}]
        },
        "recipes": [{"name": "new"}],
        "entrypoints": [{"model_names": ["vllm-sr/x"], "recipe": "new"}],
        "global": {"model_catalog": {"deployments": {"primary": {"device": "cpu"}}}},
    }
    bound = bind_running_config(running, composed)
    assert bound["listeners"] == running["listeners"]
    assert bound["global"] == running["global"]
    assert (
        bound["providers"] == composed["providers"]
        and bound["recipes"] == composed["recipes"]
    )
    assert (
        running["providers"]["models"][0]["name"] == "placeholder"
    ), "the running config is left as it was"


def run_module(operation, request, monkeypatch, capsys, source):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request)))
    code = recipe_setup_json.main([operation], source=source)
    return code, capsys.readouterr().out


def test_the_dashboard_module_describes_and_composes(
    setup, source, monkeypatch, capsys
):
    code, output = run_module(
        "describe", {"selection": setup.to_dict()}, monkeypatch, capsys, source
    )
    assert code == 0
    document = json.loads(output)
    code, output = run_module(
        "compose",
        {
            "selection": setup.to_dict(),
            "style": setup.style,
            "groups": bound_groups(document),
        },
        monkeypatch,
        capsys,
        source,
    )
    assert code == 0 and has_bound_model(yaml.safe_load(output))


def test_the_dashboard_module_lists_the_setup_documents_harnesses_without_a_recipe(
    setup, source, monkeypatch, capsys
):
    code, output = run_module("harnesses", {}, monkeypatch, capsys, source)
    assert code == 0
    listed = json.loads(output)["harnesses"]
    assert listed == source.document(setup)["harnesses"]
    # every harness file in Preview or Supported; one below Preview stays off
    files = sorted(
        path.stem
        for path in (source.tree.root / "harnesses").glob("*.yaml")
        if source.tree.support_level(path.stem) is not None
    )
    assert sorted(harness["id"] for harness in listed) == files
    order = source.tree.taxonomy["router_harnesses"]
    assert [harness["router_id"] for harness in listed] == [
        router_id
        for router_id in order
        if router_id in {harness["router_id"] for harness in listed}
    ]
    assert {harness["id"] for harness in listed if harness["level"] == "supported"} >= {
        "claude-code",
        "codex",
        "opencode",
        "openclaw",
        "antigravity",
        "deepseek-harness",
        "pi",
    }
    for harness in listed:
        assert harness["command"].startswith(f"vllm-sr connect {harness['id']} ")
        assert harness["note"] and harness["docs"].startswith("https://")


def test_the_dashboard_module_refuses_with_a_reason(source, monkeypatch, capsys):
    code, output = run_module(
        "describe",
        {"selection": {"recipe": "no-such-recipe", "style": "frontier-api"}},
        monkeypatch,
        capsys,
        source,
    )
    assert code == recipe_setup_json.REJECTED_EXIT_CODE and "no-such-recipe" in output


@pytest.mark.parametrize(
    "args,message",
    [
        (["--target", "kubernetes"], "recipe export"),
        (["--engine"], "remove --engine"),
        (["--config", "mine.yaml"], "remove --config"),
        (["--minimal"], "remove --minimal"),
    ],
)
def test_serve_recipe_refuses_what_it_cannot_set_up(monkeypatch, args, message):
    monkeypatch.setattr(
        runtime, "_execute_serve", lambda *a, **kw: pytest.fail("nothing may start")
    )
    result = CliRunner().invoke(main, ["serve", "--recipe", RECIPE, *args])
    assert result.exit_code != 0 and message in result.output


def test_serve_recipe_starts_the_recipe_with_no_credential_and_marks_its_setup(
    monkeypatch, tmp_path
):
    workspace = tmp_path / "recipes" / RECIPE
    monkeypatch.setattr(
        runtime_recipe, "recipe_workspace_directory", lambda recipe: workspace
    )
    calls = []

    def fake_execute(config, *args, **kwargs):
        runtime_config = tmp_path / ".vllm-sr" / "runtime-config.yaml"
        runtime_config.parent.mkdir(parents=True, exist_ok=True)
        runtime_config.write_bytes((workspace / "config.yaml").read_bytes())
        kwargs["on_prepared"](runtime_config)
        calls.append((config, args, kwargs, runtime_config))
        return runtime_config

    finished = []
    monkeypatch.setattr(runtime, "_execute_serve", fake_execute)
    monkeypatch.setattr(
        runtime,
        "finish_recipe_serve",
        lambda setup, path, layout, dashboard_running: finished.append((setup, path)),
    )
    result = CliRunner().invoke(
        main,
        ["serve", "--recipe", f"https://recipes.vllm-sr.ai/r/{RECIPE}?hardware=cpu"],
    )
    assert result.exit_code == 0, result.output
    config, args, kwargs, runtime_config = calls[0]
    assert config == str(workspace / "config.yaml")
    assert (
        kwargs["model_options"] is None and args[9] == "cpu"
    ), "the link's hardware picks the platform"
    marker = read_marker(runtime_config)
    assert (
        marker is not None
        and marker.recipe == RECIPE
        and marker.link.startswith("https://recipes.vllm-sr.ai/r/")
    )
    assert not has_bound_model(yaml.safe_load(runtime_config.read_text()))
    assert finished and finished[0][1] == runtime_config


def test_an_activated_recipe_serves_without_a_setup(tmp_path):
    runtime_config = tmp_path / "runtime-config.yaml"
    runtime_config.write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "models": [
                        {
                            "name": "m",
                            "backend_refs": [
                                {
                                    "name": "primary",
                                    "provider": "vllm",
                                    "endpoint": "http://host.docker.internal:8000",
                                }
                            ],
                        }
                    ]
                }
            }
        )
    )
    selection = RecipeSetup(
        recipe=RECIPE, title="t", version="1", style="s", decision_model="d"
    )
    write_marker(runtime_config, selection)
    runtime_recipe.recipe_marker_hook(selection)(runtime_config)
    assert read_marker(runtime_config) is None


def test_waiting_ends_when_the_dashboard_activates(tmp_path):
    runtime_config = tmp_path / "runtime-config.yaml"
    write_marker(
        runtime_config,
        RecipeSetup(
            recipe=RECIPE, title="t", version="1", style="s", decision_model="d"
        ),
    )
    checks = []

    def dashboard_running():
        checks.append(True)
        clear_marker(runtime_config)
        return True

    assert runtime_recipe.wait_for_recipe_activation(
        runtime_config, dashboard_running=dashboard_running, interval=0
    )
    assert checks


def test_activation_says_how_each_harness_connects(setup, source, capsys):
    layout = SimpleNamespace(port_offset=0, dashboard_url="http://localhost:8700")
    runtime_recipe.log_recipe_activated(setup, layout, 8899, source)
    out = capsys.readouterr().out
    assert "http://localhost:8899/v1" in out
    harnesses = source.document(setup)["harnesses"]
    assert harnesses and all(harness["command"] in out for harness in harnesses)
    assert "(or vllm-sr/auto)" in out

    entrypoint = source.document(setup)["recipe"]["entrypoint"]
    runtime_recipe.log_recipe_activated(
        setup, layout, 8899, source, published=[entrypoint]
    )
    out = capsys.readouterr().out
    assert (
        entrypoint in out and "vllm-sr/auto" not in out
    ), "a recipe published without vllm-sr/auto doesn't offer it"


def test_waiting_fails_when_the_dashboard_exits(tmp_path):
    runtime_config = tmp_path / "runtime-config.yaml"
    write_marker(
        runtime_config,
        RecipeSetup(
            recipe=RECIPE, title="t", version="1", style="s", decision_model="d"
        ),
    )
    with pytest.raises(RuntimeError, match="Dashboard exited"):
        runtime_recipe.wait_for_recipe_activation(
            runtime_config, dashboard_running=lambda: False, interval=0
        )
