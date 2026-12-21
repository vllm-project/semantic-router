import importlib
import runpy
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

rl = importlib.import_module("cli.recipe_link")
main = importlib.import_module("cli.main").main
instance_paths = importlib.import_module("cli.instance_paths")

LINK = "https://recipes.vllm-sr.ai/r/software-engineering"

# A composer with recipes/tools/compose.py's compose(), which writes the choices
# it was given into the recipe's description, so a test can read them back, and
# its render(), which marks what it writes.
COMPOSE = textwrap.dedent(
    """\
    from dataclasses import dataclass
    from pathlib import Path

    import yaml


    @dataclass
    class Choice:
        style: str


    class Tree:
        def default_decision_model(self, recipe, platform=None):
            path = Path(__file__).parents[1] / "routing" / recipe / "recipe.yaml"
            default = yaml.safe_load(path.read_text())["decision_model"]["default"]
            return default["gpu" if platform in ("amd", "nvidia") else "cpu"]


    def default():
        return Tree()


    def render(config):
        return "# composed\\n" + yaml.safe_dump(config, sort_keys=False)


    def compose(recipe, style=None, decision_model=None, platform=None):
        Choice(style)
        if recipe == "broken":
            raise ValueError("cannot compose broken")
        return {
            "version": "v0.5",
            "listeners": [{"name": "http-8899", "address": "0.0.0.0", "port": 8899}],
            "providers": {
                "defaults": {"model": "general"},
                "models": [{
                    "name": "general",
                    "provider_model_id": "openai/gpt-6.2-sol",
                    "backend_refs": [{
                        "name": "openai",
                        "endpoint": "https://api.openai.com/v1",
                        "provider": "openai",
                        "auth": {"api_key_env": "OPENAI_API_KEY"},
                    }],
                }],
            },
            "recipes": [{
                "name": recipe,
                "decisions": [{
                    "name": "default-route",
                    "description": f"{style} {decision_model} {platform}",
                    "priority": 100,
                    "rules": {"operator": "AND", "conditions": []},
                    "modelRefs": [{"model": "general", "use_reasoning": False}],
                }],
            }],
        }
    """
)


def _write(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document))


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    """A recipes/ tree as recipes-core lays it out, with two recipes."""
    root = tmp_path / "recipes"
    for recipe, version in (("software-engineering", "1.2.0"), ("broken", "1.0.0")):
        _write(
            root / "routing" / recipe / "recipe.yaml",
            {
                "id": recipe,
                "version": version,
                "packs": {
                    "default": "open-weights",
                    "supported": ["open-weights", "closed-models"],
                },
                "decision_model": {
                    "default": {"cpu": "vllm-sr/d3-lite", "gpu": "vllm-sr/d3-turbo"},
                },
            },
        )
    _write(root / "packs" / "open-weights.yaml", {"id": "open-weights"})
    _write(
        root / "packs" / "closed-models.yaml",
        {
            "id": "closed-models",
            "title": "Closed Models",
            "previous_ids": ["frontier-api"],
        },
    )
    for slug in ("d3-turbo", "d3-lite", "d3-max"):
        _write(
            root / "decision-models" / "decision-3" / f"{slug}.yaml",
            {"meta": {"slug": slug}, "model": {"model_id": f"vllm-sr/{slug}"}},
        )
    _write(
        root / "taxonomy.yaml",
        {"hardware": {"mi300x": {"platform": "amd"}, "h100": {"platform": "nvidia"}}},
    )
    (root / "tools").mkdir()
    (root / "tools" / "compose.py").write_text(COMPOSE)
    found = rl.RecipeCatalog(root)
    monkeypatch.setattr(rl.RecipeCatalog, "find", classmethod(lambda cls: found))
    return found


def _choices(resolved):
    return resolved.config["recipes"][0]["decisions"][0]["description"]


def test_an_id_and_a_link_select_the_same():
    from_id = rl.parse("software-engineering?style=open-weights&hardware=mi300x")
    from_link = rl.parse(f"{LINK}?style=open-weights&hardware=mi300x")
    assert from_id.recipe == from_link.recipe == "software-engineering"
    assert (from_id.style, from_id.hardware) == ("open-weights", "mi300x")
    assert (from_link.style, from_link.hardware) == ("open-weights", "mi300x")
    assert from_link.link and not from_id.link


@pytest.mark.parametrize(
    "text",
    [
        f"{LINK}/",
        f"{LINK}?#setup",
        "http://localhost:3000/r/software-engineering",
        "https://deploy-preview-7--recipes.netlify.app/r/software-engineering",
        f"{LINK}?harness=codex&utm_source=x",
    ],
)
def test_only_the_path_and_query_count(text):
    selection = rl.parse(text)
    assert selection.recipe == "software-engineering"
    assert selection.style is None and selection.hardware is None


def test_the_site_writes_the_keys_in_one_order():
    selection = rl.parse(
        f"{LINK}?v=1.2.0&hardware=h100&decision_model=vllm-sr/d3-lite&style=open-weights"
    )
    assert selection.id == (
        "software-engineering?style=open-weights&decision_model=vllm-sr/d3-lite"
        "&hardware=h100&v=1.2.0"
    )
    assert selection.url == f"{LINK}?{selection.id.split('?')[1]}"


@pytest.mark.parametrize(
    "text, error",
    [
        ("", "no recipe given"),
        ("Software Engineering", "is not a recipe ID"),
        ("https://recipes.vllm-sr.ai/software-engineering", "is not a recipe link"),
        (f"{LINK}/closed-models", "is not a recipe link"),
        (f"{LINK}?style=a&style=b", "sets style twice"),
        (f"{LINK}?style=../x", "is not a style"),
        (f"{LINK}?v=latest", "is not a v"),
    ],
)
def test_what_is_not_an_id_or_a_link(text, error):
    with pytest.raises(rl.RecipeError, match=error):
        rl.parse(text)


@pytest.mark.parametrize(
    "text, retired",
    [
        ("mom-v1", "mom-v1 was the MoM built-in bundle"),
        ("mom-v1-lite", "vllm-sr/mom-v1-lite was a MoM built-in model"),
        ("vllm-sr/mom-v1-blend", "vllm-sr/mom-v1-blend was a MoM built-in model"),
    ],
)
def test_a_retired_mom_name_names_the_routing_recipes(text, retired):
    with pytest.raises(rl.RecipeError) as found:
        rl.parse(text)
    assert str(found.value).startswith(retired)
    assert "software-engineering" in str(found.value)


def test_a_key_this_vllm_sr_does_not_read_needs_an_upgrade():
    with pytest.raises(
        rl.RecipeTooNewError, match=r"sets replicas.*pip install -U vllm-sr"
    ):
        rl.parse(f"{LINK}?replicas=2")


def test_resolve_fills_in_the_recipes_defaults(catalog):
    resolved = rl.resolve("software-engineering")
    assert resolved.version == "1.2.0"
    assert (resolved.style, resolved.decision_model) == (
        "open-weights",
        "vllm-sr/d3-lite",
    )
    # no platform given: the CPU default, its device left to the Router, and
    # serve resolves its own platform
    assert resolved.platform is None
    assert _choices(resolved) == "open-weights vllm-sr/d3-lite None"
    assert resolved.id == (
        "software-engineering?style=open-weights&decision_model=d3-lite&v=1.2.0"
    )
    assert resolved.key_names() == ["OPENAI_API_KEY"]
    assert resolved.notes == []


def test_a_gpu_gets_the_recipes_gpu_default(catalog):
    resolved = rl.resolve(f"{LINK}?hardware=h100")
    assert resolved.platform == "cuda"
    assert _choices(resolved) == "open-weights vllm-sr/d3-turbo nvidia"


def test_any_decision_model_is_used_as_chosen_with_no_note(catalog):
    resolved = rl.resolve(f"{LINK}?decision_model=d3-max")
    assert resolved.decision_model == "vllm-sr/d3-max"
    assert resolved.notes == []


def test_a_renamed_styles_previous_id_resolves_to_it_with_a_note(catalog):
    for resolved in (
        rl.resolve(f"{LINK}?style=frontier-api"),
        rl.resolve(LINK, style="frontier-api"),
    ):
        assert resolved.style == "closed-models"
        assert resolved.notes == [
            "frontier-api is now closed-models (Closed Models); using closed-models."
        ]
        assert "style=closed-models" in resolved.selection.url
        assert _choices(resolved).startswith("closed-models ")


def test_the_links_choices_and_then_the_commands_own_win(catalog):
    resolved = rl.resolve(
        f"{LINK}?style=open-weights&decision_model=d3-lite&hardware=mi300x"
    )
    assert resolved.platform == "rocm"
    assert _choices(resolved) == "open-weights vllm-sr/d3-lite amd"
    resolved = rl.resolve(
        f"{LINK}?hardware=mi300x&style=open-weights",
        platform="cuda",
        style="closed-models",
        decision_model="vllm-sr/d3-turbo",
    )
    assert resolved.platform == "cuda"
    assert _choices(resolved) == "closed-models vllm-sr/d3-turbo nvidia"


def test_a_link_newer_than_this_vllm_sr_says_to_upgrade(catalog):
    with pytest.raises(rl.RecipeTooNewError) as found:
        rl.resolve(f"{LINK}?v=1.3.0")
    said = str(found.value)
    assert (
        "software-engineering 1.3.0 (from the link) is newer than this vllm-sr" in said
    )
    assert "which has 1.2.0" in said and "pip install -U vllm-sr" in said
    assert "--recipe software-engineering" in said


def test_an_older_link_starts_the_version_this_vllm_sr_has(catalog):
    resolved = rl.resolve(f"{LINK}?v=1.1.9")
    assert resolved.version == "1.2.0"
    assert "newer version than the link's 1.1.9" in resolved.notes[0]


@pytest.mark.parametrize(
    "text, what",
    [
        ("https://recipes.vllm-sr.ai/r/private-assistant", "recipe private-assistant"),
        (f"{LINK}?style=frontier-max", "style frontier-max"),
        (f"{LINK}?decision_model=d4-turbo", "decision model d4-turbo"),
        (f"{LINK}?hardware=mi455x", "hardware mi455x"),
    ],
)
def test_a_link_to_what_this_vllm_sr_lacks_says_to_upgrade(catalog, text, what):
    with pytest.raises(
        rl.RecipeTooNewError, match=f"has no {what}, which the link names"
    ):
        rl.resolve(text)


def test_a_typed_id_it_lacks_lists_what_it_has(catalog):
    with pytest.raises(rl.RecipeError) as found:
        rl.resolve("private-assistant")
    assert not isinstance(found.value, rl.RecipeTooNewError)
    assert "it has broken, software-engineering" in str(found.value)


def test_a_renamed_recipes_previous_id_resolves_to_it_with_a_note(catalog):
    _write(
        catalog.root / "routing" / "private-assistant" / "recipe.yaml",
        {
            "id": "private-assistant",
            "title": "Private Assistant",
            "previous_ids": ["hybrid-ai"],
            "version": "1.0.0",
            "packs": {"default": "open-weights", "supported": ["open-weights"]},
            "decision_model": {
                "default": {"cpu": "vllm-sr/d3-lite", "gpu": "vllm-sr/d3-turbo"},
            },
        },
    )
    renamed = rl.RecipeCatalog(catalog.root)
    for text in ("hybrid-ai", "https://recipes.vllm-sr.ai/r/hybrid-ai?v=1.0.0"):
        resolved = rl.resolve(text, catalog=renamed)
        assert resolved.recipe == "private-assistant"
        assert resolved.notes == [
            "hybrid-ai is now private-assistant (Private Assistant); using"
            " private-assistant."
        ]
        assert resolved.selection.url.startswith(
            "https://recipes.vllm-sr.ai/r/private-assistant?"
        )
        assert _choices(resolved) == "open-weights vllm-sr/d3-lite None"


def test_a_composer_failure_is_said(catalog):
    with pytest.raises(rl.RecipeError, match="composing broken failed: cannot compose"):
        rl.resolve("broken")


def test_export_writes_the_configuration_and_names_its_keys(catalog, tmp_path):
    out = tmp_path / "config.yaml"
    result = CliRunner().invoke(
        main,
        [
            "recipe",
            "export",
            f"{LINK}?style=open-weights&hardware=h100",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    # the composer's own writer, so the file matches the site's byte for byte
    assert out.read_text().startswith("# composed\n")
    config = yaml.safe_load(out.read_text())
    assert config["recipes"][0]["decisions"][0]["description"] == (
        "open-weights vllm-sr/d3-turbo nvidia"
    )
    assert "software-engineering 1.2.0: style open-weights" in result.output
    assert "read their keys from OPENAI_API_KEY" in result.output
    # an existing file is never replaced without --force
    again = CliRunner().invoke(
        main, ["recipe", "export", "software-engineering", "-o", str(out)]
    )
    assert again.exit_code != 0 and "already exists" in again.output
    forced = CliRunner().invoke(
        main, ["recipe", "export", "software-engineering", "-o", str(out), "--force"]
    )
    assert forced.exit_code == 0, forced.output


def test_export_to_standard_output_keeps_it_yaml_only(catalog):
    result = CliRunner().invoke(
        main, ["recipe", "export", "software-engineering", "-o", "-"]
    )
    assert result.exit_code == 0, result.stderr
    assert yaml.safe_load(result.stdout)["version"] == "v0.5"
    assert "Wrote" not in result.stderr


REPOSITORY_RECIPES = rl.RecipeCatalog.REPOSITORY
STAGER = PROJECT_ROOT.parents[1] / "tools" / "release" / "stage_recipe_assets.py"
needs_repository = pytest.mark.skipif(
    REPOSITORY_RECIPES is None
    or not (REPOSITORY_RECIPES / "tools" / "compose.py").is_file(),
    reason="needs the repository's recipes/",
)


def test_a_cli_installed_outside_a_repository_looks_for_no_repository_recipes():
    assert rl.in_repository(Path("/app/cli/recipe_link.py"), "recipes") is None
    module = Path("/r/src/vllm-sr/cli/recipe_link.py")
    assert rl.in_repository(module, "recipes") == Path("/r/recipes")


@needs_repository
@pytest.mark.skipif(not STAGER.is_file(), reason="needs tools/release")
def test_a_built_cli_composes_from_the_recipes_it_carries(tmp_path):
    stage = runpy.run_path(str(STAGER))["stage"]
    assert stage(destination=tmp_path) == 0
    assert stage(destination=tmp_path, check=True) == 0
    staged = rl.resolve(
        "software-engineering", catalog=rl.RecipeCatalog(tmp_path / "recipes")
    )
    source = rl.resolve(
        "software-engineering", catalog=rl.RecipeCatalog(REPOSITORY_RECIPES)
    )
    assert staged.config == source.config and staged.config["recipes"]
    (tmp_path / "recipes" / "taxonomy.yaml").write_text("{}\n")
    assert stage(destination=tmp_path, check=True) == 1


@needs_repository
def test_export_of_a_real_recipe_has_no_yaml_anchors():
    result = CliRunner().invoke(
        main, ["recipe", "export", "software-engineering", "-o", "-"]
    )
    assert result.exit_code == 0, result.stderr
    assert "&id" not in result.stdout and "*id" not in result.stdout
    assert yaml.safe_load(result.stdout)["recipes"]


@needs_repository
def test_a_link_with_style_frontier_api_reaches_closed_models():
    resolved = rl.resolve(
        "https://recipes.vllm-sr.ai/r/software-engineering?style=frontier-api",
        catalog=rl.RecipeCatalog(REPOSITORY_RECIPES),
        compose=False,
    )
    assert resolved.style == "closed-models"
    assert resolved.notes == [
        "frontier-api is now closed-models (Closed Models); using closed-models."
    ]


@needs_repository
def test_a_link_to_hybrid_ai_still_reaches_private_assistant():
    result = CliRunner().invoke(
        main,
        ["recipe", "export", "https://recipes.vllm-sr.ai/r/hybrid-ai", "-o", "-"],
    )
    assert result.exit_code == 0, result.stderr
    assert (
        "hybrid-ai is now private-assistant (Private Assistant); using"
        " private-assistant." in result.stderr
    )
    assert yaml.safe_load(result.stdout)["recipes"][0]["name"] == "private-assistant"


def test_export_says_an_upgrade_is_needed(catalog, tmp_path):
    result = CliRunner().invoke(
        main, ["recipe", "export", f"{LINK}?v=2.0.0", "-o", str(tmp_path / "c.yaml")]
    )
    assert result.exit_code != 0
    assert "pip install -U vllm-sr" in result.output
    assert not (tmp_path / "c.yaml").exists()


def test_a_recipe_gets_a_workspace_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    found = instance_paths.recipe_workspace_directory("software-engineering")
    assert found == tmp_path / "vllm-sr" / "recipes" / "software-engineering"
    assert found.is_dir() and (found.stat().st_mode & 0o777) == 0o700
