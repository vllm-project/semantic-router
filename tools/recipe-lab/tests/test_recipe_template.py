"""A routing recipe as the cold start's template: its lanes, its model groups and
their composition by the recipes' composer."""

import pytest
from recipe_lab.authoring import recipe_template as rt
from recipe_lab.core.contract import ContractError
from test_recipe_draft import FAST, PUBLIC, STRONG, providers

RECIPE = "software-engineering"
BINDINGS = {
    "free-tier": [FAST],
    "free": [FAST],
    "fast": [FAST],
    "general": [FAST, STRONG],
    "strong": [STRONG],
    "max": [STRONG],
    "vision": [STRONG],
}


@pytest.fixture(scope="module")
def template():
    return rt.template_info(recipe=RECIPE)


def test_lanes_are_decisions_and_groups_are_levels_and_pools(template):
    assert template["style"] == "open-weights"
    assert template["sha256"].startswith("sha256:")
    assert template["lanes"]["plan"]["groups"] == ["strong"]
    assert template["lanes"]["pictures"]["groups"] == ["vision"]
    assert set(template["lanes"]["escalate"]["groups"]) >= {"fast", "strong", "max"}
    assert template["groups"]["vision"]["kind"] == "pool"
    assert template["groups"]["vision"]["requirement"]["capabilities"] == ("vision",)
    assert template["groups"]["strong"]["kind"] == "level"
    assert template["groups"]["strong"]["requirement"] == {
        "capabilities": ("tools",),
        "min_context_window": 131072,
    }
    assert template["groups"]["free"]["requirement"]["capabilities"] == ()
    assert template["groups"]["fast"]["positions"] == 2
    assert "plan" in template["groups"]["strong"]["lanes"]


def test_unknown_recipe_or_style_is_a_contract_error():
    with pytest.raises(ContractError, match="template 'no-such-recipe'"):
        rt.template_info(recipe="no-such-recipe")
    with pytest.raises(ContractError, match="template 'software-engineering'"):
        rt.template_info(recipe=RECIPE, style="no-such-style")


def test_compose_takes_routing_from_the_composer_and_transport_from_the_user(template):
    models = providers()["providers"]["models"]
    config = rt.compose_bound(template, BINDINGS, models)
    served = {model["name"]: model for model in config["providers"]["models"]}
    assert set(served) == {FAST, STRONG}
    assert served[FAST]["backend_refs"] == models[1]["backend_refs"]
    assert "catalog" not in served[FAST]
    (recipe,) = config["recipes"]
    plan = next(d for d in recipe["decisions"] if d["name"] == "plan")
    assert plan["modelRefs"][0]["model"] == STRONG

    with pytest.raises(ContractError, match="no group lanes"):
        rt.compose_bound(template, {**BINDINGS, "lanes": [FAST]}, models)
    with pytest.raises(ContractError, match="not in the provider config: absent"):
        rt.compose_bound(template, {**BINDINGS, "max": ["absent"]}, models)
    unbound = {k: v for k, v in BINDINGS.items() if k != "vision"}
    with pytest.raises(ContractError, match="has no pool 'vision'"):
        rt.compose_bound(template, unbound, models)


def test_the_provider_config_serves_the_composed_recipe(template):
    source = providers()
    source["global"] = {"stores": {"response_cache": {"backend_type": "memory"}}}
    composed = rt.compose_bound(template, BINDINGS, source["providers"]["models"])
    candidate = rt.into_provider_config(source, composed, PUBLIC)
    assert candidate["listeners"] == source["listeners"]
    assert candidate["global"]["stores"] == source["global"]["stores"]
    assert candidate["recipes"] == composed["recipes"]
    (entrypoint,) = [e for e in candidate["entrypoints"] if e["recipe"] == RECIPE]
    assert PUBLIC in entrypoint["model_names"]
    decision_model = composed["global"]["model_catalog"]["system"]["decision_model"]
    assert (
        candidate["global"]["model_catalog"]["system"]["decision_model"]
        == decision_model
    )
    served = {model["name"]: model for model in candidate["providers"]["models"]}
    assert (
        served[STRONG]["backend_refs"]
        == source["providers"]["models"][0]["backend_refs"]
    )
    assert served[STRONG]["reliability"] == {"total_timeout": "0s"}


def test_a_recipes_root_without_the_composer_is_refused(tmp_path):
    with pytest.raises(ContractError, match="no recipes composer"):
        rt.recipes_root(tmp_path)


def test_provider_deployments_replace_individual_entries_as_in_the_router(template):
    source = providers()
    endpoint = {
        "provider": "model_runtime",
        "endpoint": "unix:///run/decision.sock",
        "model": "served",
    }
    source["global"] = {"model_catalog": {"deployments": {"primary": dict(endpoint)}}}
    composed = rt.compose_bound(template, BINDINGS, source["providers"]["models"])
    catalog = composed["global"]["model_catalog"]
    catalog["deployments"] = {
        "primary": {"device": "cpu"},
        "secondary": {"device": "cuda"},
    }
    actual = rt.into_provider_config(source, composed, PUBLIC)["global"][
        "model_catalog"
    ]
    assert actual["deployments"] == {
        "primary": endpoint,
        "secondary": {"device": "cuda"},
    }
    assert actual["system"] == catalog["system"]
    assert source["global"]["model_catalog"]["deployments"] == {"primary": endpoint}
