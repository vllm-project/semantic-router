"""providers.models[].prompt_cache in the CLI's model, against the Router's schema."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

CLI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLI_ROOT))

from cli.models import Model  # noqa: E402

SCHEMA = (
    CLI_ROOT.parents[1]
    / "src/semantic-router/pkg/configschema/router-config-v0.5.schema.json"
)


def test_the_field_is_the_routers():
    definitions = json.loads(SCHEMA.read_text())["$defs"]
    properties = definitions["CanonicalProviderModel"]["properties"]
    assert properties["prompt_cache"] == {"$ref": "#/$defs/ModelPromptCache"}
    router = definitions["ModelPromptCache"]["properties"]
    cli = Model.model_fields["prompt_cache"].annotation.__args__[0].model_fields
    assert set(router) == set(cli) == {"automatic", "ttl", "keep_warm"}
    assert router["ttl"]["enum"] == ["5m", "1h"]
    warm = cli["keep_warm"].annotation.__args__[0].model_fields
    assert set(definitions["PromptCacheKeepWarm"]["properties"]) == set(warm)


@pytest.mark.parametrize(
    "prompt_cache",
    [{"automatic": True}, {"automatic": True, "ttl": "1h"}, {"ttl": "5m"}, {}],
)
def test_a_provider_model_sets_its_prompt_cache(prompt_cache):
    model = Model.model_validate(
        {"name": "claude", "api_format": "messages", "prompt_cache": prompt_cache}
    )
    assert model.prompt_cache.automatic == prompt_cache.get("automatic", False)
    assert model.prompt_cache.ttl == prompt_cache.get("ttl")


@pytest.mark.parametrize(
    "prompt_cache, field",
    [
        ({"automatic": True, "ttl": "10m"}, "ttl"),
        ({"automatic": True, "targets": ["tools"]}, "targets"),
        ({"keep_warm": {"enabled": True, "max_reads": 13}}, "max_reads"),
        ({"keep_warm": {"min_prompt_tokens": -1}}, "min_prompt_tokens"),
        ({"keep_warm": True}, "keep_warm"),
    ],
)
def test_an_invalid_prompt_cache_is_refused(prompt_cache, field):
    with pytest.raises(ValidationError, match=field):
        Model.model_validate({"name": "claude", "prompt_cache": prompt_cache})


def test_a_provider_model_keeps_its_prompts_warm():
    model = Model.model_validate(
        {"name": "claude", "prompt_cache": {"keep_warm": {"enabled": True}}}
    )
    assert model.prompt_cache.keep_warm.enabled
    assert model.prompt_cache.keep_warm.max_reads is None
    assert model.prompt_cache.keep_warm.min_prompt_tokens is None
