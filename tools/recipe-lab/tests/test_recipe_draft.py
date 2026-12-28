"""The no-dataset draft binds a routing recipe's model groups to the user's models."""

import json
import sys

import pytest
import yaml
from recipe_lab.authoring import recipe_draft

RECIPE = "software-engineering"
STRONG, FAST, PUBLIC = "actual/confident", "actual/quick", "router/ours"
BINDS = (
    f"free-tier={FAST}",
    f"free={FAST}",
    f"fast={FAST}",
    f"general={FAST},{STRONG}",
    f"strong={STRONG}",
    f"max={STRONG}",
    f"vision={STRONG}",
)


def providers():
    def card(name, port, *, vision):
        return {
            "name": name,
            "provider_model_id": name,
            "api_format": "openai",
            "capabilities": ["chat", "text", "streaming", "tools"]
            + (["vision"] if vision else []),
            "modalities": {
                "input": ["text", "image"] if vision else ["text"],
                "output": ["text"],
            },
            "context_window_size": 262144,
            "max_output_tokens": 8192,
            "backend_refs": [
                {
                    "name": f"local-{port}",
                    "provider": "vllm",
                    "endpoint": f"localhost:{port}",
                    "protocol": "http",
                    "weight": 1,
                }
            ],
        }

    return {
        "version": "v0.5",
        "listeners": [{"name": "http", "address": "127.0.0.1", "port": 8899}],
        "providers": {
            "defaults": {"model": FAST},
            "models": [card(STRONG, 8001, vision=True), card(FAST, 8002, vision=False)],
        },
    }


def _template():
    return recipe_draft.template_info(recipe=RECIPE)


def test_binds_parse_in_order_and_refuse_repeats():
    assert recipe_draft.parse_binds(["fast=a,b", "vision=c"]) == {
        "fast": ["a", "b"],
        "vision": ["c"],
    }
    for bad in (["fast"], ["=a"], ["fast="], ["fast=a", "fast=b"]):
        with pytest.raises(ValueError):
            recipe_draft.parse_binds(bad)


def test_every_group_is_bound_to_a_model_that_can_serve_it():
    template = _template()
    bindings = recipe_draft.parse_binds(BINDS)
    recipe_draft.validate_cards(providers(), template, bindings)

    missing = {k: v for k, v in bindings.items() if k != "vision"}
    with pytest.raises(
        ValueError, match="bind every group of software-engineering: vision"
    ):
        recipe_draft.validate_cards(providers(), template, missing)
    with pytest.raises(ValueError, match="has no group lanes"):
        recipe_draft.validate_cards(
            providers(), template, {**bindings, "lanes": [FAST]}
        )
    with pytest.raises(ValueError, match="vision needs vision"):
        recipe_draft.validate_cards(
            providers(), template, {**bindings, "vision": [FAST]}
        )
    small = providers()
    small["providers"]["models"][1]["context_window_size"] = 32768
    with pytest.raises(ValueError, match="needs a context window of at least 131072"):
        recipe_draft.validate_cards(small, template, bindings)
    with pytest.raises(ValueError, match=r"not a providers\.models entry"):
        recipe_draft.validate_cards(
            providers(), template, {**bindings, "max": ["absent"]}
        )
    with pytest.raises(ValueError, match=r"v0\.5 provider configuration"):
        recipe_draft.validate_cards(
            {**providers(), "version": "v0.4"}, template, bindings
        )


def _generate(tmp_path, monkeypatch, capsys, out):
    providers_path = tmp_path / "providers.yaml"
    providers_path.write_text(yaml.safe_dump(providers()), encoding="utf-8")
    calls = []

    def native(argv):
        calls.append([str(arg) for arg in argv])
        if "-validate-config" in calls[-1]:
            return '{"valid":true,"warnings":[]}'
        if "--version" in calls[-1]:
            return "fixture"
        assert "validate" in calls[-1]
        return ""

    monkeypatch.setattr(recipe_draft, "_run", native)
    argv = [
        "--providers",
        str(providers_path),
        "--recipe",
        RECIPE,
        *[item for bind in BINDS for item in ("--bind", bind)],
        "--public-model",
        PUBLIC,
        "--out",
        str(out),
        "--vllm-sr",
        sys.executable,
        "--router",
        sys.executable,
    ]
    recipe_draft.main(argv)
    return json.loads(capsys.readouterr().out), calls


def test_draft_writes_a_validated_package(tmp_path, monkeypatch, capsys):
    out = tmp_path / "package"
    result, calls = _generate(tmp_path, monkeypatch, capsys, out)

    assert result["status"] == "statically_validated"
    assert sorted(path.name for path in out.iterdir()) == [
        "bindings.yaml",
        "config.yaml",
        "manifest.json",
        "report.md",
    ]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == recipe_draft.DRAFT_SCHEMA
    assert manifest["template"]["recipe"] == RECIPE
    assert manifest["bindings"]["general"] == [FAST, STRONG]
    assert manifest["sha256"]["config.yaml"] == recipe_draft._hash(out / "config.yaml")
    config = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))
    assert config["listeners"] == providers()["listeners"]
    served = {model["name"]: model for model in config["providers"]["models"]}
    assert (
        served[STRONG]["backend_refs"]
        == providers()["providers"]["models"][0]["backend_refs"]
    )
    (entrypoint,) = [e for e in config["entrypoints"] if e["recipe"] == RECIPE]
    assert PUBLIC in entrypoint["model_names"]
    (recipe,) = config["recipes"]
    pictures = next(d for d in recipe["decisions"] if d["name"] == "pictures")
    assert [ref["model"] for ref in pictures["modelRefs"]] == [STRONG]
    assert any("-validate-config" in call for call in calls)
    assert any(call[1:3] == ["config", "validate"] for call in calls)

    with pytest.raises(SystemExit) as refused:
        _generate(tmp_path, monkeypatch, capsys, out)
    assert refused.value.code == 2
    assert "refusing to replace existing output" in capsys.readouterr().err
