"""Unit tests for weighted Entrypoint targets in vllm-sr Pydantic models and validator."""

from __future__ import annotations

import pytest
from cli.config_recipe_scopes import _keep_default_entrypoint
from cli.harness_router_check import (
    _reachable_decisions,
    entrypoint_executors,
    recipe_known_limits,
)
from cli.models import Entrypoint, EntrypointTarget, UserConfig
from cli.sr_bench.native_output import NativeOutputError, validate_recipes
from cli.validator_recipe_contracts import (
    effective_entrypoints,
    validate_recipe_contracts,
)
from pydantic import ValidationError as PydanticValidationError


def _base_config_dict(entrypoints):
    return {
        "version": "v0.5",
        "providers": {
            "models": [
                {
                    "name": "model-a",
                    "backend_refs": [
                        {"endpoint": "127.0.0.1:8000", "provider": "vllm"}
                    ],
                }
            ]
        },
        "recipes": [
            {
                "name": "rsi",
                "decisions": [
                    {
                        "name": "d1",
                        "modelRefs": [{"model": "model-a"}],
                    }
                ],
            },
            {
                "name": "rsi~canary",
                "decisions": [
                    {
                        "name": "d1",
                        "modelRefs": [{"model": "model-a"}],
                    }
                ],
            },
        ],
        "entrypoints": entrypoints,
    }


def test_entrypoint_targets_valid_and_primary():
    ep = Entrypoint(
        model_names=["vllm-sr/auto"],
        targets=[
            EntrypointTarget(recipe="rsi", weight=90),
            EntrypointTarget(recipe="rsi~canary", weight=10),
        ],
        default=True,
    )
    assert ep.primary_recipe == "rsi"
    assert ep.target_recipes == ["rsi", "rsi~canary"]

    cfg = UserConfig.model_validate(
        _base_config_dict(
            [
                {
                    "model_names": ["vllm-sr/auto"],
                    "targets": [
                        {"recipe": "rsi", "weight": 90},
                        {"recipe": "rsi~canary", "weight": 10},
                    ],
                    "default": True,
                }
            ]
        )
    )
    assert cfg.default_recipe.name == "rsi"
    assert validate_recipe_contracts(cfg) == []
    eff = effective_entrypoints(cfg)
    assert len(eff) == 1
    assert eff[0].target_recipes == ["rsi", "rsi~canary"]


def test_entrypoint_targets_xor_violation():
    with pytest.raises(PydanticValidationError):
        Entrypoint(
            model_names=["vllm-sr/auto"],
            recipe="rsi",
            targets=[EntrypointTarget(recipe="rsi", weight=100)],
        )
    with pytest.raises(PydanticValidationError):
        Entrypoint(model_names=["vllm-sr/auto"])


def test_entrypoint_targets_rejects_duplicate_and_non_positive_weight():
    with pytest.raises(PydanticValidationError):
        Entrypoint(
            model_names=["vllm-sr/auto"],
            targets=[
                EntrypointTarget(recipe="rsi", weight=50),
                EntrypointTarget(recipe="rsi", weight=50),
            ],
        )
    with pytest.raises(PydanticValidationError):
        Entrypoint(
            model_names=["vllm-sr/auto"],
            targets=[EntrypointTarget(recipe="rsi", weight=0)],
        )


def test_entrypoint_targets_rejects_systemone():
    with pytest.raises(PydanticValidationError):
        Entrypoint(
            api="systemone",
            model_names=["vllm-sr/native"],
            targets=[EntrypointTarget(recipe="rsi", weight=100)],
        )


def test_entrypoint_targets_unknown_recipe_fails_contract_validation():
    cfg = UserConfig.model_validate(
        _base_config_dict(
            [
                {
                    "model_names": ["vllm-sr/auto"],
                    "targets": [
                        {"recipe": "rsi", "weight": 90},
                        {"recipe": "missing-recipe", "weight": 10},
                    ],
                    "default": True,
                }
            ]
        )
    )
    errs = validate_recipe_contracts(cfg)
    assert any("missing-recipe" in e.message for e in errs)


def test_downstream_python_entrypoint_readers_handle_weighted_targets():
    doc = {
        "entrypoints": [
            {
                "model_names": ["vllm-sr/auto"],
                "targets": [
                    {"recipe": "rsi", "weight": 90},
                    {"recipe": "rsi~canary", "weight": 10},
                ],
            }
        ],
        "recipes": [{"name": "rsi"}],
    }
    _keep_default_entrypoint(doc, "rsi")
    assert doc["entrypoints"][0]["default"] is True
    assert len(doc["entrypoints"]) == 1

    # native_output.validate_recipes checks weighted target recipes cleanly
    manifest = {
        "output_policy": "native",
        "targets": [
            {
                "id": "t1",
                "kind": "mom",
                "model": "vllm-sr/auto",
                "config_hash": "h1",
                "native_limits": {"m1": {}},
            }
        ],
    }
    provenance = {
        "recipe_snapshots": {
            "t1": {
                "config_hash": "h1",
                "entrypoints": [
                    {
                        "model_names": ["vllm-sr/auto"],
                        "targets": [
                            {"recipe": "rsi", "weight": 90},
                            {"recipe": "rsi~canary", "weight": 10},
                        ],
                    }
                ],
                "recipes": [
                    {
                        "name": "rsi",
                        "decisions": [
                            {
                                "modelRefs": [{"model": "m1"}],
                                "plugins": [
                                    {
                                        "type": "request_params",
                                        "configuration": {"default_max_tokens": "auto"},
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        }
    }
    with pytest.raises(NativeOutputError):
        # rsi~canary is not in recipes -> missing captured target recipe
        validate_recipes(manifest, provenance)
    provenance["recipe_snapshots"]["t1"]["recipes"].append(
        {
            "name": "rsi~canary",
            "decisions": [
                {
                    "modelRefs": [{"model": "m1"}],
                    "plugins": [
                        {
                            "type": "request_params",
                            "configuration": {"default_max_tokens": "auto"},
                        }
                    ],
                }
            ],
        }
    )
    validate_recipes(manifest, provenance)


def test_harness_router_check_inspects_all_weighted_targets():
    doc = {
        "entrypoints": [
            {
                "model_names": ["vllm-sr/auto"],
                "default": True,
                "targets": [
                    {"recipe": "rsi", "weight": 90},
                    {"recipe": "rsi~canary", "weight": 10},
                ],
            }
        ],
        "recipes": [
            {
                "name": "rsi",
                "candidate_requirements": {"context": "known_limits"},
                "hosted_tool_executors": ["exec-base"],
                "decisions": [{"name": "base_dec", "modelRefs": [{"model": "m1"}]}],
            },
            {
                "name": "rsi~canary",
                "hosted_tool_executors": ["exec-canary"],
                "decisions": [{"name": "canary_dec", "modelRefs": [{"model": "m2"}]}],
            },
        ],
    }
    assert entrypoint_executors(doc, "vllm-sr/auto") == ["exec-base", "exec-canary"]
    assert recipe_known_limits(doc, "vllm-sr/auto") is False
    reachable = [
        (r["name"], d["name"]) for r, d in _reachable_decisions(doc, "vllm-sr/auto")
    ]
    assert reachable == [("rsi", "base_dec"), ("rsi~canary", "canary_dec")]

    doc["recipes"][1]["candidate_requirements"] = {"context": "known_limits"}
    assert recipe_known_limits(doc, "vllm-sr/auto") is True
