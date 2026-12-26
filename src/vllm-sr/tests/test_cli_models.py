import importlib
import sys
from pathlib import Path
from typing import Literal, get_args, get_origin

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

models = importlib.import_module("cli.models")
UserConfig = models.UserConfig
Rules = models.Rules
parse_user_config = importlib.import_module("cli.parser").parse_user_config


def _decision(**overrides):
    decision = {
        "name": "vision_request",
        "priority": 1000,
        "rules": {
            "operator": "AND",
            "conditions": [{"type": "conversation", "name": "image_input"}],
        },
        "modelRefs": [{"model": "vision-model"}],
    }
    decision.update(overrides)
    return decision


def test_keyword_signal_include_history_parses_and_defaults_off():
    config = UserConfig(
        version="v0.5",
        recipes=[
            {
                "name": "default",
                "signals": {
                    "keywords": [
                        {
                            "name": "local_only_markers",
                            "operator": "OR",
                            "keywords": ["local model only"],
                            "include_history": True,
                        },
                        {"name": "urgent", "operator": "OR", "keywords": ["urgent"]},
                    ]
                },
                "decisions": [_decision()],
            }
        ],
    )

    opted_in, default = config.default_recipe.signals.keywords
    assert opted_in.include_history is True
    assert default.include_history is False


def _keyword_config(**rule):
    rule = {"name": "credentials", "operator": "OR", "keywords": ["AKIA"], **rule}
    return UserConfig(
        version="v0.5",
        recipes=[
            {
                "name": "default",
                "signals": {"keywords": [rule]},
                "decisions": [_decision()],
            }
        ],
    )


def test_keyword_signal_input_reads_tool_results_without_the_turn():
    config = _keyword_config(
        input={"tool_results": True, "request": False}, on_unscanned="match"
    )
    (rule,) = config.default_recipe.signals.keywords
    assert rule.input.tool_results is True
    assert rule.input.request is False
    assert rule.on_unscanned == "match"
    assert _keyword_config().default_recipe.signals.keywords[0].input is None


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"input": {"request": False}}, "input.request: false"),
        ({"on_unscanned": "match"}, "reads input.tool_results"),
        ({"input": {"tool_results": True}, "on_unscanned": "unknown"}, "on_unscanned"),
        ({"input": {"history": True}}, "history"),
        (
            {"input": {"tool_results": True}, "count": {"gte": 2}},
            "count and density count one text",
        ),
    ],
)
def test_keyword_signal_input_contract(rule, message):
    with pytest.raises(ValueError, match=message):
        _keyword_config(**rule)


def test_decision_without_description_parses():
    config = UserConfig(
        version="v0.5", recipes=[{"name": "default", "decisions": [_decision()]}]
    )

    assert config.decisions[0].description is None


def test_decision_with_description_still_parses():
    config = UserConfig(
        version="v0.5",
        recipes=[
            {
                "name": "default",
                "decisions": [_decision(description="Routes vision requests.")],
            }
        ],
    )

    assert config.decisions[0].description == "Routes vision requests."


def test_decision_route_action_requires_jailbreak_condition():
    with pytest.raises(ValueError, match="jailbreak condition"):
        UserConfig(
            version="v0.5",
            recipes=[
                {
                    "name": "default",
                    "decisions": [
                        _decision(action={"type": "route", "destination": "safe-model"})
                    ],
                }
            ],
        )


def test_decision_route_action_with_jailbreak_condition_parses():
    decision = _decision(
        rules={
            "operator": "AND",
            "conditions": [{"type": "jailbreak", "name": "prompt_injection"}],
        },
        action={"type": "route", "destination": "safe-model"},
    )
    config = UserConfig(
        version="v0.5", recipes=[{"name": "default", "decisions": [decision]}]
    )

    assert config.decisions[0].action.destination == "safe-model"


def test_decision_route_action_accepts_root_leaf_jailbreak_rule():
    decision = _decision(
        rules={"type": "jailbreak", "name": "prompt_injection"},
        action={"type": "route", "destination": "safe-model"},
    )
    config = UserConfig(
        version="v0.5", recipes=[{"name": "default", "decisions": [decision]}]
    )

    assert config.decisions[0].action.destination == "safe-model"
    assert config.decisions[0].rules.conditions[0].type == "jailbreak"


def test_decision_route_action_accepts_nested_jailbreak_rule():
    decision = _decision(
        rules={
            "operator": "AND",
            "conditions": [
                {
                    "operator": "OR",
                    "conditions": [{"type": "jailbreak", "name": "prompt_injection"}],
                }
            ],
        },
        action={"type": "route", "destination": "safe-model"},
    )
    config = UserConfig(
        version="v0.5", recipes=[{"name": "default", "decisions": [decision]}]
    )

    assert config.decisions[0].action.destination == "safe-model"


def test_decision_route_action_rejects_unknown_type():
    with pytest.raises(ValueError):
        _ = UserConfig(
            version="v0.5",
            recipes=[
                {
                    "name": "default",
                    "decisions": [
                        _decision(action={"type": "block", "destination": "safe-model"})
                    ],
                }
            ],
        )


def test_rules_reject_on_unknown_with_condition_on_error():
    conflicting = {
        "operator": "AND",
        "on_unknown": "no_match",
        "conditions": [
            {
                "type": "systemone",
                "name": "risk",
                "label": "RISKY",
                "predicate": {"gte": 0.5},
                "on_error": "no_match",
            }
        ],
    }
    with pytest.raises(ValueError, match="on_error has no effect"):
        Rules(**conflicting)

    nested = {
        "operator": "AND",
        "on_unknown": "match",
        "conditions": [
            {"operator": "OR", "conditions": [conflicting["conditions"][0]]}
        ],
    }
    with pytest.raises(ValueError, match="on_error has no effect"):
        Rules(**nested)

    root = {
        "operator": "AND",
        "on_unknown": "no_match",
        "on_error": "no_match",
        "conditions": [{"type": "keyword", "name": "x"}],
    }
    with pytest.raises(ValueError, match="on_error has no effect"):
        Rules(**root)
    del root["on_unknown"]
    with pytest.raises(ValueError, match="only applies to leaf"):
        Rules(**root)

    del conflicting["on_unknown"]
    assert Rules(**conflicting).conditions[0].on_error == "no_match"
    assert Rules(operator="AND", on_error="", on_unknown="no_match").on_error == ""


def test_rules_reject_unknown_keys_on_every_shape():
    with pytest.raises(ValueError, match="on_errror"):
        Rules(operator="AND", on_errror="no_match", conditions=[])
    with pytest.raises(ValueError, match="on_errror"):
        Rules(type="keyword", name="x", on_errror="no_match")
    with pytest.raises(ValueError, match="on_errror"):
        Rules(
            operator="AND",
            conditions=[{"type": "keyword", "name": "x", "on_errror": "no_match"}],
        )
    with pytest.raises(ValueError, match="child conditions"):
        Rules(type="keyword", name="x", conditions=[{"type": "keyword", "name": "y"}])


def test_custom_evaluation_and_model_evidence_round_trip():
    config = UserConfig.model_validate(
        {
            "version": "0.3",
            "evaluation": {
                "benchmarks": [
                    {
                        "id": "acme/legal-reasoning@1.0.0",
                        "display_name": "Acme Legal Reasoning",
                        "domain": "reasoning",
                        "default_profile": "default",
                        "profiles": [
                            {
                                "id": "default",
                                "display_name": "Default",
                                "description": "Frozen public test split.",
                            }
                        ],
                        "metrics": [
                            {
                                "id": "accuracy",
                                "unit": "percent",
                                "direction": "higher_is_better",
                                "range": [0, 100],
                            }
                        ],
                    }
                ],
                "indices": [
                    {
                        "id": "acme/legal@1.0.0",
                        "display_name": "Acme Legal",
                        "aggregation": "weighted_mean",
                        "scale": [0, 100],
                        "missing": {"policy": "require_all"},
                        "components": [
                            {
                                "benchmark": "acme/legal-reasoning@1.0.0",
                                "metric": "accuracy",
                                "weight": 1,
                                "normalization": {
                                    "type": "linear_clamp",
                                    "min": 0,
                                    "max": 100,
                                },
                            }
                        ],
                    }
                ],
                "records": [
                    {
                        "model": "acme-model",
                        "benchmark": "acme/legal-reasoning@1.0.0",
                        "metrics": {"accuracy": 82},
                    }
                ],
            },
            "recipes": [{"name": "default"}],
            "providers": {"models": [{"name": "acme-model"}]},
        }
    )

    dumped = config.model_dump(by_alias=True, exclude_none=True)
    assert dumped["evaluation"]["indices"][0]["id"] == "acme/legal@1.0.0"
    assert dumped["evaluation"]["records"][0]["model"] == "acme-model"
    assert dumped["evaluation"]["records"][0]["metrics"]["accuracy"] == 82


def test_custom_evaluation_requires_versioned_namespace():
    with pytest.raises(ValueError):
        UserConfig.model_validate(
            {
                "version": "0.3",
                "evaluation": {
                    "benchmarks": [
                        {
                            "id": "legal-reasoning",
                            "display_name": "Legal Reasoning",
                            "domain": "reasoning",
                            "default_profile": "default",
                            "profiles": [
                                {
                                    "id": "default",
                                    "display_name": "Default",
                                    "description": "Frozen split.",
                                }
                            ],
                            "metrics": [
                                {
                                    "id": "accuracy",
                                    "unit": "percent",
                                    "direction": "higher_is_better",
                                    "range": [0, 100],
                                }
                            ],
                        }
                    ]
                },
            }
        )


def _backend_ref(**overrides):
    backend_ref = importlib.import_module("cli.models").BackendRef
    ref = {"name": "gpu-a", "endpoint": "10.0.0.1:8000", "provider": "vllm"}
    ref.update(overrides)
    return backend_ref.model_validate(ref)


def test_backend_ref_accepts_engine_and_metrics():
    ref = _backend_ref(
        engine="tensorrt-llm", metrics={"port": 8002, "path": "/metrics"}
    )

    assert ref.engine == "tensorrt-llm"
    assert ref.metrics.port == 8002
    assert ref.model_dump(exclude_none=True)["metrics"] == {
        "port": 8002,
        "path": "/metrics",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"engine": "triton"},
        {"metrics": {"port": 9000}},
        {"engine": "vllm", "metrics": {"port": 70000}},
        {"engine": "vllm", "metrics": {"path": "metrics"}},
        {"engine": "vllm", "metrics": {"unknown": 1}},
    ],
)
def test_backend_ref_rejects_invalid_telemetry(overrides):
    with pytest.raises(ValueError):
        _backend_ref(**overrides)


def test_engine_and_lb_policy_choices_match_the_router_schema():
    """The CLI accepts exactly the engines and policies the Router does."""
    definitions = importlib.import_module("cli.config_schema").schema_document()[
        "$defs"
    ]

    def choices(model, field):
        annotation = model.model_fields[field].annotation
        if get_origin(annotation) is not Literal:
            annotation = next(
                arg for arg in get_args(annotation) if get_origin(arg) is Literal
            )
        return set(get_args(annotation))

    def schema_choices(definition, field):
        return set(definitions[definition]["properties"][field]["enum"]) - {""}

    assert choices(models.BackendRef, "engine") == schema_choices(
        "CanonicalBackendRef", "engine"
    )
    assert choices(models.ProviderReliability, "lb_policy") == schema_choices(
        "ProviderReliability", "lb_policy"
    )


def test_unquoted_measured_at_date_loads_as_the_router_reads_it(tmp_path):
    """YAML reads an unquoted 2026-09-09 as a date; the Router keeps the text."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """version: v0.5
providers:
  models:
    - name: private-chat
evaluation:
  records:
    - model: private-chat
      benchmark: acme/legal-reasoning@1.0.0
      metrics: {accuracy: 0.61}
      measured_at: 2026-09-09
recipes:
  - name: default
""",
        encoding="utf-8",
    )

    config = parse_user_config(str(config_path), log_summary=False)
    assert config.evaluation.records[0].measured_at == "2026-09-09"
