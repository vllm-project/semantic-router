"""The CLI preserves the Router-owned adapter contract and credential reference."""

import json

import pytest
from pydantic import ValidationError

from cli.algorithms import MultiFactorSelectionConfig
from cli.commands.runtime_support import config_env_references, sensitive_env_names


def test_runtime_metrics_round_trip_and_secret_discovery(tmp_path):
    metrics = {
        "type": "vllm_router",
        "endpoint": "http://localhost:8000",
        "bearer_token_env": "FLEET_METRICS_TOKEN",
        "on_error": "fail",
        "refresh_millis": 1000,
        "scheduling_endpoints": {"economy": "http://localhost:8100"},
    }
    config = MultiFactorSelectionConfig(runtime_metrics=metrics)
    assert config.model_dump(exclude_none=True)["runtime_metrics"] == metrics
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps({"runtime_metrics": metrics}))
    assert "FLEET_METRICS_TOKEN" in config_env_references(path)
    assert "FLEET_METRICS_TOKEN" in sensitive_env_names(path)


@pytest.mark.parametrize(
    "field,value", [("type", "unknown"), ("refresh_millis", -1), ("on_error", "ignore")]
)
def test_runtime_metrics_uses_generated_schema(field, value):
    metrics = {"type": "vllm_router", "endpoint": "http://localhost:8000", field: value}
    with pytest.raises(ValidationError):
        MultiFactorSelectionConfig(runtime_metrics=metrics)
