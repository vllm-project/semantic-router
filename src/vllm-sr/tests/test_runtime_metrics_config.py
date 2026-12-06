"""The CLI preserves the Router-owned adapter contract and credential reference."""

import json

import pytest
from cli.algorithms import MultiFactorSelectionConfig
from cli.commands.runtime_support import config_env_references, sensitive_env_names
from pydantic import ValidationError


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


def test_multi_factor_accepts_runtime_capacity_weights():
    config = MultiFactorSelectionConfig(
        weights={
            "quality": 0.4,
            "latency": 0.2,
            "cost": 0.2,
            "load": 0.1,
            "kv_pressure": 0.05,
            "headroom": 0.05,
            "queue": 0.0,
            "cache_affinity": 0.0,
        }
    )
    dumped = config.model_dump(exclude_none=True)["weights"]
    assert dumped["kv_pressure"] == 0.05
    assert dumped["headroom"] == 0.05

