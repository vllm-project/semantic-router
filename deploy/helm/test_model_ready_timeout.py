"""Helm-gate contract: the Router waits for its own models as long as its startup probe allows (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"
READY_TIMEOUT = "VLLM_SRUN_READY_TIMEOUT"


def router_env(values: dict) -> list[dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as handle:
        yaml.safe_dump(values, handle)
        handle.flush()
        result = subprocess.run(
            ["helm", "template", "ready", str(CHART), "-f", handle.name],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    pod = next(
        doc["spec"]["template"]["spec"]
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict)
        and doc.get("kind") == "Deployment"
        and doc["metadata"]["labels"].get("app.kubernetes.io/component") == "router"
    )
    return pod["containers"][0].get("env", [])


def ready_timeouts(values: dict) -> list[str]:
    return [
        entry["value"] for entry in router_env(values) if entry["name"] == READY_TIMEOUT
    ]


class ModelReadyTimeoutTest(unittest.TestCase):
    def test_defaults_give_the_router_the_whole_startup_probe_budget(self):
        self.assertEqual(ready_timeouts({}), ["3600s"])

    def test_the_wait_follows_the_startup_probe(self):
        probe = {"startupProbe": {"periodSeconds": 20, "failureThreshold": 90}}
        self.assertEqual(ready_timeouts(probe), ["1800s"])

    def test_a_disabled_startup_probe_keeps_the_router_default(self):
        self.assertEqual(ready_timeouts({"startupProbe": {"enabled": False}}), [])

    def test_a_value_in_env_or_extra_env_wins(self):
        mine = [{"name": READY_TIMEOUT, "value": "25m"}]
        self.assertEqual(ready_timeouts({"env": mine}), ["25m"])
        self.assertEqual(ready_timeouts({"extraEnv": mine}), ["25m"])


if __name__ == "__main__":
    unittest.main()
