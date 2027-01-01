"""Render the Router HPA and verify that it selects only Router Pods."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "integration-semantic-router"


def render(overrides: dict) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        values = Path(directory) / "values.yaml"
        values.write_text(yaml.safe_dump(overrides), encoding="utf-8")
        return subprocess.run(
            ["helm", "template", "integration", str(CHART), "-f", str(values)],
            capture_output=True,
            text=True,
            check=False,
        )


class RouterHPASelectorTest(unittest.TestCase):
    def manifests(self, overrides: dict) -> dict:
        result = render(overrides)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {
            (resource["kind"], resource["metadata"]["name"]): resource
            for resource in yaml.safe_load_all(result.stdout)
            if resource
        }

    def test_router_hpa_selector_cannot_select_dashboard_pods(self):
        manifests = self.manifests(
            {
                "autoscaling": {"enabled": True},
                "dashboard": {
                    "enabled": True,
                    "resources": {"requests": {"cpu": None}},
                },
            }
        )
        target = manifests["HorizontalPodAutoscaler", RELEASE]["spec"]["scaleTargetRef"]
        self.assertEqual(
            target, {"apiVersion": "apps/v1", "kind": "Deployment", "name": RELEASE}
        )
        router = manifests["Deployment", target["name"]]["spec"]
        dashboard = manifests["Deployment", f"{RELEASE}-dashboard"]["spec"]
        selector = router["selector"]["matchLabels"]
        self.assertEqual(selector["app.kubernetes.io/component"], "router")
        self.assertTrue(
            all(
                router["template"]["metadata"]["labels"].get(key) == value
                for key, value in selector.items()
            )
        )
        self.assertFalse(
            all(
                dashboard["template"]["metadata"]["labels"].get(key) == value
                for key, value in selector.items()
            )
        )
