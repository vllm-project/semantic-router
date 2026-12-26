"""Helm-gate contract for the optional model-download mirror."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"
MIRROR = "https://model-mirror.example"


def render(values: dict) -> subprocess.CompletedProcess[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as handle:
        yaml.safe_dump(values, handle)
        handle.flush()
        return subprocess.run(
            ["helm", "template", "download", str(CHART), "-f", handle.name],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )


def endpoint_entries(values: dict) -> list[dict]:
    result = render(values)
    if result.returncode:
        raise AssertionError(result.stderr)
    pod = next(
        doc["spec"]["template"]["spec"]
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict)
        and doc.get("kind") == "Deployment"
        and doc["metadata"]["labels"].get("app.kubernetes.io/component") == "router"
    )
    router = next(c for c in pod["containers"] if c["name"] == "semantic-router")
    return [entry for entry in router.get("env", []) if entry["name"] == "HF_ENDPOINT"]


class ModelDownloadEndpointTest(unittest.TestCase):
    def test_default_does_not_set_endpoint(self):
        self.assertEqual(endpoint_entries({}), [])

    def test_explicit_mirror_sets_exactly_one_endpoint(self):
        self.assertEqual(
            endpoint_entries({"modelDownload": {"hfEndpoint": MIRROR}}),
            [{"name": "HF_ENDPOINT", "value": MIRROR}],
        )

    def test_legacy_env_is_preserved_when_mirror_is_unset(self):
        legacy = {
            "name": "HF_ENDPOINT",
            "valueFrom": {"configMapKeyRef": {"name": "mirror", "key": "url"}},
        }
        for field in ("env", "extraEnv"):
            with self.subTest(field=field):
                self.assertEqual(endpoint_entries({field: [legacy]}), [legacy])

    def test_dual_configuration_is_rejected(self):
        legacy = {"name": "HF_ENDPOINT", "value": MIRROR}
        for field in ("env", "extraEnv"):
            with self.subTest(field=field):
                result = render(
                    {"modelDownload": {"hfEndpoint": MIRROR}, field: [legacy]}
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("must not set HF_ENDPOINT", result.stderr)
