"""Helm-gate contracts for the Responses API storage backend (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "response-api"


def helm(values: dict) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        return subprocess.run(
            [
                "helm",
                "template",
                RELEASE,
                str(CHART),
                "--show-only",
                "templates/configmap.yaml",
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )


def response_api_config(result: subprocess.CompletedProcess[str]) -> dict:
    documents = list(yaml.safe_load_all(result.stdout))
    config_map = next(
        doc
        for doc in documents
        if isinstance(doc, dict) and doc.get("kind") == "ConfigMap"
    )
    config = yaml.safe_load(config_map["data"]["config.yaml"])
    return config["global"]["services"]["response_api"]


class ResponseApiBackendTest(unittest.TestCase):
    def test_values_no_longer_offer_response_api_milvus(self):
        result = subprocess.run(
            ["helm", "show", "values", str(CHART)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        values = yaml.safe_load(result.stdout)
        self.assertNotIn("milvus", values["dependencies"]["responseApi"])

    def test_default_render_has_no_milvus_config(self):
        result = helm({})
        self.assertEqual(result.returncode, 0, result.stderr)
        response_api = response_api_config(result)
        self.assertEqual(response_api.get("store_backend"), "memory")
        self.assertNotIn("milvus", response_api)

    def test_supported_backends_render_without_milvus(self):
        for backend in ("memory", "redis", ""):
            with self.subTest(backend=backend):
                result = helm(
                    {
                        "config": {
                            "global": {
                                "services": {
                                    "response_api": {
                                        "enabled": True,
                                        "store_backend": backend,
                                    }
                                }
                            }
                        }
                    }
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                response_api = response_api_config(result)
                self.assertEqual(response_api.get("store_backend"), backend)
                self.assertNotIn("milvus", response_api)

    def test_unsupported_store_backend_fails_at_render(self):
        for backend in ("milvus", "qdrant"):
            with self.subTest(backend=backend):
                result = helm(
                    {
                        "config": {
                            "global": {
                                "services": {
                                    "response_api": {
                                        "enabled": True,
                                        "store_backend": backend,
                                    }
                                }
                            }
                        }
                    }
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Response API supports memory or redis", result.stderr)
                self.assertIn(backend, result.stderr)

    def test_disabled_response_api_ignores_unsupported_store_backend(self):
        for backend in ("milvus", "qdrant"):
            with self.subTest(backend=backend):
                result = helm(
                    {
                        "config": {
                            "global": {
                                "services": {
                                    "response_api": {
                                        "enabled": False,
                                        "store_backend": backend,
                                    }
                                }
                            }
                        }
                    }
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                response_api = response_api_config(result)
                self.assertEqual(response_api.get("store_backend"), backend)
                self.assertNotIn("milvus", response_api)

    def test_removed_response_api_milvus_values_fail_at_render(self):
        for payload in (
            {"enabled": True, "host": "milvus.example"},
            {"enabled": False},
        ):
            with self.subTest(payload=payload):
                result = helm({"dependencies": {"responseApi": {"milvus": payload}}})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Response API supports memory or redis", result.stderr)

    def test_reused_legacy_disabled_milvus_defaults_are_allowed(self):
        result = helm(
            {
                "dependencies": {
                    "responseApi": {
                        "milvus": {
                            "enabled": False,
                            "host": "",
                            "port": 19530,
                            "database": "semantic_router_cache",
                            "responseCollection": "semantic_router_responses",
                            "conversationCollection": "semantic_router_conversations",
                        }
                    }
                }
            }
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("milvus", response_api_config(result))


if __name__ == "__main__":
    unittest.main()
