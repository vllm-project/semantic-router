"""Helm-gate contracts for the bundled response-cache embedding width (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "cache-dimension"


def render_config(values: dict) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(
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
    if result.returncode:
        raise AssertionError(result.stderr)
    configmap = next(
        doc
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict) and doc.get("kind") == "ConfigMap"
    )
    return yaml.safe_load(configmap["data"]["config.yaml"])


def cache_dimension(config: dict, backend: str) -> int:
    store = config["global"]["stores"]["response_cache"]
    if backend == "redis":
        return store["redis"]["index"]["vector_field"]["dimension"]
    return store["milvus"]["collection"]["vector_field"]["dimension"]


def values_for(backend: str, dimension: int | None = None) -> dict:
    configuration = {
        "enabled": True,
        "mode": "exact",
        "scope": "user",
    }
    decision = {
        "name": "route",
        "plugins": [
            {"type": "response_cache", "configuration": configuration},
        ],
    }
    dependencies = {"semanticCache": {backend: {"enabled": True}}}
    if dimension is not None:
        if backend == "redis":
            dependencies["semanticCache"]["redis"]["index"] = {
                "dimension": dimension
            }
        else:
            dependencies["semanticCache"]["milvus"]["collection"] = {
                "dimension": dimension
            }
    return {
        "dependencies": dependencies,
        "config": {
            "global": {"stores": {"response_cache": {"backend_type": backend}}},
            "recipes": [{"name": "default", "decisions": [decision]}],
        },
    }


class ResponseCacheDimensionTest(unittest.TestCase):
    def test_semantic_cache_uses_the_embedding_models_own_width(self):
        for backend in ("redis", "milvus"):
            for configuration in (
                {"enabled": True},
                {"enabled": True, "mode": "semantic"},
                {"enabled": True, "mode": "exact_then_semantic"},
            ):
                with self.subTest(backend=backend, configuration=configuration):
                    values = values_for(backend)
                    values["config"]["recipes"][0]["decisions"][0]["plugins"][0][
                        "configuration"
                    ] = configuration
                    self.assertEqual(cache_dimension(render_config(values), backend), 0)

    def test_semantic_cache_keeps_an_explicit_supported_width(self):
        for backend in ("redis", "milvus"):
            with self.subTest(backend=backend):
                values = values_for(backend, dimension=256)
                values["config"]["recipes"][0]["decisions"][0]["plugins"][0][
                    "configuration"
                ] = {"enabled": True, "mode": "semantic"}
                self.assertEqual(cache_dimension(render_config(values), backend), 256)

    def test_exact_only_cache_keeps_an_explicit_width_without_a_provider(self):
        for backend in ("redis", "milvus"):
            with self.subTest(backend=backend):
                values = values_for(backend)
                self.assertEqual(cache_dimension(render_config(values), backend), 384)

    def test_exact_only_cache_keeps_a_configured_width(self):
        for backend in ("redis", "milvus"):
            with self.subTest(backend=backend):
                values = values_for(backend, dimension=128)
                self.assertEqual(cache_dimension(render_config(values), backend), 128)

    def test_semantic_mode_layers_over_an_exact_global_plugin(self):
        values = values_for("redis")
        values["config"]["global"] = {
            "stores": {"response_cache": {"backend_type": "redis"}},
            "plugins": [
                {
                    "type": "response_cache",
                    "configuration": {"enabled": True, "mode": "exact"},
                }
            ],
        }
        values["config"]["recipes"][0]["decisions"][0]["plugins"][0][
            "configuration"
        ] = {"mode": "semantic"}
        self.assertEqual(cache_dimension(render_config(values), "redis"), 0)


if __name__ == "__main__":
    unittest.main()
