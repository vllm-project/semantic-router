"""Helm-gate contracts for the bundled Responses API Redis address (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "responses"
BUNDLED_ADDRESS = f"{RELEASE}-response-api-redis-master:6379"


def response_api(values: dict) -> dict:
    """Render the Router ConfigMap and return global.services.response_api."""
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
    config = yaml.safe_load(configmap["data"]["config.yaml"])
    return config["global"]["services"]["response_api"]


def values(redis: dict | None = None, response_api_config: dict | None = None) -> dict:
    return {
        "dependencies": {"responseApi": {"redis": {"enabled": True, **(redis or {})}}},
        "config": {
            "global": {
                "services": {
                    "response_api": {
                        "enabled": True,
                        "store_backend": "redis",
                        **(response_api_config or {}),
                    }
                }
            }
        },
    }


class ResponseAPIRedisTest(unittest.TestCase):
    def test_bundled_redis_gets_the_release_service_address(self):
        redis = response_api(values())["redis"]
        self.assertEqual(redis["address"], BUNDLED_ADDRESS)
        self.assertEqual(redis["db"], 0)
        self.assertNotIn("password", redis)

    def test_dependency_host_port_database_and_password_are_used(self):
        redis = response_api(
            values(
                {
                    "host": "redis.shared.svc",
                    "port": 6380,
                    "database": 2,
                    "password": "secret",
                    "tls": {"enabled": True},
                }
            )
        )["redis"]
        self.assertEqual(redis["address"], "redis.shared.svc:6380")
        self.assertEqual(redis["db"], 2)
        self.assertEqual(redis["password"], "secret")
        self.assertTrue(redis["tls_enabled"])

    def test_an_explicit_endpoint_is_kept_as_written(self):
        for explicit in (
            {"address": "external-redis:6379", "db": 3},
            {"cluster_mode": True, "cluster_addresses": ["a:6379", "b:6379"]},
            {"config_path": "/etc/redis/response-api.yaml"},
        ):
            with self.subTest(explicit=explicit):
                redis = response_api(values(response_api_config={"redis": explicit}))[
                    "redis"
                ]
                self.assertEqual(redis, explicit)

    def test_other_backends_and_disabled_dependency_get_no_address(self):
        for case in (
            values(response_api_config={"store_backend": "memory"}),
            values(response_api_config={"enabled": False}),
            {
                **values(),
                "dependencies": {"responseApi": {"redis": {"enabled": False}}},
            },
        ):
            with self.subTest(case=case):
                self.assertNotIn("address", response_api(case).get("redis") or {})


if __name__ == "__main__":
    unittest.main()
