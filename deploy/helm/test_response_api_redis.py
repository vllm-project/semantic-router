"""Helm-gate contracts for the bundled Responses API Redis address (offline)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "responses"
BUNDLED_ADDRESS = f"{RELEASE}-response-api-redis-master:6379"


def render(
    values: dict, show_only: str, release: str = RELEASE, chart: Path = CHART
) -> list:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(
            [
                "helm",
                "template",
                release,
                str(chart),
                "--show-only",
                show_only,
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def response_api(values: dict, release: str = RELEASE, chart: Path = CHART) -> dict:
    """Render the Router ConfigMap and return global.services.response_api."""
    configmap = next(
        doc
        for doc in render(values, "templates/configmap.yaml", release, chart)
        if doc.get("kind") == "ConfigMap"
    )
    config = yaml.safe_load(configmap["data"]["config.yaml"])
    return config["global"]["services"]["response_api"]


def router_rejects(redis: dict) -> str | None:
    """The checks the Router runs on a Responses Redis config at startup
    (validateRedisConfig in pkg/responsestore/redis_store.go)."""
    if redis.get("cluster_mode"):
        if not redis.get("cluster_addresses"):
            return "cluster_addresses is required for Redis cluster"
        if redis.get("db", 0) != 0:
            return "redis cluster only supports db 0"
    elif not redis.get("address") and not redis.get("config_path"):
        return "address is required for standalone Redis"
    if not 0 <= redis.get("db", 0) <= 15:
        return "invalid DB number"
    if redis.get("tls_enabled") and not (
        redis.get("tls_cert_path") and redis.get("tls_key_path")
    ):
        return "tls_cert_path and tls_key_path are required when TLS is enabled"
    return None


def bundled_redis_chart() -> Path | None:
    """The fetched Redis subchart archive, if the chart dependencies are present."""
    return next(iter(sorted((CHART / "charts").glob("redis-*.tgz"))), None)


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
    def assertRouterAccepts(self, redis: dict) -> None:
        self.assertIsNone(router_rejects(redis), redis)

    def test_bundled_redis_gets_the_release_service_address(self):
        redis = response_api(values())["redis"]
        self.assertEqual(redis["address"], BUNDLED_ADDRESS)
        self.assertEqual(redis["db"], 0)
        self.assertNotIn("password", redis)
        self.assertRouterAccepts(redis)

    def test_bundled_address_follows_the_subchart_service_name_and_port(self):
        cases = (
            ("response-api-redis", {}, "response-api-redis-master:6379"),
            ("my-response-api-redis", {}, "my-response-api-redis-master:6379"),
            ("responses.v2", {}, "responses-v2-response-api-redis-master:6379"),
            (RELEASE, {"nameOverride": "store"}, "responses-store-master:6379"),
            (RELEASE, {"fullnameOverride": "shared-redis"}, "shared-redis-master:6379"),
            (
                RELEASE,
                {"master": {"service": {"ports": {"redis": 6390}}}},
                "responses-response-api-redis-master:6390",
            ),
        )
        for release, subchart, address in cases:
            with self.subTest(release=release, subchart=subchart):
                case = {**values(), "response-api-redis": subchart}
                redis = response_api(case, release)["redis"]
                self.assertEqual(redis["address"], address)

    def test_bundled_address_matches_the_rendered_subchart_service(self):
        archive = bundled_redis_chart()
        if archive is None:
            self.skipTest("chart dependencies are not fetched (helm dependency build)")
        with tempfile.TemporaryDirectory() as directory:
            chart = Path(directory) / "semantic-router"
            shutil.copytree(CHART, chart, ignore=shutil.ignore_patterns("charts"))
            (chart / "charts").mkdir()
            shutil.copy(archive, chart / "charts")
            (chart / "Chart.lock").unlink(missing_ok=True)
            metadata = yaml.safe_load(
                (chart / "Chart.yaml").read_text(encoding="utf-8")
            )
            metadata["dependencies"] = [
                dep
                for dep in metadata["dependencies"]
                if dep.get("alias") == "response-api-redis"
            ]
            (chart / "Chart.yaml").write_text(
                yaml.safe_dump(metadata), encoding="utf-8"
            )
            for release, subchart in (
                ("response-api-redis", {}),
                (RELEASE, {}),
                (RELEASE, {"master": {"service": {"ports": {"redis": 6390}}}}),
            ):
                with self.subTest(release=release, subchart=subchart):
                    case = {**values(), "response-api-redis": subchart}
                    service = next(
                        doc
                        for doc in render(
                            case,
                            "charts/response-api-redis/templates/master/service.yaml",
                            release,
                            chart,
                        )
                        if doc.get("kind") == "Service"
                    )
                    port = next(
                        p["port"]
                        for p in service["spec"]["ports"]
                        if p["name"] == "tcp-redis"
                    )
                    redis = response_api(case, release, chart)["redis"]
                    self.assertEqual(
                        redis["address"], f"{service['metadata']['name']}:{port}"
                    )

    def test_dependency_host_port_database_and_password_are_used(self):
        redis = response_api(
            values(
                {
                    "host": "redis.shared.svc",
                    "port": 6380,
                    "database": 2,
                    "password": "secret",
                }
            )
        )["redis"]
        self.assertEqual(redis["address"], "redis.shared.svc:6380")
        self.assertEqual(redis["db"], 2)
        self.assertEqual(redis["password"], "secret")
        self.assertRouterAccepts(redis)

    def test_dependency_tls_flag_does_not_generate_an_incomplete_tls_config(self):
        # The Router needs a client certificate and key for Redis TLS, which the
        # dependency values do not carry, so TLS is left to response_api.redis.
        redis = response_api(values({"tls": {"enabled": True}}))["redis"]
        self.assertNotIn("tls_enabled", redis)
        self.assertRouterAccepts(redis)

        explicit = {
            "tls_enabled": True,
            "tls_cert_path": "/etc/redis-tls/tls.crt",
            "tls_key_path": "/etc/redis-tls/tls.key",
        }
        redis = response_api(
            values({"tls": {"enabled": True}}, {"redis": dict(explicit)})
        )["redis"]
        self.assertEqual(redis["address"], BUNDLED_ADDRESS)
        for key, value in explicit.items():
            self.assertEqual(redis[key], value)
        self.assertRouterAccepts(redis)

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
