"""Helm-gate contracts for the bundled Prometheus and Grafana URLs (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "custom"
PROMETHEUS_SERVICE = f"{RELEASE}-prometheus-server"
GRAFANA_SERVICE = f"{RELEASE}-grafana"


def render(overrides: dict) -> list[dict]:
    values = {
        "persistence": {"enabled": False},
        "dashboard": {"enabled": True, "persistence": {"enabled": False}},
        "dependencies": {
            "observability": {
                "prometheus": {"enabled": True},
                "grafana": {"enabled": True},
            }
        },
        **overrides,
    }
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(
            ["helm", "template", RELEASE, str(CHART), "-f", str(values_file)],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def find(docs: list[dict], kind: str, name: str) -> dict:
    return next(
        doc
        for doc in docs
        if doc.get("kind") == kind and doc["metadata"]["name"] == name
    )


def service_port(docs: list[dict], name: str) -> int:
    ports = find(docs, "Service", name)["spec"]["ports"]
    return ports[0]["port"]


def dashboard_env(docs: list[dict]) -> dict[str, str]:
    deployment = find(docs, "Deployment", f"{RELEASE}-semantic-router-dashboard")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    return {item["name"]: item.get("value", "") for item in container["env"]}


def datasource_url(docs: list[dict]) -> str:
    configmap = find(docs, "ConfigMap", f"{RELEASE}-grafana-datasource")
    datasources = yaml.safe_load(configmap["data"]["prometheus-datasource.yaml"])
    return datasources["datasources"][0]["url"]


class ObservabilityPortsTest(unittest.TestCase):
    def assert_clients_match_services(self, docs: list[dict]) -> None:
        prometheus = (
            f"http://{PROMETHEUS_SERVICE}:{service_port(docs, PROMETHEUS_SERVICE)}"
        )
        grafana = f"http://{GRAFANA_SERVICE}:{service_port(docs, GRAFANA_SERVICE)}"
        env = dashboard_env(docs)
        self.assertEqual(env["TARGET_PROMETHEUS_URL"], prometheus)
        self.assertEqual(env["TARGET_GRAFANA_URL"], grafana)
        self.assertEqual(datasource_url(docs), prometheus)

    def test_default_install_uses_port_80(self):
        docs = render({})
        self.assertEqual(service_port(docs, PROMETHEUS_SERVICE), 80)
        self.assertEqual(service_port(docs, GRAFANA_SERVICE), 80)
        self.assert_clients_match_services(docs)

    def test_custom_service_ports_reach_the_dashboard_and_datasource(self):
        docs = render(
            {
                "prometheus": {"server": {"service": {"servicePort": 8088}}},
                "grafana": {"service": {"port": 3001}},
            }
        )
        self.assertEqual(service_port(docs, PROMETHEUS_SERVICE), 8088)
        self.assertEqual(service_port(docs, GRAFANA_SERVICE), 3001)
        self.assert_clients_match_services(docs)


if __name__ == "__main__":
    unittest.main()
