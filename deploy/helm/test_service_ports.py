"""Helm-gate contracts for the Router Service's ports and labels (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "ports"
PRIMARY_SERVICE = f"{RELEASE}-semantic-router"


def helm(
    values: dict, templates: tuple[str, ...] = ("templates/service.yaml",)
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        return subprocess.run(
            [
                "helm",
                "template",
                RELEASE,
                str(CHART),
                *(arg for template in templates for arg in ("--show-only", template)),
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )


def matches_cli_router_selector(service: dict) -> bool:
    """ROUTER_SERVICE_LABELS of src/vllm-sr/cli/k8s_backend.py, for RELEASE."""
    labels = service["metadata"].get("labels") or {}
    return (
        labels.get("app.kubernetes.io/instance") == RELEASE
        and labels.get("app") == "semantic-router"
        and "service" not in labels
        and labels.get("app.kubernetes.io/component") != "dashboard"
    )


class ServicePortsTest(unittest.TestCase):
    def assert_port_collision(self, values: dict, key: str, owner: str) -> None:
        result = helm(values)
        self.assertNotEqual(result.returncode, 0)
        for part in (key, "service.api.port", owner):
            self.assertIn(part, result.stderr)

    def rendered_services(self, values: dict) -> dict[str, dict]:
        result = helm(values)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {
            doc["metadata"]["name"]: doc
            for doc in yaml.safe_load_all(result.stdout)
            if isinstance(doc, dict) and doc.get("kind") == "Service"
        }

    def test_standalone_rejects_a_listener_port_duplicated_by_the_api(self):
        self.assert_port_collision(
            {"service": {"api": {"port": 8899}}}, "8899/TCP", "http-8899"
        )

    def test_standalone_checks_every_effective_listener(self):
        self.assert_port_collision(
            {
                "config": {
                    "listeners": [
                        {"name": "first", "port": 8899},
                        {"name": "second", "port": 8900},
                    ]
                },
                "service": {"api": {"port": 8900}},
            },
            "8900/TCP",
            "second",
        )

    def test_extproc_rejects_a_grpc_port_duplicated_by_the_api(self):
        self.assert_port_collision(
            {"gateway": {"mode": "extproc"}, "service": {"api": {"port": 50051}}},
            "50051/TCP",
            "service.grpc.port",
        )

    def test_duplicate_check_uses_rendered_port_and_default_protocol(self):
        for port, protocol in (("8899", None), ("0x22c3", "")):
            with self.subTest(port=port, protocol=protocol):
                self.assert_port_collision(
                    {"service": {"api": {"port": port, "protocol": protocol}}},
                    "8899/TCP",
                    "http-8899",
                )

    def test_same_port_with_different_protocols_is_allowed(self):
        for mode, port in (("standalone", 8899), ("extproc", 50051)):
            with self.subTest(mode=mode):
                services = self.rendered_services(
                    {
                        "gateway": {"mode": mode},
                        "service": {"api": {"port": port, "protocol": "UDP"}},
                    }
                )
                ports = services[PRIMARY_SERVICE]["spec"]["ports"]
                self.assertEqual(
                    [(p["port"], p["protocol"]) for p in ports],
                    [(port, "TCP"), (port, "UDP")],
                )

    def test_exposed_ports_can_match_target_ports_and_other_services(self):
        services = self.rendered_services(
            {
                "gateway": {"mode": "extproc"},
                "service": {
                    "grpc": {"port": 55051},
                    "api": {"port": 50051},
                    "metrics": {"port": 50051},
                },
            }
        )
        ports = services[PRIMARY_SERVICE]["spec"]["ports"]
        self.assertEqual(
            [(p["name"], p["port"], p["targetPort"]) for p in ports],
            [("grpc", 55051, 50051), ("classify-api", 50051, 8080)],
        )
        self.assertEqual(
            services[f"{PRIMARY_SERVICE}-metrics"]["spec"]["ports"][0]["port"], 50051
        )


class RouterServiceSelectorTest(unittest.TestCase):
    """`vllm-sr serve` prints a port-forward to the Service its selector finds."""

    def chart_services(self, values: dict) -> dict[str, dict]:
        result = helm(
            {
                "dashboard": {"enabled": True},
                "service": {"metrics": {"enabled": True}},
                **values,
            },
            ("templates/service.yaml", "templates/dashboard-service.yaml"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return {
            doc["metadata"]["name"]: doc
            for doc in yaml.safe_load_all(result.stdout)
            if isinstance(doc, dict) and doc.get("kind") == "Service"
        }

    def test_the_selector_finds_only_the_primary_service_under_any_name(self):
        for values, primary in (
            ({}, PRIMARY_SERVICE),
            ({"fullnameOverride": "custom-router"}, "custom-router"),
            ({"nameOverride": "edge"}, f"{RELEASE}-edge"),
        ):
            for mode, siblings in (
                ("standalone", ("metrics", "dashboard")),
                ("extproc", ("headless", "metrics", "dashboard")),
            ):
                with self.subTest(values=values, mode=mode):
                    services = self.chart_services(
                        {"gateway": {"mode": mode}, **values}
                    )
                    self.assertEqual(
                        sorted(services),
                        sorted([primary, *(f"{primary}-{s}" for s in siblings)]),
                    )
                    self.assertEqual(
                        [
                            name
                            for name, service in services.items()
                            if matches_cli_router_selector(service)
                        ],
                        [primary],
                    )


if __name__ == "__main__":
    unittest.main()
