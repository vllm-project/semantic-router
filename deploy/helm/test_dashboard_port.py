"""The Dashboard listens on the port its Service and probes target (#7705)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
REPO = Path(__file__).resolve().parents[2]
RELEASE = "demo"
DASHBOARD = f"{RELEASE}-semantic-router-dashboard"
DEFAULT_PORT = 8700


def render(values: dict) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        return subprocess.run(
            ["helm", "template", RELEASE, str(CHART), "-f", str(values_file)],
            capture_output=True,
            text=True,
            check=False,
        )


def dashboard(target_port: int | str | None = None, **settings: object) -> dict:
    values: dict = {"dashboard": {"enabled": True, **settings}}
    if target_port is not None:
        values["dashboard"]["service"] = {"targetPort": target_port}
    return values


def port_env(value: str) -> dict:
    return {"name": "DASHBOARD_PORT", "value": value}


class DashboardPortTest(unittest.TestCase):
    def objects(self, values: dict) -> dict:
        result = render(values)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {
            (doc["kind"], doc["metadata"]["name"]): doc
            for doc in yaml.safe_load_all(result.stdout)
            if doc
        }

    def container(self, objects: dict) -> dict:
        deployment = objects["Deployment", DASHBOARD]
        return deployment["spec"]["template"]["spec"]["containers"][0]

    def listen_port(self, container: dict) -> int:
        """The port the stock image's backend binds.

        Its DASHBOARD_PORT is the explicit env entry, which outranks envFrom,
        and the image falls back to 8700 without one.
        """
        values = [
            entry.get("value")
            for entry in container["env"]
            if entry["name"] == "DASHBOARD_PORT"
        ]
        self.assertLessEqual(len(values), 1, "DASHBOARD_PORT is set more than once")
        return int(values[0]) if values else DEFAULT_PORT

    def assert_ports_agree(self, objects: dict, port: int) -> None:
        container = self.container(objects)
        self.assertEqual(self.listen_port(container), port)
        self.assertIn(port_env(str(port)), container["env"])
        self.assertEqual(
            container["ports"],
            [{"containerPort": port, "name": "http", "protocol": "TCP"}],
        )
        for probe in ("livenessProbe", "readinessProbe"):
            self.assertEqual(container[probe]["httpGet"]["port"], "http")
        service = objects["Service", DASHBOARD]
        self.assertEqual(
            [entry["targetPort"] for entry in service["spec"]["ports"]], [port]
        )

    def test_default_port_is_passed_to_the_backend(self) -> None:
        self.assert_ports_agree(self.objects(dashboard()), DEFAULT_PORT)

    def test_explicit_default_port_renders_like_the_default(self) -> None:
        self.assertEqual(
            self.container(self.objects(dashboard(DEFAULT_PORT))),
            self.container(self.objects(dashboard())),
        )

    def test_custom_target_port_reaches_the_backend(self) -> None:
        for port in (9700, 8080):
            with self.subTest(port=port):
                self.assert_ports_agree(self.objects(dashboard(port)), port)

    def test_target_port_given_as_a_string(self) -> None:
        self.assert_ports_agree(self.objects(dashboard("9700")), 9700)

    def test_extra_env_cannot_move_the_port(self) -> None:
        """Images before #7705 ignored DASHBOARD_PORT, so a release may set it."""
        other = {"name": "LOG_LEVEL", "value": "debug"}
        for target_port, stale in ((None, "9700"), (9700, "8700")):
            with self.subTest(target_port=target_port, extra_env=stale):
                values = dashboard(target_port, extraEnv=[port_env(stale), other])
                objects = self.objects(values)
                self.assert_ports_agree(objects, int(target_port or DEFAULT_PORT))
                self.assertIn(other, self.container(objects)["env"])

    def test_env_from_cannot_move_the_port(self) -> None:
        source = {"configMapRef": {"name": "dashboard-overrides"}}
        objects = self.objects(dashboard(envFrom=[source]))
        self.assert_ports_agree(objects, DEFAULT_PORT)
        self.assertIn(source, self.container(objects)["envFrom"])

    def test_image_reads_the_port_from_the_environment(self) -> None:
        """The chart's env only works while the image leaves -port unset."""
        dockerfile = (REPO / "dashboard/backend/Dockerfile").read_text(encoding="utf-8")
        cmd = [line for line in dockerfile.splitlines() if line.startswith("CMD ")]
        self.assertEqual(len(cmd), 1)
        self.assertIn("/app/dashboard-backend", cmd[0])
        self.assertNotIn("-port", cmd[0])
        config = (REPO / "dashboard/backend/config/config.go").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            f'flag.String("port", env("DASHBOARD_PORT", "{DEFAULT_PORT}")', config
        )


if __name__ == "__main__":
    unittest.main()
