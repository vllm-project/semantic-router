"""Render contracts for the optional Dashboard HTTPRoute (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
TEMPLATE = "templates/dashboard-httproute.yaml"


def render_route(hostname: str | None) -> dict:
    http_route = {
        "enabled": True,
        "parentRef": {"name": "example-gateway", "namespace": "default"},
    }
    if hostname is not None:
        http_route["hostname"] = hostname
    values = {"dashboard": {"enabled": True, "httpRoute": http_route}}
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(
            [
                "helm",
                "template",
                "route",
                str(CHART),
                "--show-only",
                TEMPLATE,
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return yaml.safe_load(result.stdout)


class DashboardHTTPRouteTest(unittest.TestCase):
    def test_empty_hostname_omits_hostnames(self):
        self.assertNotIn("hostnames", render_route("")["spec"])

    def test_hostname_renders_as_the_only_entry(self):
        spec = render_route("dashboard.example.com")["spec"]
        self.assertEqual(spec["hostnames"], ["dashboard.example.com"])

    def test_default_hostname_is_unchanged(self):
        spec = render_route(None)["spec"]
        self.assertEqual(spec["hostnames"], ["semantic-router-dashboard.local"])


if __name__ == "__main__":
    unittest.main()
