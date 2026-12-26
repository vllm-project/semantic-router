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


def render_route_with_parent_ref(parent_ref: dict) -> str:
    """Render the Dashboard HTTPRoute and return the raw YAML text."""
    values = {
        "dashboard": {
            "enabled": True,
            "httpRoute": {"enabled": True, "parentRef": parent_ref},
        }
    }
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
    return result.stdout


class DashboardHTTPRouteTest(unittest.TestCase):
    def test_empty_hostname_omits_hostnames(self):
        self.assertNotIn("hostnames", render_route("")["spec"])

    def test_hostname_renders_as_the_only_entry(self):
        spec = render_route("dashboard.example.com")["spec"]
        self.assertEqual(spec["hostnames"], ["dashboard.example.com"])

    def test_default_hostname_is_unchanged(self):
        spec = render_route(None)["spec"]
        self.assertEqual(spec["hostnames"], ["semantic-router-dashboard.local"])

    def parent_ref_of(self, rendered: str) -> dict:
        return yaml.safe_load(rendered)["spec"]["parentRefs"][0]

    def test_numeric_and_boolean_like_parent_ref_values_stay_strings(self):
        rendered = render_route_with_parent_ref(
            {"name": "1234", "namespace": "no", "sectionName": "on"}
        )
        parent_ref = self.parent_ref_of(rendered)
        for field, want in (
            ("name", "1234"),
            ("namespace", "no"),
            ("sectionName", "on"),
        ):
            with self.subTest(field=field):
                self.assertIsInstance(parent_ref[field], str)
                self.assertEqual(parent_ref[field], want)
                self.assertIn(f'{field}: "{want}"', rendered)

    def test_ordinary_parent_ref_values_are_unchanged(self):
        rendered = render_route_with_parent_ref(
            {
                "name": "example-gateway",
                "namespace": "gateway-system",
                "sectionName": "https",
            }
        )
        self.assertEqual(
            self.parent_ref_of(rendered),
            {
                "name": "example-gateway",
                "namespace": "gateway-system",
                "sectionName": "https",
            },
        )

    def test_omitted_section_name_is_not_rendered(self):
        for parent_ref in (
            {"name": "example-gateway", "namespace": "default"},
            {"name": "example-gateway", "namespace": "default", "sectionName": ""},
        ):
            with self.subTest(parent_ref=parent_ref):
                rendered = render_route_with_parent_ref(parent_ref)
                self.assertNotIn("sectionName", rendered)
                self.assertEqual(
                    self.parent_ref_of(rendered),
                    {"name": "example-gateway", "namespace": "default"},
                )

    def test_empty_namespace_is_not_rendered(self):
        for parent_ref in (
            {"name": "example-gateway"},
            {"name": "example-gateway", "namespace": ""},
        ):
            with self.subTest(parent_ref=parent_ref):
                rendered = render_route_with_parent_ref(parent_ref)
                self.assertNotIn("namespace", rendered.split("parentRefs:", 1)[1])
                self.assertEqual(
                    self.parent_ref_of(rendered),
                    {"name": "example-gateway"},
                )

    def test_set_namespace_is_rendered_quoted(self):
        for namespace in ("gateway-system", "no", "1234"):
            with self.subTest(namespace=namespace):
                rendered = render_route_with_parent_ref(
                    {"name": "example-gateway", "namespace": namespace}
                )
                self.assertIn(f'namespace: "{namespace}"', rendered)
                parent_ref = self.parent_ref_of(rendered)
                self.assertIsInstance(parent_ref["namespace"], str)
                self.assertEqual(parent_ref["namespace"], namespace)


if __name__ == "__main__":
    unittest.main()
