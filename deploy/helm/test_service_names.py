"""Helm-gate contracts for the length of the chart's Service names (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
# Kubernetes Service names are DNS labels: at most 63 characters.
LIMIT = 63
# The longest release name Helm accepts.
LONGEST_RELEASE = "r" * 52 + "x"
EVERY_SERVICE = {"gateway": {"mode": "extproc"}, "dashboard": {"enabled": True}}


def render(release: str, values: dict) -> list[dict]:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(
            ["helm", "template", release, str(CHART), "-f", str(values_file)],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def service_names(docs: list[dict]) -> list[str]:
    return [doc["metadata"]["name"] for doc in docs if doc.get("kind") == "Service"]


def named(docs: list[dict], kind: str, suffix: str) -> dict:
    matches = [
        doc
        for doc in docs
        if doc.get("kind") == kind and doc["metadata"]["name"].endswith(suffix)
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind} ending in {suffix}, got {matches}")
    return matches[0]


class ServiceNamesTest(unittest.TestCase):
    def test_release_names_from_the_issue_install_every_service(self):
        # Each release name produced a 64-character Service before the fix.
        cases = (
            ("team-a-model-routing-integration-staging", {}, "-metrics"),
            (
                "team-b-model-routing-integration-stage1",
                {"gateway": {"mode": "extproc"}},
                "-headless",
            ),
            (
                "team-c-model-routing-integration-stage",
                {"dashboard": {"enabled": True}},
                "-dashboard",
            ),
        )
        for release, values, suffix in cases:
            with self.subTest(release=release, suffix=suffix):
                names = service_names(render(release, values))
                self.assertTrue(any(name.endswith(suffix) for name in names), names)
                for name in names:
                    self.assertLessEqual(len(name), LIMIT, name)

    def test_names_that_already_fit_are_unchanged(self):
        # An upgrade must not rename a Service that installs today: Kubernetes
        # would replace it, and whatever reaches it by name would break.
        for suffix in ("-metrics", "-headless", "-dashboard"):
            # A short name, and the longest release whose name is exactly 63.
            longest = "x" * (LIMIT - len("-semantic-router") - len(suffix))
            for release in ("demo", longest):
                expected = f"{release}-semantic-router{suffix}"
                with self.subTest(name=expected, length=len(expected)):
                    names = service_names(render(release, EVERY_SERVICE))
                    self.assertIn(expected, names)
        self.assertEqual(len(f"{longest}-semantic-router-dashboard"), LIMIT)

    def test_longest_release_name_fits_every_service(self):
        names = service_names(render(LONGEST_RELEASE, EVERY_SERVICE))
        self.assertEqual(len(names), len(set(names)), names)
        for suffix in ("-metrics", "-headless", "-dashboard"):
            with self.subTest(suffix=suffix):
                matches = [name for name in names if name.endswith(suffix)]
                self.assertEqual(len(matches), 1, names)
                self.assertLessEqual(len(matches[0]), LIMIT, matches[0])

    def test_release_named_after_the_chart_keeps_its_names(self):
        # A release that contains the chart name is the fullname on its own, and
        # Helm's 53-character release limit leaves room for every suffix.
        release = "semantic-router-" + "x" * 37
        names = service_names(render(release, EVERY_SERVICE))
        for suffix in ("-metrics", "-headless", "-dashboard"):
            with self.subTest(suffix=suffix):
                self.assertIn(f"{release}{suffix}", names)

    def test_name_override_fits_every_service(self):
        # nameOverride replaces "semantic-router" in the fullname.
        values = {**EVERY_SERVICE, "nameOverride": "n" * 60}
        names = service_names(render("demo", values))
        for suffix in ("-metrics", "-headless", "-dashboard"):
            with self.subTest(suffix=suffix):
                matches = [name for name in names if name.endswith(suffix)]
                self.assertEqual(len(matches), 1, names)
                self.assertLessEqual(len(matches[0]), LIMIT, matches[0])

    def test_shortened_name_drops_a_dash_left_at_the_cut(self):
        # Shortening for -metrics keeps 55 characters, which end in a dash here.
        override = "a" * 54 + "-" + "b" * 8
        names = service_names(render("demo", {"fullnameOverride": override}))
        self.assertIn("a" * 54 + "-metrics", names)

    def test_references_reach_the_shortened_services(self):
        docs = render(
            LONGEST_RELEASE,
            {"dashboard": {"enabled": True, "httpRoute": {"enabled": True}}},
        )
        metrics = named(docs, "Service", "-metrics")["metadata"]["name"]
        dashboard = named(docs, "Service", "-dashboard")["metadata"]["name"]

        deployment = named(docs, "Deployment", "-dashboard")
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item.get("value") for item in container["env"]}
        self.assertEqual(urlparse(env["TARGET_ROUTER_METRICS_URL"]).hostname, metrics)

        rules = named(docs, "HTTPRoute", "-dashboard")["spec"]["rules"]
        backends = [ref["name"] for rule in rules for ref in rule["backendRefs"]]
        self.assertEqual(backends, [dashboard])


if __name__ == "__main__":
    unittest.main()
