"""Helm-gate contracts for the length of the chart's Service names (offline)."""

from __future__ import annotations

import hashlib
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


def name_hash(name: str) -> str:
    """The 8 characters of sha256 the chart adds to a shortened name."""
    return hashlib.sha256(name.encode()).hexdigest()[:8]


def metrics(enabled: bool) -> dict:
    return {"service": {"metrics": {"enabled": enabled}}}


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
        # Shortening for -metrics keeps 46 characters, which end in a dash here.
        override = "a" * 45 + "-" + "b" * 17
        names = service_names(render("demo", {"fullnameOverride": override}))
        self.assertIn(f"{'a' * 45}-{name_hash(override + '-metrics')}-metrics", names)

    def test_shortened_name_cannot_take_the_primary_service_name(self):
        # A valid fullname that ends in a suffix: shortening "<fullname>-metrics"
        # without a hash produced the fullname itself.
        override = "a" * 55 + "-metrics"
        before = service_names(
            render("demo", {"fullnameOverride": override, **metrics(False)})
        )
        self.assertEqual(before, [override])
        # An existing release that turns metrics on during an upgrade.
        values = {**EVERY_SERVICE, "fullnameOverride": override, **metrics(True)}
        after = service_names(render("demo", values))
        self.assertIn(override, after)
        self.assertEqual(len(after), len(set(after)), after)
        for name in after:
            self.assertLessEqual(len(name), LIMIT, name)
        self.assertIn(f"{'a' * 46}-{name_hash(override + '-metrics')}-metrics", after)

    def test_shortened_names_differ_between_releases(self):
        # Two releases in one namespace whose fullnames differ only past the
        # part a shortened name keeps: the hash keeps their Services apart.
        names = [
            set(
                service_names(
                    render(release, {**EVERY_SERVICE, "fullnameOverride": override})
                )
            )
            for release, override in (
                ("one", "f" * 60 + "one"),
                ("two", "f" * 60 + "two"),
            )
        ]
        self.assertFalse(names[0] & names[1], names[0] & names[1])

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
