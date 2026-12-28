"""Helm-gate contracts for how the bundled Prometheus finds the Router metrics (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "scrape"
METRICS_SERVICE = f"{RELEASE}-semantic-router-metrics"
SCRAPE_ANNOTATION = "prometheus.io/scrape"


def rendered_services(values: dict) -> dict[str, dict]:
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
                "templates/service.yaml",
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return {
        doc["metadata"]["name"]: doc
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict) and doc.get("kind") == "Service"
    }


def bundled_prometheus(enabled: bool) -> dict:
    return {"dependencies": {"observability": {"prometheus": {"enabled": enabled}}}}


class MetricsScrapeTest(unittest.TestCase):
    def test_bundled_prometheus_scrapes_only_the_metrics_service(self):
        services = rendered_services(bundled_prometheus(True))
        self.assertIn(METRICS_SERVICE, services)
        for name, service in services.items():
            annotations = service["metadata"].get("annotations") or {}
            with self.subTest(service=name):
                if name == METRICS_SERVICE:
                    self.assertEqual(annotations, {SCRAPE_ANNOTATION: "true"})
                else:
                    self.assertNotIn(SCRAPE_ANNOTATION, annotations)

    def test_metrics_service_exposes_only_the_metrics_port(self):
        # Without a prometheus.io/port annotation every Service port is scraped.
        service = rendered_services(bundled_prometheus(True))[METRICS_SERVICE]
        self.assertEqual(
            [port["name"] for port in service["spec"]["ports"]], ["metrics"]
        )

    def test_no_scrape_annotation_without_the_bundled_prometheus(self):
        for name, service in rendered_services(bundled_prometheus(False)).items():
            with self.subTest(service=name):
                self.assertNotIn("annotations", service["metadata"])


if __name__ == "__main__":
    unittest.main()
