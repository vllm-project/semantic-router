"""Helm-gate contract: the bundled Prometheus labels Router metrics job="semantic-router" (offline)."""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml
from test_metrics_scrape import METRICS_SERVICE, bundled_prometheus, rendered_services

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "scrapejob"
ROUTER_JOB = "semantic-router"
ENDPOINTS_JOB = "kubernetes-service-endpoints"


def rendered_scrape_job(name: str) -> dict:
    values = bundled_prometheus(True)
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
                "charts/prometheus/templates/cm.yaml",
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    configmap = yaml.safe_load(result.stdout)
    config = yaml.safe_load(configmap["data"]["prometheus.yml"])
    return next(job for job in config["scrape_configs"] if job["job_name"] == name)


def relabel(rules: list[dict], labels: dict[str, str]) -> dict[str, str]:
    labels = dict(labels)
    for rule in rules:
        action = rule.get("action", "replace")
        value = rule.get("separator", ";").join(
            labels.get(source, "") for source in rule.get("source_labels", [])
        )
        regex = rule.get("regex", "(.*)")
        if isinstance(regex, bool):
            # The subchart writes `regex: true`, which YAML reads as a bool.
            regex = str(regex).lower()
        match = re.fullmatch(regex, value)
        if action == "keep" and not match:
            return {}
        if action == "drop" and match:
            return {}
        if action == "replace" and match:
            replacement = match.expand(rule.get("replacement", "$1").replace("$", "\\"))
            labels[rule["target_label"]] = replacement
    return labels


def scraped_labels(service_labels: dict[str, str]) -> dict[str, str]:
    job = rendered_scrape_job(ENDPOINTS_JOB)
    labels = {"job": ENDPOINTS_JOB}
    labels["__meta_kubernetes_service_annotation_prometheus_io_scrape"] = "true"
    for key, value in service_labels.items():
        labels[f"__meta_kubernetes_service_label_{key}"] = value
    return relabel(job["relabel_configs"], labels)


class MetricsScrapeJobTest(unittest.TestCase):
    def test_router_metrics_service_gets_the_router_job(self):
        service = rendered_services(bundled_prometheus(True))[METRICS_SERVICE]
        labels = scraped_labels(service["metadata"]["labels"])
        self.assertEqual(labels["job"], ROUTER_JOB)

    def test_other_annotated_services_keep_the_endpoints_job(self):
        labels = scraped_labels({"app": "other", "service": "metrics"})
        self.assertEqual(labels["job"], ENDPOINTS_JOB)


if __name__ == "__main__":
    unittest.main()
