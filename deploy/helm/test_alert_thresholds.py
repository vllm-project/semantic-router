"""Helm-gate contracts for the PrometheusRule alert thresholds (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"

# Alert name -> (threshold key, comparison, chart default).
ALERTS = {
    "HighRequestErrorRate": ("requestErrorRate", ">", 0.05),
    "HighCompletionLatencyP95": ("completionLatencyP95Seconds", ">", 30),
    "HighFirstResponseObservationP95": ("firstResponseObservationP95Seconds", ">", 5),
    "HighResponseDurationPerOutputTokenP95": (
        "responseDurationPerOutputTokenP95Seconds",
        ">",
        0.25,
    ),
    "HighRoutingLatencyP95": ("routingLatencyP95Seconds", ">", 0.1),
    "HighInflightRequests": ("inflightRequests", ">", 50),
    "LowCacheHitRate": ("cacheHitRate", "<", 0.2),
}


def alert_exprs(thresholds: dict | None) -> dict[str, str]:
    alerts: dict = {"enabled": True}
    if thresholds is not None:
        alerts["thresholds"] = thresholds
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(
            yaml.safe_dump({"observability": {"alerts": alerts}}), encoding="utf-8"
        )
        result = subprocess.run(
            [
                "helm",
                "template",
                "alerts",
                str(CHART),
                "--show-only",
                "templates/prometheus-rule.yaml",
                "-f",
                str(values_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    rule = yaml.safe_load(result.stdout)
    return {
        item["alert"]: item["expr"]
        for group in rule["spec"]["groups"]
        for item in group["rules"]
    }


class AlertThresholdsTest(unittest.TestCase):
    def assert_thresholds(self, exprs: dict[str, str], expected: dict) -> None:
        self.assertEqual(set(exprs), set(ALERTS))
        for alert, (key, comparison, _) in ALERTS.items():
            with self.subTest(alert=alert):
                self.assertIn(f" {comparison} {expected[key]}\n", exprs[alert])

    def test_zero_thresholds_are_kept(self):
        zeros = {key: 0 for key, _, _ in ALERTS.values()}
        self.assert_thresholds(alert_exprs(zeros), zeros)

    def test_chart_defaults_are_rendered(self):
        defaults = {key: default for key, _, default in ALERTS.values()}
        self.assert_thresholds(alert_exprs(None), defaults)

    def test_custom_thresholds_are_rendered(self):
        custom = {
            "requestErrorRate": 0.01,
            "completionLatencyP95Seconds": 12,
            "firstResponseObservationP95Seconds": 2,
            "responseDurationPerOutputTokenP95Seconds": 0.5,
            "routingLatencyP95Seconds": 0.05,
            "inflightRequests": 7,
            "cacheHitRate": 0.6,
        }
        self.assert_thresholds(alert_exprs(custom), custom)


if __name__ == "__main__":
    unittest.main()
