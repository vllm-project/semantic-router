"""Helm-gate contracts for the Router dashboard the Dashboard links to (offline)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy/helm/semantic-router"
CHART_DASHBOARD = CHART / "dashboards/llm-router-dashboard.json"
SERVE_DASHBOARD = ROOT / "src/vllm-sr/cli/templates/llm-router-dashboard.serve.json"
FRONTEND_QUERIES = ROOT / "dashboard/frontend/src/pages/metricsQueries.ts"


def linked_uid() -> str:
    match = re.search(
        r"GRAFANA_DASHBOARD_UID = '([^']+)'", FRONTEND_QUERIES.read_text()
    )
    assert match, "GRAFANA_DASHBOARD_UID not found in metricsQueries.ts"
    return match.group(1)


def render(values: dict) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "values.yaml"
        path.write_text(yaml.safe_dump(values))
        result = subprocess.run(
            ["helm", "template", "dash", str(CHART), "-f", str(path)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def dashboard_configmaps(docs: list[dict]) -> list[dict]:
    return [
        doc
        for doc in docs
        if doc["kind"] == "ConfigMap"
        and doc["metadata"].get("labels", {}).get("grafana_dashboard") == "1"
    ]


class HelmGrafanaDashboardTests(unittest.TestCase):
    def test_chart_copy_matches_the_serve_dashboard(self) -> None:
        # Helm can't read files outside the chart, so it ships a copy. Regenerate
        # with src/vllm-sr/cli/templates/generate_dashboard.py and copy it over.
        self.assertEqual(
            CHART_DASHBOARD.read_bytes(),
            SERVE_DASHBOARD.read_bytes(),
            f"{CHART_DASHBOARD.relative_to(ROOT)} is out of sync with "
            f"{SERVE_DASHBOARD.relative_to(ROOT)}",
        )

    def test_bundled_grafana_provisions_the_linked_dashboard(self) -> None:
        docs = render(
            {
                "dashboard": {"enabled": True, "persistence": {"enabled": False}},
                "dependencies": {
                    "observability": {
                        "prometheus": {"enabled": True},
                        "grafana": {"enabled": True},
                    }
                },
            }
        )
        configmaps = dashboard_configmaps(docs)
        self.assertEqual(
            len(configmaps), 1, [c["metadata"]["name"] for c in configmaps]
        )
        [raw] = configmaps[0]["data"].values()
        self.assertEqual(json.loads(raw)["uid"], linked_uid())

        grafana = next(
            doc
            for doc in docs
            if doc["kind"] == "Deployment" and doc["metadata"]["name"] == "dash-grafana"
        )
        sidecar = next(
            container
            for container in grafana["spec"]["template"]["spec"]["containers"]
            if container["name"] == "grafana-sc-dashboard"
        )
        env = {item["name"]: item.get("value") for item in sidecar["env"]}
        self.assertEqual(env["LABEL"], "grafana_dashboard")

    def test_no_dashboard_without_grafana(self) -> None:
        self.assertEqual(dashboard_configmaps(render({})), [])


class StaticGrafanaDashboardUidTests(unittest.TestCase):
    def test_static_dashboards_use_the_linked_uid(self) -> None:
        for platform in ("kubernetes", "openshift"):
            with self.subTest(platform=platform):
                path = (
                    ROOT
                    / "deploy"
                    / platform
                    / "observability/grafana/configmap-dashboard.yaml"
                )
                configmap = yaml.safe_load(path.read_text())
                uids = [json.loads(raw)["uid"] for raw in configmap["data"].values()]
                self.assertEqual(uids, [linked_uid()])


if __name__ == "__main__":
    unittest.main()
