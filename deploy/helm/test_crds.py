"""Helm-gate contracts for the CRDs the chart ships (offline)."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"
CHART_CRDS = CHART / "crds"
KUBERNETES_CRDS = ROOT / "deploy" / "kubernetes" / "crds"
KINDS = {"IntelligentPool", "IntelligentRoute"}


def crd_files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.glob("*.yaml"))}


class ChartCRDTest(unittest.TestCase):
    def test_chart_crds_match_the_kubernetes_manifests(self):
        # Helm never upgrades crds/, so the upgrade runbook applies them by
        # hand; both copies must carry the same schema.
        chart = crd_files(CHART_CRDS)
        manifests = crd_files(KUBERNETES_CRDS)
        self.assertEqual(chart.keys(), manifests.keys())
        for name, content in manifests.items():
            self.assertEqual(
                chart[name],
                content,
                f"{name} differs; run 'make generate-crd' and commit both copies",
            )

    def test_helm_show_crds_returns_every_router_crd(self):
        # The upgrade runbook pipes `helm show crds` into kubectl apply.
        result = subprocess.run(
            ["helm", "show", "crds", str(CHART)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        shown = [doc for doc in yaml.safe_load_all(result.stdout) if doc]
        self.assertEqual({doc["spec"]["names"]["kind"] for doc in shown}, KINDS)
        files = [yaml.safe_load(content) for content in crd_files(CHART_CRDS).values()]
        self.assertCountEqual(shown, files)

    def test_make_upgrade_applies_crds_before_helm_upgrade(self):
        result = subprocess.run(
            ["make", "-n", "helm-upgrade-version", "CHART_VERSION=1.2.3"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        lines = result.stdout.splitlines()
        apply = next(i for i, line in enumerate(lines) if "helm show crds" in line)
        upgrade = next(i for i, line in enumerate(lines) if "helm upgrade" in line)
        self.assertLess(apply, upgrade)
        self.assertIn('--version "1.2.3"', lines[apply])


if __name__ == "__main__":
    unittest.main()
