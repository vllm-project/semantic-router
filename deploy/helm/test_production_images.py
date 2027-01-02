"""Render the production profile and simulate its install without a cluster."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy/helm/semantic-router"

FAKE_HELM = """#!/usr/bin/env bash
case "$1" in
  template)
    printf '%s\\n' "$@" > "$PREFLIGHT_ARGS"
    exec "$REAL_HELM" "$@" ;;
  list|status) exit 0 ;;
  install)
    printf '%s\\n' "$@" > "$INSTALL_ARGS"
    shift; exec "$REAL_HELM" template "$@" > "$INSTALL_MANIFEST" ;;
  *) exit 1 ;;
esac
"""
FAKE_KUBECTL = """#!/usr/bin/env bash
echo "$*" >> "$KUBECTL_CALLS"
"""


class ProductionImageTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name)
        self.tools_bin = work / "bin"
        self.tools_bin.mkdir()
        self.chart = work / "chart"
        # The guard and both Deployments are in the parent chart. This fixture
        # renders them without downloading unrelated dependency charts.
        shutil.copytree(
            CHART, self.chart, ignore=shutil.ignore_patterns("charts", "Chart.lock")
        )
        self.chart_metadata = yaml.safe_load((self.chart / "Chart.yaml").read_text())
        self.chart_metadata.pop("dependencies", None)
        self.set_app_version("latest")

        self.manifest = work / "installed.yaml"
        self.preflight_args = work / "preflight-args.txt"
        self.install_args = work / "install-args.txt"
        self.kube_calls = work / "kubectl.log"
        for name, contents in (("helm", FAKE_HELM), ("kubectl", FAKE_KUBECTL)):
            executable = self.tools_bin / name
            executable.write_text(contents)
            executable.chmod(0o755)
        real_helm = shutil.which("helm")
        if real_helm is None:
            self.fail("helm is required for production image rendering")
        self.env = {
            **os.environ,
            "REAL_HELM": real_helm,
            "INSTALL_MANIFEST": str(self.manifest),
            "PREFLIGHT_ARGS": str(self.preflight_args),
            "INSTALL_ARGS": str(self.install_args),
            "KUBECTL_CALLS": str(self.kube_calls),
            "MAKEFLAGS": "",
        }

    def set_app_version(self, tag: str) -> None:
        self.chart_metadata["appVersion"] = tag
        (self.chart / "Chart.yaml").write_text(yaml.safe_dump(self.chart_metadata))

    def install(self, overrides: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "make",
                "helm-prod",
                f"TOOLS_BIN_DIR={self.tools_bin}",
                f"HELM_CHART_PATH={self.chart}",
                f"HELM_SET_VALUES={overrides}",
            ],
            cwd=ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def assert_images(self, router_tag: str, dashboard_tag: str) -> None:
        images = self.rendered_images()
        self.assertTrue(images["semantic-router"].endswith(f":{router_tag}"), images)
        self.assertTrue(images["dashboard"].endswith(f":{dashboard_tag}"), images)

    def rendered_images(self) -> dict[str, str]:
        return {
            container["name"]: container["image"]
            for doc in yaml.safe_load_all(self.manifest.read_text())
            if doc and doc["kind"] == "Deployment"
            for container in doc["spec"]["template"]["spec"]["containers"]
        }

    def test_rejects_before_installing_if_either_tag_is_unpinned(self) -> None:
        for overrides in (
            "",
            "image.tag=v0.4.0",
            "dashboard.image.tag=v0.4.0",
            "image.tag=v0.4.0,safetyGuards.requirePinnedImages=false",
            'image.tag=v0.4.0,podAnnotations.note="hello world"',
            'image.tag=v0.4.0,podAnnotations.note="hello world",'
            "safetyGuards.requirePinnedImages=false",
        ):
            with self.subTest(overrides=overrides):
                result = self.install(overrides)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(
                    "production requires pinned Router and Dashboard image tags",
                    result.stderr,
                )
                self.assertFalse(self.kube_calls.exists())
                self.assertFalse(self.manifest.exists())

    def test_installs_with_both_pinned_tags(self) -> None:
        result = self.install("image.tag=v0.4.0,dashboard.image.tag=v0.4.1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_images("v0.4.0", "v0.4.1")

    def test_installs_with_both_pinned_digests(self) -> None:
        router = "sha256:" + "a" * 64
        dashboard = "sha256:" + "b" * 64
        result = self.install(
            f"image.digest={router},dashboard.image.digest={dashboard}"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.rendered_images(),
            {
                "semantic-router": f"ghcr.io/vllm-project/semantic-router/vllm-sr@{router}",
                "dashboard": f"ghcr.io/vllm-project/semantic-router/dashboard@{dashboard}",
            },
        )

    def test_accepts_operator_style_repository_digest(self) -> None:
        router = "sha256:" + "a" * 64
        dashboard = "sha256:" + "b" * 64
        result = self.install(
            f"image.repository=ghcr.io/example/router@{router},"
            f"dashboard.image.repository=ghcr.io/example/dashboard@{dashboard}"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.rendered_images(),
            {
                "semantic-router": f"ghcr.io/example/router@{router}",
                "dashboard": f"ghcr.io/example/dashboard@{dashboard}",
            },
        )

    def test_allows_a_digest_for_one_image_and_a_pinned_tag_for_the_other(self) -> None:
        router = "sha256:" + "a" * 64
        result = self.install(f"image.digest={router},dashboard.image.tag=v0.5.0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.rendered_images(),
            {
                "semantic-router": f"ghcr.io/vllm-project/semantic-router/vllm-sr@{router}",
                "dashboard": "ghcr.io/vllm-project/semantic-router/dashboard:v0.5.0",
            },
        )

    def test_rejects_malformed_or_ambiguous_digest_values_before_install(self) -> None:
        digest = "sha256:" + "a" * 64
        for overrides in (
            "image.digest=sha256:abc,dashboard.image.tag=v0.5.0",
            "image.tag=v0.5.0,image.digest=" + digest + ",dashboard.image.tag=v0.5.0",
            "image.digest=" + digest + ",dashboard.image.digest=sha256:ABC",
            "image.repository=ghcr.io/example/router@sha256:abc,dashboard.image.tag=v0.5.0",
            "image.repository=ghcr.io/example/router@"
            + digest
            + ",image.tag=v0.5.0,dashboard.image.tag=v0.5.0",
            "image.repository=ghcr.io/example/router@"
            + digest
            + ",image.digest="
            + digest
            + ",dashboard.image.tag=v0.5.0",
        ):
            with self.subTest(overrides=overrides):
                result = self.install(overrides)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse(self.kube_calls.exists())
                self.assertFalse(self.manifest.exists())

    def test_preserves_quoted_spaces_in_preflight_and_install(self) -> None:
        for quoted_value in ('"hello world"', "'hello world'"):
            with self.subTest(quoted_value=quoted_value):
                result = self.install(
                    "image.tag=v0.4.0,dashboard.image.tag=v0.4.1,"
                    f"podAnnotations.note={quoted_value}"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_images("v0.4.0", "v0.4.1")
                router = next(
                    doc
                    for doc in yaml.safe_load_all(self.manifest.read_text())
                    if doc
                    and doc["kind"] == "Deployment"
                    and doc["metadata"]["name"] == "semantic-router"
                )
                self.assertEqual(
                    router["spec"]["template"]["metadata"]["annotations"]["note"],
                    "hello world",
                )
                preflight_args = self.preflight_args.read_text().splitlines()
                install_args = self.install_args.read_text().splitlines()
                self.assertEqual(
                    preflight_args[1:], install_args[1 : install_args.index("--wait")]
                )
                self.assertEqual(
                    [
                        preflight_args[index + 1]
                        for index, arg in enumerate(preflight_args)
                        if arg == "--set"
                    ],
                    [
                        "image.tag=v0.4.0,dashboard.image.tag=v0.4.1,"
                        "podAnnotations.note=hello world",
                        "safetyGuards.requirePinnedImages=true",
                    ],
                )

    def test_versioned_chart_supplies_both_tags(self) -> None:
        self.set_app_version("v0.4.0")
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_images("v0.4.0", "v0.4.0")

    def test_explicit_latest_overrides_a_versioned_default(self) -> None:
        self.set_app_version("v0.4.0")
        result = self.install("image.tag=latest")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('image.tag resolves to "latest"', result.stderr)
        self.assertFalse(self.manifest.exists())
