"""Helm-gate contracts for the release-unique cluster RBAC names (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"
RELEASE = "audit"


def render(
    namespace: str, values: dict | None = None, release: str = RELEASE
) -> list[dict]:
    with tempfile.TemporaryDirectory() as workspace:
        values_path = Path(workspace) / "values.yaml"
        values_path.write_text(yaml.safe_dump(values or {}), encoding="utf-8")
        result = subprocess.run(
            [
                "helm",
                "template",
                release,
                str(CHART),
                "--namespace",
                namespace,
                "-f",
                str(values_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def cluster_roles(documents: list[dict]) -> dict[str, dict]:
    return {
        doc["metadata"]["name"]: doc
        for doc in documents
        if doc["kind"] == "ClusterRole"
    }


def cluster_role_bindings(documents: list[dict]) -> dict[str, dict]:
    return {
        doc["metadata"]["name"]: doc
        for doc in documents
        if doc["kind"] == "ClusterRoleBinding"
    }


class ClusterRBACTest(unittest.TestCase):
    def test_same_release_name_in_two_namespaces_yields_distinct_objects(self) -> None:
        east = cluster_roles(render("router-east"))
        west = cluster_roles(render("router-west"))
        self.assertEqual(list(east), ["audit-semantic-router.router-east"])
        self.assertEqual(list(west), ["audit-semantic-router.router-west"])
        self.assertEqual(
            list(cluster_role_bindings(render("router-east"))),
            ["audit-semantic-router.router-east"],
        )
        self.assertEqual(
            list(cluster_role_bindings(render("router-west"))),
            ["audit-semantic-router.router-west"],
        )

    def test_a_release_and_namespace_pair_that_reads_the_same_stays_distinct(
        self,
    ) -> None:
        """Release "semantic-router" in namespace "west-blue" must render a
        different ClusterRole name from release "semantic-router-west" in
        namespace "blue": a dash join collapsed both to the same string,
        so the second install claimed the first one's cluster objects."""
        west_blue = cluster_roles(render("west-blue", release="semantic-router"))
        blue = cluster_roles(render("blue", release="semantic-router-west"))
        [from_west_blue] = list(west_blue)
        [from_blue] = list(blue)
        self.assertEqual(from_west_blue, "semantic-router.west-blue")
        self.assertEqual(from_blue, "semantic-router-west.blue")
        self.assertNotEqual(from_west_blue, from_blue)
        self.assertEqual(
            list(cluster_role_bindings(render("west-blue", release="semantic-router"))),
            [from_west_blue],
        )
        self.assertEqual(
            list(cluster_role_bindings(render("blue", release="semantic-router-west"))),
            [from_blue],
        )

    def test_a_crafted_namespace_cannot_land_on_a_verbatim_name(self) -> None:
        """Release "semantic-router" with a long namespace shortens the name,
        so a crafted namespace could previously render the exact string that
        a verbatim join produces: the shortened form never contains a dot
        while the verbatim form always does, so the two forms stay apart."""
        shortened = cluster_roles(
            render(
                "router-production-blue-canary-region-us-west-primary",
                release="semantic-router",
            )
        )
        verbatim = cluster_roles(
            render(
                "router-production-blue-canary-region-u-efa4b20d",
                release="semantic-router",
            )
        )
        [shortened_name] = list(shortened)
        [verbatim_name] = list(verbatim)
        self.assertNotEqual(shortened_name, verbatim_name)
        self.assertIn(".", verbatim_name)
        self.assertNotIn(".", shortened_name)
        for rendered in (shortened_name, verbatim_name):
            self.assertLessEqual(len(rendered), 63)
        self.assertEqual(
            list(
                cluster_role_bindings(
                    render(
                        "router-production-blue-canary-region-us-west-primary",
                        release="semantic-router",
                    )
                )
            ),
            [shortened_name],
        )
        self.assertEqual(
            list(
                cluster_role_bindings(
                    render(
                        "router-production-blue-canary-region-u-efa4b20d",
                        release="semantic-router",
                    )
                )
            ),
            [verbatim_name],
        )

    def test_a_long_release_name_keeps_two_namespaces_distinct(self) -> None:
        name = "team-a-model-routing-integration-stage1"
        east = cluster_roles(render("router-east", release=name))
        west = cluster_roles(render("router-west", release=name))
        [east_name] = list(east)
        [west_name] = list(west)
        self.assertNotEqual(east_name, west_name)
        for rendered in (east_name, west_name):
            self.assertLessEqual(len(rendered), 63)
            self.assertRegex(rendered, r"-[0-9a-f]{8}$")
            self.assertNotIn(".", rendered)
        self.assertEqual(
            list(cluster_role_bindings(render("router-east", release=name))),
            [east_name],
        )
        self.assertEqual(
            list(cluster_role_bindings(render("router-west", release=name))),
            [west_name],
        )

    def test_the_binding_points_at_the_matching_role_and_service_account(self) -> None:
        for namespace in ("router-east", "router-west"):
            documents = render(namespace)
            [binding] = cluster_role_bindings(documents).values()
            [role] = cluster_roles(documents).values()
            self.assertEqual(
                binding["roleRef"],
                {
                    "apiGroup": "rbac.authorization.k8s.io",
                    "kind": "ClusterRole",
                    "name": role["metadata"]["name"],
                },
            )
            self.assertEqual(
                binding["subjects"],
                [
                    {
                        "kind": "ServiceAccount",
                        "name": "audit-semantic-router",
                        "namespace": namespace,
                    }
                ],
            )

    def test_a_fullname_override_still_carries_the_release_namespace(self) -> None:
        documents = render("router-east", values={"fullnameOverride": "audit"})
        [role] = cluster_roles(documents).values()
        [binding] = cluster_role_bindings(documents).values()
        self.assertEqual(role["metadata"]["name"], "audit.router-east")
        self.assertEqual(binding["metadata"]["name"], "audit.router-east")

    def test_rbac_create_false_renders_no_cluster_objects(self) -> None:
        documents = render("router-east", values={"rbac": {"create": False}})
        self.assertEqual(cluster_roles(documents), {})
        self.assertEqual(cluster_role_bindings(documents), {})


if __name__ == "__main__":
    unittest.main()
