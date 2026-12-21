from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "release"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "catalog"))
sys.path.insert(0, str(REPO_ROOT / "src" / "vllm-sr"))

import generate_model_catalog  # noqa: E402
import snapshot_model_catalog as snapshot  # noqa: E402
from cli.model_bundle import MODEL_BUNDLE_FILES, model_bundle_digest  # noqa: E402


def git(repo: Path, *args: str) -> str:
    """Run git in a test repository without the user's global or system config,
    whose tag or commit signing would change what these commands do."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Catalog Test",
            "GIT_AUTHOR_EMAIL": "catalog@example.invalid",
            "GIT_COMMITTER_NAME": "Catalog Test",
            "GIT_COMMITTER_EMAIL": "catalog@example.invalid",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()


class ModelCatalogSnapshotTests(unittest.TestCase):
    def _built_in_root(self, temporary: str) -> Path:
        root = Path(temporary) / "built-in"
        generate_model_catalog.write_cli_catalog(root / "latest")
        return root

    def test_snapshot_is_a_release_bound_exact_five_projection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._built_in_root(temporary)

            destination = snapshot.create_release_snapshot(root, "v9.8")

            self.assertEqual(snapshot.release_snapshot_errors(root, "v9.8"), [])
            catalog = yaml.safe_load(
                (destination / "catalog.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(catalog["channel"], "release")
            self.assertEqual(catalog["release"], "v9.8")
            self.assertEqual(catalog["catalog_version"], "v9.8")
            bundle = destination / "software-engineering"
            self.assertEqual(
                sorted(path.name for path in bundle.iterdir()),
                sorted(MODEL_BUNDLE_FILES),
            )
            digests = {
                asset["id"]: model_bundle_digest(destination / asset["bundle"])
                for asset in catalog["assets"]
            }
            self.assertEqual(
                {asset["id"]: asset["sha256"] for asset in catalog["assets"]}, digests
            )
            self.assertTrue(
                all(
                    model["verification"]["asset_sha256"] == digests[model["asset"]]
                    for model in catalog["models"]
                    if model["kind"] == "virtual"
                )
            )
            self.assertTrue(
                all(
                    "asset_sha256" not in model["verification"]
                    for model in catalog["models"]
                    if model["kind"] == "physical"
                )
            )
            probes = (bundle / "probes.yaml").read_text(encoding="utf-8")
            self.assertIn(
                "config/recipes/built-in/v9.8/software-engineering/config.yaml", probes
            )
            self.assertNotIn(
                "config/recipes/built-in/latest/software-engineering/config.yaml",
                probes,
            )
            metadata_text = (bundle / "metadata.yaml").read_text(encoding="utf-8")
            metadata = yaml.safe_load(metadata_text)
            self.assertTrue(
                metadata["links"]["source"].endswith(
                    "/recipes/routing/software-engineering"
                )
            )
            for name in MODEL_BUNDLE_FILES:
                self.assertNotIn(
                    "config/recipes/built-in/latest/software-engineering",
                    (bundle / name).read_text(encoding="utf-8"),
                )

    def test_snapshot_refuses_to_overwrite_existing_release(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._built_in_root(temporary)
            destination = snapshot.create_release_snapshot(root, "v9.8")
            catalog_before = (destination / "catalog.yaml").read_bytes()

            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                snapshot.create_release_snapshot(root, "v9.8")

            self.assertEqual(
                (destination / "catalog.yaml").read_bytes(), catalog_before
            )

    def test_failed_snapshot_validation_cleans_staging_and_destination(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._built_in_root(temporary)
            with (
                mock.patch.object(
                    snapshot, "_release_tree_errors", return_value=["injected failure"]
                ),
                self.assertRaisesRegex(ValueError, "injected failure"),
            ):
                snapshot.create_release_snapshot(root, "v9.8")

            self.assertFalse((root / "v9.8").exists())
            self.assertEqual(
                [path.name for path in root.iterdir() if ".staging-" in path.name],
                [],
            )

    def test_snapshot_check_rejects_byte_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._built_in_root(temporary)
            destination = snapshot.create_release_snapshot(root, "v9.8")
            (destination / "software-engineering" / "README.md").write_text(
                "drift\n", encoding="utf-8"
            )

            errors = snapshot.release_snapshot_errors(root, "v9.8")

            self.assertEqual(
                errors,
                [
                    "release snapshot drifted from latest: software-engineering/README.md"
                ],
            )

    def test_published_tag_snapshot_is_immutable_but_new_version_is_allowed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary) / "repo"
            published_root = repo / "config" / "recipes" / "built-in" / "v9.8"
            published_root.mkdir(parents=True)
            (published_root / "catalog.yaml").write_bytes(b"published\n")
            git(repo, "init", "-q")
            git(repo, "add", "config/recipes/built-in/v9.8")
            git(repo, "commit", "-q", "-m", "publish snapshot")
            git(repo, "tag", "v9.8.0")
            base_ref = git(repo, "rev-parse", "HEAD")
            built_in_root = repo / "config" / "recipes" / "built-in"
            published = snapshot.published_snapshots_from_git(
                repo, built_in_root, base_ref
            )

            (built_in_root / "v9.9").mkdir()
            (built_in_root / "v9.9" / "catalog.yaml").write_bytes(b"new\n")
            self.assertEqual(
                snapshot.published_snapshot_errors(built_in_root, published), []
            )

            (published_root / "catalog.yaml").write_bytes(b"drift\n")
            self.assertEqual(
                snapshot.published_snapshot_errors(built_in_root, published),
                [
                    "v9.8: release snapshot drifted from published tag v9.8.0: "
                    "catalog.yaml"
                ],
            )

    def test_a_retired_snapshot_may_leave_the_tree_but_not_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary) / "repo"
            built_in_root = repo / "config" / "recipes" / "built-in"
            published_root = built_in_root / "v9.8"
            published_root.mkdir(parents=True)
            (published_root / "catalog.yaml").write_bytes(b"published\n")
            git(repo, "init", "-q")
            git(repo, "add", "config/recipes/built-in/v9.8")
            git(repo, "commit", "-q", "-m", "publish snapshot")
            git(repo, "tag", "v9.8.0")
            published = snapshot.published_snapshots_from_git(
                repo, built_in_root, git(repo, "rev-parse", "HEAD")
            )
            retired = frozenset({"v9.8"})

            (published_root / "catalog.yaml").write_bytes(b"drift\n")
            self.assertEqual(
                snapshot.published_snapshot_errors(built_in_root, published, retired),
                [
                    "v9.8: release snapshot drifted from published tag v9.8.0: "
                    "catalog.yaml"
                ],
            )

            (published_root / "catalog.yaml").unlink()
            published_root.rmdir()
            self.assertEqual(
                snapshot.published_snapshot_errors(built_in_root, published, retired),
                [],
            )
            self.assertEqual(
                snapshot.published_snapshot_errors(
                    built_in_root, published, frozenset()
                ),
                [f"v9.8: missing release catalog snapshot: {published_root}"],
            )

    def test_the_mom_snapshots_are_retired_from_the_tree(self) -> None:
        self.assertEqual(snapshot.RETIRED_SNAPSHOTS, {"v0.4", "v0.5"})
        for retired in snapshot.RETIRED_SNAPSHOTS:
            self.assertFalse((snapshot.BUILT_IN_ROOT / retired).exists())


if __name__ == "__main__":
    unittest.main()
