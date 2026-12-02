import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_image_artifacts import archive_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_artifacts as images
import nightly_rocm_reuse as reuse
import nightly_tags

SHA = "a" * 40
DATE = "20261124"
BUILD_ARGS = ["BUILDKIT_INLINE_CACHE=1", "ACCELERATOR=rocm"]
MAIN = {
    "id": 42,
    "path": ".github/workflows/main.yml",
    "head_sha": SHA,
    "head_branch": "main",
    "event": "push",
    "status": "completed",
    "conclusion": "success",
    "run_attempt": 1,
    "repository": {"full_name": "vllm-project/semantic-router"},
    "head_repository": {"full_name": "vllm-project/semantic-router"},
}


class NightlyROCmReuseTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        self.main = root / "main"
        self.main.mkdir()
        self.output = root / "nightly"
        self.result = root / "outputs"
        self.archive = self.main / "image.tar"
        archive_image(self.archive)
        self.receipt = {
            "schema": 1,
            "id": "vllm-sr-rocm",
            "source_sha": SHA,
            "context": ".",
            "dockerfile": "tools/docker/Dockerfile.extproc",
            "target": "vllm-sr",
            "build_args": BUILD_ARGS,
            "mode": "main",
            "tag": "",
            "date": "20261123",
            "sha256": images.sha256(self.archive),
            "images": images.oci_images(self.archive),
        }
        digest = self.receipt["images"][0]["manifest"].split(":")[1]
        with tarfile.open(self.archive) as archive:
            self.registry = archive.extractfile("blobs/sha256/" + digest).read()

    def attempt(self, run=MAIN, registry=None, *, registry_error=None):
        original = (json.dumps(self.receipt) + "\n").encode()
        (self.main / "manifest.json").write_bytes(original)

        def download(run_id, name, directory):
            self.assertEqual(run_id, 42)
            directory.mkdir()
            (directory / "manifest.json").write_bytes(original)
            if name == "ci-image-vllm-sr-rocm":
                shutil.copyfile(self.archive, directory / "image.tar")

        with (
            patch.object(
                reuse, "github_json", side_effect=[{"workflow_runs": [run]}, run]
            ),
            patch.object(reuse, "download", side_effect=download) as fetch,
            patch.object(
                reuse,
                "registry_manifest",
                return_value=registry,
                side_effect=registry_error,
            ),
            patch.object(images, "source_sha", return_value=SHA),
            patch.dict(
                os.environ,
                {
                    "CI_IMAGE_BUILD_ARGS": "\n".join(BUILD_ARGS),
                    "CI_RUN_DATE": DATE,
                    "GITHUB_OUTPUT": str(self.result),
                },
            ),
            patch.object(sys, "argv", ["nightly_rocm_reuse.py", str(self.output)]),
        ):
            reuse.main()
        return fetch

    def test_reuses_exact_bytes_and_records_nightly_publication_and_main_provenance(
        self,
    ):
        self.attempt(registry=self.registry)
        self.assertEqual(self.result.read_text(), "reused=true\n")
        self.assertEqual(
            (self.output / "main-manifest.json").read_bytes(),
            (self.main / "manifest.json").read_bytes(),
        )
        with patch.object(images, "source_sha", return_value=SHA):
            adopted = images.verify(self.output, "vllm-sr-rocm")
            self.assertEqual((adopted["mode"], adopted["date"]), ("nightly", DATE))
            self.assertEqual(adopted["sha256"], self.receipt["sha256"])
            self.assertEqual(adopted["images"], self.receipt["images"])
            self.assertEqual(adopted["reused_from"]["run_id"], 42)
            (self.output / "main-manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Main receipt"):
                images.verify(self.output, "vllm-sr-rocm")

    def test_unqualified_run_and_registry_mismatch_skip_archive_download(self):
        for run, registry, calls in (
            ({**MAIN, "run_attempt": 2}, self.registry, 0),
            ({**MAIN, "conclusion": "failure"}, self.registry, 0),
            ({**MAIN, "head_sha": "b" * 40}, self.registry, 0),
            (MAIN, b"{}", 1),
        ):
            with self.subTest(run=run, registry=registry):
                fetch = self.attempt(run, registry)
                self.assertEqual(fetch.call_count, calls)
                self.assertFalse(self.output.exists())
                self.assertEqual(self.result.read_text(), "reused=false\n")
                self.result.unlink()

    def test_tampered_archive_falls_back_and_leaves_no_candidate(self):
        with self.archive.open("ab") as stream:
            stream.write(b"different bytes")
        self.attempt(registry=self.registry)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.result.read_text(), "reused=false\n")

    def test_registry_timeout_falls_back_before_downloading_the_archive(self):
        fetch = self.attempt(registry_error=subprocess.TimeoutExpired("skopeo", 60))
        self.assertEqual(fetch.call_count, 1)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.result.read_text(), "reused=false\n")

    def test_existing_nightly_date_keeps_the_original_digest(self):
        self.attempt(registry=self.registry)
        adopted = json.loads((self.output / "manifest.json").read_bytes())
        self.assertEqual(
            nightly_tags.ownership(self.registry, adopted), nightly_tags.OURS
        )
        state = nightly_tags.ownership(b'{"config": {"digest": "another"}}', adopted)
        self.assertEqual(state, nightly_tags.OTHER)
        self.assertFalse(nightly_tags.decide({"vllm-sr-rocm": state}, False)[0])
