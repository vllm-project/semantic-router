import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import causal_wheel

WHEEL = "causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl"
INPUTS = {"gpu_archs": "gfx90a,gfx942,gfx950,gfx1151", "source_sha256": "a" * 64}
MAIN = {
    "id": 42,
    "path": ".github/workflows/main.yml",
    "head_sha": "a" * 40,
    "head_branch": "main",
    "event": "push",
    "status": "completed",
    "conclusion": "success",
    "run_attempt": 1,
    "repository": {"full_name": "vllm-project/semantic-router"},
    "head_repository": {"full_name": "vllm-project/semantic-router"},
}


class CausalWheelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.output = self.root / "output"
        self.cold = self.root / "cold"
        self.cold.mkdir()
        self.compiled = []

    def compile(self, output):
        self.compiled.append(output)
        (output / WHEEL).write_bytes(b"cold build wheel")

    def populate_cache(self):
        causal_wheel.choose_or_build(self.cache, self.cold, INPUTS, self.compile)
        self.cold.rename(self.cache)
        self.compiled.clear()

    def test_matching_inputs_reuse_exact_wheel_bytes(self):
        self.populate_cache()

        reused = causal_wheel.choose_or_build(
            self.cache, self.output, INPUTS, self.compile
        )

        self.assertTrue(reused)
        self.assertFalse(self.compiled)
        self.assertEqual(
            (self.output / WHEEL).read_bytes(), (self.cache / WHEEL).read_bytes()
        )

    def test_gpu_architecture_change_compiles_from_source(self):
        self.populate_cache()
        new_inputs = dict(INPUTS, gpu_archs="gfx90a,gfx942")

        reused = causal_wheel.choose_or_build(
            self.cache, self.output, new_inputs, self.compile
        )

        self.assertFalse(reused)
        self.assertEqual(self.compiled, [self.output])
        record = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(record["inputs"], new_inputs)

    def test_corrupt_wheel_compiles_from_source(self):
        self.populate_cache()
        (self.cache / WHEEL).write_bytes(b"corrupt")

        reused = causal_wheel.choose_or_build(
            self.cache, self.output, INPUTS, self.compile
        )

        self.assertFalse(reused)
        self.assertEqual(self.compiled, [self.output])
        self.assertEqual((self.output / WHEEL).read_bytes(), b"cold build wheel")

    def test_cold_build_failure_propagates(self):
        def fail_build(_output):
            raise RuntimeError("cold build failed")

        with self.assertRaisesRegex(RuntimeError, "cold build failed"):
            causal_wheel.choose_or_build(self.cache, self.output, INPUTS, fail_build)

        self.assertFalse((self.output / "manifest.json").exists())

    def test_fetch_accepts_successful_main_after_rechecking_run(self):
        self.populate_cache()

        def download(_run, _name, directory):
            for path in self.cache.iterdir():
                (directory / path.name).write_bytes(path.read_bytes())

        bundle = self.root / "bundle"
        with (
            patch(
                "nightly_rocm_reuse.github_json",
                side_effect=[
                    {"workflow_runs": [MAIN]},
                    {"artifacts": [{"name": causal_wheel.ARTIFACT, "expired": False}]},
                    MAIN,
                ],
            ),
            patch("nightly_rocm_reuse.download", side_effect=download),
        ):
            self.assertTrue(causal_wheel.fetch(bundle))

        self.assertEqual((bundle / WHEEL).read_bytes(), b"cold build wheel")

    def test_fetch_drops_candidate_if_main_was_rerun_during_download(self):
        self.populate_cache()

        def download(_run, _name, directory):
            for path in self.cache.iterdir():
                (directory / path.name).write_bytes(path.read_bytes())

        with (
            patch(
                "nightly_rocm_reuse.github_json",
                side_effect=[
                    {"workflow_runs": [MAIN]},
                    {"artifacts": [{"name": causal_wheel.ARTIFACT, "expired": False}]},
                    dict(MAIN, run_attempt=2),
                ],
            ),
            patch("nightly_rocm_reuse.download", side_effect=download),
        ):
            self.assertFalse(causal_wheel.fetch(self.output))

        self.assertFalse(self.output.exists())

    def test_fetch_does_not_download_failed_or_non_main_runs(self):
        runs = [
            dict(MAIN, conclusion="failure"),
            dict(MAIN, head_branch="dev"),
            dict(MAIN, run_attempt=2),
        ]
        with (
            patch(
                "nightly_rocm_reuse.github_json", return_value={"workflow_runs": runs}
            ),
            patch("nightly_rocm_reuse.download") as download,
        ):
            self.assertFalse(causal_wheel.fetch(self.output))

        download.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_artifact_export_has_no_dependency_on_the_compiler_stage(self):
        dockerfile = (
            Path(__file__).resolve().parents[3] / "tools/docker/Dockerfile.extproc"
        ).read_text()
        export = dockerfile.split("FROM scratch AS causal-wheel-artifact\n", 1)[1]
        export = export.split("\nFROM ", 1)[0]

        self.assertIn(
            "COPY --from=causal-wheel-export-source /wheel-artifact/ /", export
        )
        exporter = dockerfile.split(
            "FROM python-base AS causal-wheel-export-source\n", 1
        )[1]
        exporter = exporter.split("\nFROM ", 1)[0]
        self.assertIn("type=cache,id=causal-wheel-", exporter)
        self.assertNotIn("pip ", exporter)
