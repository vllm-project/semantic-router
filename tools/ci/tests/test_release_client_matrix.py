"""Release publishers wait for the client matrix to pass on the staged release."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from validate_workflows import load_workflows  # noqa: E402
from workflow_policy_validation import validate_release_publishers  # noqa: E402

WAIT = "needs.client-matrix.result == 'success'"


class ReleaseClientMatrixTests(unittest.TestCase):
    def setUp(self) -> None:
        errors: list[str] = []
        self.jobs = load_workflows(errors)["release.yml"].jobs
        self.assertEqual(errors, [])

    def errors(self, **jobs: dict) -> list[str]:
        errors: list[str] = []
        validate_release_publishers(SimpleNamespace(jobs={**self.jobs, **jobs}), errors)
        return errors

    def test_every_publisher_waits_for_the_client_matrix(self) -> None:
        self.assertEqual(self.errors(), [])
        for job_id in ("docker", "helm", "pypi"):
            publisher = self.jobs[job_id]
            unwaited = [name for name in publisher["needs"] if name != "client-matrix"]
            for broken in (
                {**publisher, "needs": unwaited},
                {**publisher, "if": publisher["if"].replace(WAIT, "true")},
            ):
                with self.subTest(job=job_id, broken=broken):
                    self.assertEqual(
                        self.errors(**{job_id: broken}),
                        [
                            f".github/workflows/release.yml: '{job_id}' must wait "
                            "for the client matrix to pass on the staged release"
                        ],
                    )

    def test_the_client_matrix_checks_the_staged_wheel_and_image(self) -> None:
        matrix = self.jobs["client-matrix"]
        for missing in ("images", "python-build"):
            with self.subTest(missing=missing):
                needs = [name for name in matrix["needs"] if name != missing]
                self.assertEqual(
                    self.errors(**{"client-matrix": {**matrix, "needs": needs}}),
                    [
                        ".github/workflows/release.yml: client-matrix must check "
                        "the staged wheel and the Router image built beside it"
                    ],
                )


if __name__ == "__main__":
    unittest.main()
