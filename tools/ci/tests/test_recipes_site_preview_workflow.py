from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from validate_workflows import load_workflows, needs  # noqa: E402


class RecipesSitePreviewWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        errors: list[str] = []
        self.workflows = load_workflows(errors)
        self.assertEqual(errors, [])
        self.workflow = self.workflows["recipes-site-preview.yml"]
        self.docs = self.workflows["netlify-preview.yml"]
        self.jobs = self.workflow.jobs

    def test_the_same_command_requests_it_for_prs_that_change_recipes(self) -> None:
        self.assertEqual(self.workflow.events, self.docs.events)
        self.assertEqual(
            self.jobs["authorize"]["if"], self.docs.jobs["authorize"]["if"]
        )
        request = next(
            s for s in self.jobs["authorize"]["steps"] if s.get("id") == "request"
        )
        self.assertEqual(
            request["run"],
            'python3 tools/ci/netlify_preview.py authorize --event "$GITHUB_EVENT_PATH" --paths recipes/',
        )
        self.assertEqual(request["env"]["NETLIFY_PREVIEW_NAME"], "recipes-site-preview")
        self.assertEqual(
            request["env"]["NETLIFY_SITE_ID"], "${{ vars.NETLIFY_RECIPES_SITE_ID }}"
        )

    def test_its_queue_is_its_own(self) -> None:
        group = self.workflow.data["concurrency"]["group"]
        self.assertTrue(group.startswith("recipes-site-preview-"))
        self.assertEqual(
            group.removeprefix("recipes-site-preview-"),
            self.docs.data["concurrency"]["group"].removeprefix("netlify-preview-"),
        )
        self.assertFalse(self.workflow.data["concurrency"]["cancel-in-progress"])

    def test_permissions_match_the_docs_preview(self) -> None:
        self.assertEqual(self.workflow.data["permissions"], {"contents": "read"})
        for job in ("authorize", "build", "publish"):
            with self.subTest(job=job):
                self.assertEqual(
                    self.jobs[job]["permissions"], self.docs.jobs[job]["permissions"]
                )

    def test_pr_code_builds_without_secrets_at_the_authorized_sha(self) -> None:
        build = self.jobs["build"]
        self.assertEqual(needs(build), {"authorize"})
        self.assertNotIn("secrets.", str(build))
        self.assertNotIn("vars.", str(build))
        checkout = next(
            s
            for s in build["steps"]
            if s.get("uses", "").startswith("actions/checkout@")
        )
        self.assertEqual(checkout["with"]["ref"], "${{ needs.authorize.outputs.sha }}")
        self.assertEqual(
            checkout["with"]["repository"], "${{ needs.authorize.outputs.repository }}"
        )
        self.assertFalse(checkout["with"]["persist-credentials"])
        upload = next(
            s
            for s in build["steps"]
            if s.get("uses", "").startswith("actions/upload-artifact@")
        )
        self.assertEqual(upload["with"]["path"], "recipes/site/out/")
        self.assertEqual(upload["with"]["if-no-files-found"], "error")

    def test_publisher_runs_trusted_code_on_the_static_artifact_only(self) -> None:
        publish = self.jobs["publish"]
        self.assertEqual(needs(publish), {"authorize", "build"})
        self.assertEqual(publish["if"], self.docs.jobs["publish"]["if"])
        for job in ("authorize", "publish"):
            checkouts = [
                s
                for s in self.jobs[job]["steps"]
                if s.get("uses", "").startswith("actions/checkout@")
            ]
            self.assertEqual(len(checkouts), 1)
            self.assertEqual(checkouts[0]["with"]["ref"], "${{ github.sha }}")
            self.assertNotIn("repository", checkouts[0]["with"])
        download = next(
            s
            for s in publish["steps"]
            if s.get("uses", "").startswith("actions/download-artifact@")
        )
        upload = next(
            s
            for s in self.jobs["build"]["steps"]
            if s.get("uses", "").startswith("actions/upload-artifact@")
        )
        self.assertEqual(download["with"]["name"], upload["with"]["name"])
        self.assertEqual(
            [s["run"] for s in publish["steps"] if "run" in s],
            [
                'python3 tools/ci/netlify_preview.py publish --directory "$RUNNER_TEMP/recipes-site"'
            ],
        )
        report = next(s for s in publish["steps"] if "run" in s)
        self.assertEqual(report["env"]["NETLIFY_PREVIEW_NAME"], "recipes-site-preview")
        self.assertEqual(
            report["env"]["BUILD_RESULT"],
            next(s for s in self.docs.jobs["publish"]["steps"] if "run" in s)["env"][
                "BUILD_RESULT"
            ],
        )


class RecipesSiteAutomaticBuildTests(unittest.TestCase):
    """The ignore command in recipes/site/netlify.toml, run in a scratch repository."""

    def setUp(self) -> None:
        config = tomllib.loads(
            (REPO_ROOT / "recipes/site/netlify.toml").read_text("utf-8")
        )
        self.command = config["build"]["ignore"]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.git("init", "-q", "-b", "main")
        for path in (
            "recipes/site/package.json",
            "recipes/routing/a/recipe.yaml",
            "website/static/img/logo.png",
            "src/main.go",
        ):
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / path).write_text("1\n")
        self.first = self.commit("first")

    def git(self, *args: str) -> str:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        return subprocess.run(
            ["git", *args],
            cwd=self.repo,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def change(self, path: str) -> str:
        (self.repo / path).write_text(f"{(self.repo / path).read_text()}x\n")
        return self.commit(path)

    def exit_code(
        self, context: str, branch: str, cached: str | None, head: str
    ) -> int:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"CONTEXT", "BRANCH", "CACHED_COMMIT_REF", "COMMIT_REF"}
        }
        env.update(CONTEXT=context, BRANCH=branch, COMMIT_REF=head)
        if cached is not None:
            env["CACHED_COMMIT_REF"] = cached
        result = subprocess.run(
            ["bash", "-c", self.command],
            cwd=self.repo / "recipes/site",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode

    def test_production_main_builds_when_recipes_or_logos_change(self) -> None:
        recipe = self.change("recipes/routing/a/recipe.yaml")
        self.assertEqual(self.exit_code("production", "main", self.first, recipe), 1)
        logo = self.change("website/static/img/logo.png")
        self.assertEqual(self.exit_code("production", "main", recipe, logo), 1)

    def test_production_main_skips_commits_elsewhere(self) -> None:
        other = self.change("src/main.go")
        self.assertEqual(self.exit_code("production", "main", self.first, other), 0)

    def test_the_first_build_always_runs(self) -> None:
        self.assertEqual(self.exit_code("production", "main", None, self.first), 1)
        self.assertEqual(
            self.exit_code("production", "main", self.first, self.first), 1
        )

    def test_previews_and_branches_never_build_here(self) -> None:
        recipe = self.change("recipes/routing/a/recipe.yaml")
        for context, branch in (
            ("deploy-preview", "main"),
            ("branch-deploy", "feature"),
            ("production", "feature"),
        ):
            with self.subTest(context=context, branch=branch):
                self.assertEqual(self.exit_code(context, branch, self.first, recipe), 0)


if __name__ == "__main__":
    unittest.main()
