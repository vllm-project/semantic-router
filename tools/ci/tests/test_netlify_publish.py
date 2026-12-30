from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

import netlify_publish  # noqa: E402
from validate_workflows import load_workflows  # noqa: E402

SHA = "a" * 40
HOOK = {
    "title": netlify_publish.HOOK_TITLE,
    "url": "https://api.netlify.com/build_hooks/private-hook",
}


class PublishTests(unittest.TestCase):
    """Netlify's answers are canned: the site, its hooks, then one deploy list per poll."""

    def publish(self, *, live="b" * 40, hooks=(HOOK,), polls=()):
        self.calls, self.slept = [], []
        polls = iter(polls)

        def request(url, token=None, *, method="GET"):
            self.calls.append((method, url, token))
            if method == "POST":
                return None
            if url.endswith("/build_hooks"):
                return list(hooks)
            if "/deploys?" in url:
                return next(polls, [])
            return {"published_deploy": {"commit_ref": live}}

        with patch.object(netlify_publish, "request", request):
            return netlify_publish.publish(
                "private-token", "site-id", SHA, "7.1", sleep=self.slept.append
            )

    def posts(self):
        return [call for call in self.calls if call[0] == "POST"]

    def test_a_live_commit_is_not_published_again(self) -> None:
        self.assertIn("already live", self.publish(live=SHA))
        self.assertEqual(self.posts(), [])

    def test_it_waits_for_its_own_deploy(self) -> None:
        other = {"title": "A push", "state": "error", "error_message": "Skipped"}
        mine = {"title": "Scheduled publish 7.1", "commit_ref": SHA}
        result = self.publish(
            polls=[
                [other],
                [other, {**mine, "state": "building"}],
                [other, {**mine, "state": "ready"}],
            ]
        )
        self.assertEqual(result, f"Published `{SHA[:12]}`.")
        self.assertEqual(len(self.slept), 3)
        [(_, url, token)] = self.posts()
        self.assertTrue(url.startswith(HOOK["url"] + "?"))
        self.assertEqual(
            parse_qs(urlparse(url).query), {"trigger_title": ["Scheduled publish 7.1"]}
        )
        self.assertIsNone(token, "the hook's address is its own credential")

    def test_a_failed_build_fails_the_run(self) -> None:
        failed = {
            "title": "Scheduled publish 7.1",
            "state": "error",
            "error_message": "Build script returned non-zero exit code: 2",
        }
        with self.assertRaisesRegex(netlify_publish.PublishError, "exit code: 2"):
            self.publish(polls=[[failed]])

    def test_a_missing_hook_or_a_silent_build_fails_the_run(self) -> None:
        with self.assertRaisesRegex(netlify_publish.PublishError, "no build hook"):
            self.publish(hooks=[{"title": "another", "url": HOOK["url"]}])
        with self.assertRaisesRegex(netlify_publish.PublishError, "No result"):
            self.publish()


class PublishWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        errors: list[str] = []
        workflow = load_workflows(errors)["netlify-publish.yml"]
        self.assertEqual(errors, [])
        self.workflow, self.job = workflow, workflow.jobs["publish"]

    def test_it_runs_twice_a_day_and_on_request_from_main(self) -> None:
        self.assertEqual(
            self.workflow.events,
            {"schedule": [{"cron": "17 2,14 * * *"}], "workflow_dispatch": None},
        )
        self.assertEqual(self.job["if"], "github.ref == 'refs/heads/main'")

    def test_it_publishes_both_sites_and_one_does_not_hold_the_other(self) -> None:
        self.assertEqual(
            {
                site["site"]: site["site_id"]
                for site in self.job["strategy"]["matrix"]["include"]
            },
            {
                "vllm-sr.ai": "NETLIFY_SITE_ID",
                "recipes.vllm-sr.ai": "NETLIFY_RECIPES_SITE_ID",
            },
        )
        self.assertFalse(self.job["strategy"]["fail-fast"])

    def test_the_job_outlasts_the_wait_for_a_build(self) -> None:
        self.assertGreater(
            self.job["timeout-minutes"] * 60, netlify_publish.WAIT_SECONDS
        )


class PushTests(unittest.TestCase):
    def test_no_push_builds_either_site(self) -> None:
        """Netlify skips a build when the ignore command exits 0."""
        for name in ("netlify.toml", "recipes/site/netlify.toml"):
            config = tomllib.loads((REPO_ROOT / name).read_text("utf-8"))
            for context, branch in (
                ("production", "main"),
                ("deploy-preview", "feature"),
                ("branch-deploy", "feature"),
            ):
                with self.subTest(site=name, context=context):
                    result = subprocess.run(
                        ["bash", "-c", config["build"]["ignore"]],
                        env={**os.environ, "CONTEXT": context, "BRANCH": branch},
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
