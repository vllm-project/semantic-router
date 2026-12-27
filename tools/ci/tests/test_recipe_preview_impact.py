"""Preview impact is a comparison with the full matrix, never a scheduler."""

import base64
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recipe_preview_impact as impact
from validate_workflows import load_workflows

BASE, MERGE = "a" * 40, "b" * 40
REPO = "repos/org/router"
SHARD, OTHER = "recipes-business-open-weights", "recipes-research-open-weights"
MATRIX = [
    {"shard": name, "source": "recipes", "recipes": name.removeprefix("recipes-")}
    for name in (SHARD, OTHER)
]


def diff(path, status="modified"):
    return {
        "base_commit": {"sha": BASE},
        "merge_base_commit": {"sha": BASE},
        "status": "ahead",
        "files": [{"filename": path, "status": status}],
    }


def job(shard, outcome):
    return {
        "name": f"CI / Tests / Conformance / Recipes / Preview ({shard})",
        "status": "completed",
        "conclusion": outcome,
        "started_at": "2026-10-11T09:00:00Z",
        "completed_at": "2026-10-11T09:02:00Z",
    }


class PreviewImpactTests(unittest.TestCase):
    def proposed(self, diff_data, *contents):
        client = Mock()
        client.request.side_effect = [diff_data, *contents]
        choices = impact.propose(client, REPO, BASE, MERGE, MATRIX)
        self.assertEqual(
            client.request.call_args_list[0].args[0],
            f"{REPO}/compare/{BASE}...{MERGE}?per_page=1",
        )
        if contents:
            self.assertEqual(
                client.request.call_args.args[0],
                f"{REPO}/contents/{diff_data['files'][0]['filename']}?ref={BASE}",
            )
        return {name for name, (retain, _) in choices.items() if retain}

    def test_recipe_input_matches_only_its_composed_bundle(self):
        for filename, before, after in (
            (
                "probes.yaml",
                "request_timeout_seconds: 1200",
                "request_timeout_seconds: 1199",
            ),
            ("recipe.yaml", "vllm-sr/business", "vllm-sr/previous-business"),
            ("recipe.dsl", "business", "older-business"),
            ("README.md", "Business", "Previous Business"),
        ):
            path = "recipes/routing/business/" + filename
            current = (impact.ROOT / path).read_text(encoding="utf-8")
            old = current.replace(before, after, 1)
            with self.subTest(file=filename):
                self.assertNotEqual(old, current)
                self.assertEqual(
                    self.proposed(
                        diff(path),
                        {
                            "encoding": "base64",
                            "content": base64.b64encode(old.encode()).decode(),
                        },
                    ),
                    {SHARD},
                )

    def test_comments_and_harness_notes_do_not_change_preview_inputs(self):
        path = "recipes/routing/business/probes.yaml"
        raw = b"# docs\n" + (impact.ROOT / path).read_bytes()
        self.assertEqual(
            self.proposed(
                diff(path),
                {"encoding": "base64", "content": base64.b64encode(raw).decode()},
            ),
            set(),
        )
        self.assertEqual(self.proposed(diff("recipes/harnesses/codex.yaml")), set())

    def test_uncertainty_always_keeps_every_shard(self):
        path = "recipes/routing/business/recipe.yaml"
        for data in (
            *[diff(path, status) for status in ("added", "removed", "renamed")],
            diff("recipes/routing/unknown/probes.yaml"),
            diff("recipes/routing/business/unknown.yaml"),
            diff("config/catalog/resources/models/single/example.yaml"),
            diff("recipes/decision-models/vllm-sr/d3-mini.yaml"),
            diff("recipes/packs/open-weights.yaml"),
            diff("recipes/taxonomy.yaml"),
            diff("src/semantic-router/main.go"),
            diff("tools/calibration/recipe/recipe_conformance_sources.py"),
            diff("recipes/tools/build.py"),
            diff("unknown.txt"),
            {**diff(path), "merge_base_commit": {"sha": MERGE}},
            {**diff(path), "files": diff("bench/test.py")["files"] * 300},
            {},
            OSError("no comparison"),
        ):
            with self.subTest(value=str(data)[:90]):
                self.assertEqual(self.proposed(data), {SHARD, OTHER})
        self.assertEqual(
            self.proposed(diff(path), OSError("unavailable")), {SHARD, OTHER}
        )

    def test_compare_full_results_without_counting_failures_as_savings(self):
        choices = dict.fromkeys((SHARD, OTHER), (False, "unchanged"))
        report = impact.render(choices, [job(SHARD, "success"), job(OTHER, "failure")])
        self.assertIn("Failures outside selection: 1", report)
        self.assertIn("Successful runner-seconds outside selection: 120", report)
        self.assertIn("Incomplete observations: 0", report)
        for extra in ([], [job(OTHER, "cancelled")], [job(OTHER, "success")] * 2):
            report = impact.render(choices, [job(SHARD, "success"), *extra])
            self.assertIn("Incomplete observations: 1", report)
            self.assertIn("Successful runner-seconds outside selection: 120", report)

    def test_move_out_of_routing_and_missing_history_keep_all(self):
        moved = diff("bench/copied.yaml", "renamed")
        moved["files"][0]["previous_filename"] = "recipes/routing/business/recipe.yaml"
        self.assertEqual(self.proposed(moved), {SHARD, OTHER})
        data = diff("recipes/routing/business/recipe.yaml")
        self.assertEqual(self.proposed(data, {"encoding": "none"}), {SHARD, OTHER})

    def test_jobs_use_every_page_of_one_attempt_or_report_missing_data(self):
        client = Mock()
        page = {"jobs": [{}] * impact.PAGE_SIZE, "total_count": impact.PAGE_SIZE + 1}
        client.request.side_effect = [page, {**page, "jobs": [job(SHARD, "success")]}]
        self.assertEqual(
            len(impact.attempt_jobs(client, REPO, "42", "3")), impact.PAGE_SIZE + 1
        )
        self.assertIn(
            "/runs/42/attempts/3/jobs?per_page=100&page=2",
            client.request.call_args.args[0],
        )
        client.request.side_effect = [{**page, "jobs": [job(SHARD, "success")]}]
        self.assertEqual(impact.attempt_jobs(client, REPO, "42", "3"), [])

    def test_shared_changes_and_lost_history_have_distinct_reasons(self):
        client = Mock()
        client.request.return_value = diff("tools/make/models.mk")
        retained = impact.propose(client, REPO, BASE, MERGE, MATRIX)
        client.request.side_effect = OSError("not available")
        unavailable = impact.propose(client, REPO, BASE, MERGE, MATRIX)
        self.assertNotEqual(retained[SHARD][1], unavailable[SHARD][1])

    def test_observation_is_nonblocking_and_after_qualification(self):
        errors = []
        workflow = load_workflows(errors)["recipe-conformance.yml"]
        self.assertEqual(errors, [])
        self.assertEqual(set(workflow.jobs), {"inventory", "live-cpu", "report"})
        self.assertEqual(
            workflow.jobs["live-cpu"]["strategy"]["matrix"],
            "${{ fromJSON(needs.inventory.outputs.matrix) }}",
        )
        step = workflow.jobs["report"]["steps"][-1]
        self.assertIn("recipe_preview_impact.py", step["run"])
        self.assertTrue(step["continue-on-error"])
        self.assertIn("!cancelled()", step["if"])
        self.assertIn("github.event_name == 'pull_request'", step["if"])
        self.assertEqual(
            step["env"]["BASE_SHA"], "${{ github.event.pull_request.base.sha }}"
        )
        self.assertEqual(step["env"]["MATRIX"], "${{ needs.inventory.outputs.matrix }}")
