"""Offline regressions for the advisory dependency report in PR planning."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_ci_plan_base import GitHistory, load_workflow

SCRIPT = Path(__file__).resolve().parents[1] / "check_dependency_contracts.py"
OMNI = "tools/models/vela_omni"
PINS = f"{OMNI}/requirements.txt"
EXPORT = f"{OMNI}/export.py"
DOCKER = f"{OMNI}/Dockerfile"
MMBERT = "src/training/model_embeddings/mmbert_32k"
TRAIN = f"{MMBERT}/requirements.txt"
PROJECT = f"{MMBERT}/pyproject.toml"
CI = "tools/ci/training-test-requirements.txt"
INCLUDE = f"-r ../../{TRAIN}\n"
SAFETY = "src/training/model_classifier/safety_classifier/requirements.txt"
HALU = "tools/models/vela_halu/requirements.txt"


def omni(torch="2.8.0", audio="2.8.0", transformers="4.57.6"):
    return {
        PINS: f"torch=={torch}\ntorchaudio=={audio}\ntransformers=={transformers}\n",
        EXPORT: f"""raise AssertionError("Do not import the exporter")

def require_versions():
    for name, expected in (
        ("transformers", "{transformers}"),
        ("torch", "{torch}"),
        ("torchaudio", "{audio}"),
    ):
        actual = importlib.metadata.version(name).split("+")[0]
        if actual != expected:
            raise ValueError(name)
""",
        DOCKER: (
            "# torch==1.0\n"
            "RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "
            f"torch=={torch} torchaudio=={audio} && pip install -r requirements.txt\n"
        ),
    }


BASE = {
    **omni(),
    SAFETY: "transformers==4.55.2\nhuggingface-hub==0.34.4\nsafetensors==0.6.2\n",
    HALU: "transformers==4.57.6\ntorch==2.8.0\n",
    TRAIN: "transformers==4.57.6\nsentence-transformers==5.3.0\n",
    PROJECT: """[project]
dependencies = [
    "transformers>=4.57.6,<4.58",
    "sentence-transformers>=5.3.0,<5.4",
    "torch>=2.10.0,<3",
]
""",
    CI: INCLUDE + "torch==2.10.0\n",
}


class DependencyReportTests(unittest.TestCase):
    def report(self, changes, *, base=BASE):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = GitHistory(root)
            for path, content in base.items():
                repo.write(path, content)
            before = repo.commit("base")
            for path, content in changes.items():
                repo.write(path, content)
            after = repo.commit("planned revision")
            # A later checkout must not change the evidence for this plan.
            repo.git("checkout", "-q", before)
            plan = root / "plan.json"
            data = json.dumps(
                {"base_sha": before, "source_sha": after, "paths": list(changes)}
            )
            plan.write_text(data, encoding="utf-8")
            run = subprocess.run(
                [sys.executable, "-I", str(SCRIPT), str(plan)],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(plan.read_text(encoding="utf-8"), data)
            return run.stdout

    def test_9683_safety_requires_upstream_evidence(self):
        report = self.report({SAFETY: BASE[SAFETY].replace("4.55.2", "5.25.0")})
        self.assertIn("Safety classifier", report)
        self.assertIn("Unverified", report)
        self.assertNotIn("No new conflicts", report)

    def test_9973_reports_both_transformers_conflicts_before_training(self):
        report = self.report(
            {
                SAFETY: BASE[SAFETY].replace("4.55.2", "5.25.0"),
                HALU: BASE[HALU].replace("4.57.6", "5.25.0"),
                PINS: omni(transformers="5.25.0")[PINS],
                TRAIN: "# transformers==4.57.6\n"
                + BASE[TRAIN].replace("4.57.6", "5.25.0"),
            }
        )
        self.assertIn("Vela Omni", report)
        self.assertIn("export.py", report)
        self.assertIn("mmBERT", report)
        self.assertIn(">=4.57.6,<4.58", report)
        self.assertIn("transformers==5.25.0", report)
        self.assertRegex(report, r"Vela Halu.*Unverified")
        self.assertRegex(report, r"Safety classifier.*Unverified")

    def test_6783_torch_only_bump_disagrees_with_export_and_cpu_build(self):
        report = self.report({PINS: omni(torch="2.13.0")[PINS]})
        self.assertIn("torch==2.13.0", report)
        self.assertIn("2.8.0", report)
        self.assertEqual(report.count("torch==2.13.0"), 2)

    def test_cpu_build_ignores_unrelated_installs_and_reads_continuations(self):
        dockerfile = "RUN pip install pip==25.0\n" + BASE[DOCKER].replace(
            "torchaudio==2.8.0", "\\\n  torchaudio==2.11.1"
        )
        report = self.report({DOCKER: dockerfile})
        self.assertIn("torchaudio==2.11.1", report)
        self.assertNotIn("pip==25.0", report)

    def test_8968_reports_both_omni_upgrades_despite_an_unrelated_loop(self):
        prefix = "    for item in []:\n        pass\n"
        before = omni(torch="2.13.0", audio="2.11.1")
        before[EXPORT] = before[EXPORT].replace("    for name", prefix + "    for name")
        report = self.report(
            {PINS: omni("2.16.0", "2.11.1", "5.10.1")[PINS]}, base=before
        )
        self.assertIn("torch==2.16.0", report)
        self.assertIn("transformers==5.10.1", report)

    def test_8621_coordinated_omni_upgrade(self):
        report = self.report(omni("2.13.0", "2.11.1"))
        self.assertIn("No new conflicts", report)
        self.assertNotIn("Unverified", report)

    def test_9822_widens_sentence_transformers_range_with_pin(self):
        report = self.report(
            {
                TRAIN: BASE[TRAIN].replace("5.3.0", "5.6.0"),
                PROJECT: BASE[PROJECT].replace("<5.4", "<5.7"),
            }
        )
        self.assertIn("No new conflicts", report)

    def test_does_not_repeat_an_existing_mismatch(self):
        old = {**BASE, PINS: omni(torch="2.13.0")[PINS]}
        report = self.report({PINS: old[PINS] + "Pillow==13.0.0\n"}, base=old)
        self.assertIn("No new conflicts", report)
        self.assertNotIn("torch==2.13.0", report)

    def test_ci_include_and_normalized_names_are_checked(self):
        report = self.report(
            {CI: INCLUDE + "torch==3.0.0\nSentence_Transformers==5.3.1\n"}
        )
        self.assertIn("torch==3.0.0", report)
        self.assertIn("sentence-transformers==5.3.1", report)
        self.assertIn("5.3.0", report)

    def test_project_only_change_checks_exclusive_ceiling_and_zero_padding(self):
        report = self.report({PROJECT: BASE[PROJECT].replace("<5.4", "<5.3")})
        self.assertIn("sentence-transformers==5.3.0", report)
        self.assertIn(">=5.3.0,<5.3", report)

    def test_equivalent_ci_pins_do_not_conflict(self):
        report = self.report({CI: BASE[CI] + "sentence_transformers==5.3\n"})
        self.assertIn("No new conflicts", report)
        self.assertNotIn("Unverified", report)

    def test_removed_project_dependency_is_not_reported_as_checked(self):
        report = self.report({PROJECT: "[project]\ndependencies = []\n"})
        self.assertIn("Unverified", report)
        self.assertNotIn("No new conflicts", report)

    def test_unsupported_include_is_not_followed_or_rendered(self):
        report = self.report({CI: "-r ../../other/secret.txt\npeft==0.17.1\n"})
        self.assertIn("Unverified", report)
        self.assertNotIn("other/secret", report)

    def test_missing_base_does_not_invent_a_new_conflict(self):
        base = dict(BASE)
        del base[PROJECT]
        report = self.report(
            {PROJECT: BASE[PROJECT].replace("<4.58", "<4.57.6")}, base=base
        )
        self.assertIn("Unverified", report)
        self.assertNotIn("is outside", report)

    def test_unknown_guard_does_not_mask_an_independent_build_conflict(self):
        report = self.report(
            {EXPORT: "def require_versions(): pass\n", PINS: omni(torch="2.13.0")[PINS]}
        )
        self.assertIn("Unverified", report)
        self.assertIn("torch==2.13.0", report)

    def test_unrelated_change_is_silent(self):
        self.assertEqual(self.report({"README.md": "docs\n"}), "")

    def test_unreadable_plan_is_advisory_and_does_not_echo_its_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text("bad plan content", encoding="utf-8")
            run = subprocess.run(
                [sys.executable, "-I", str(SCRIPT), str(plan)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Unverified", run.stdout)
            self.assertNotIn("bad plan content", run.stdout + run.stderr)

    def test_plan_publishes_advice_only_for_pull_requests(self):
        steps = load_workflow("ci-changes.yml")["jobs"]["plan"]["steps"]
        advice = [step for step in steps if SCRIPT.name in step.get("run", "")]
        self.assertEqual(len(advice), 1)
        step = advice[0]
        self.assertIs(step["continue-on-error"], True)
        self.assertEqual(step["if"], "github.event_name == 'pull_request'")
        self.assertLess(
            next(i for i, entry in enumerate(steps) if entry.get("id") == "plan"),
            steps.index(step),
        )
        self.assertIn("GITHUB_STEP_SUMMARY", step["run"])
        self.assertNotIn("GITHUB_OUTPUT", step["run"])
