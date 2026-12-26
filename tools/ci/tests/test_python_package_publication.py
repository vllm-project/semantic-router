from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from check_cli_wheel import check_wheel  # noqa: E402
from prepare_dev_package import (  # noqa: E402
    development_epoch,
    prepare_version,
    record_checkout_revision,
    record_source_revision,
)
from validate_workflows import load_workflows, needs  # noqa: E402
from workflow_policy_validation import validate_main_publishers  # noqa: E402

COMMIT = "61c9e248d8b055bd4c07e1e80d8b36ec6048dc7c"


class DevelopmentVersionTests(unittest.TestCase):
    def test_source_timestamp_orders_versions_and_preserves_other_metadata(
        self,
    ) -> None:
        epoch = int(datetime(2026, 9, 14, tzinfo=timezone.utc).timestamp())
        versions = []
        for timestamp in (epoch, epoch, epoch + 1):
            with tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary)
                source = '[project]\nname = "vllm-sr"\nversion = "0.3.0"\n'
                (project / "pyproject.toml").write_text(source, encoding="utf-8")
                version = prepare_version(project, timestamp)
                versions.append(version)
                self.assertEqual(
                    (project / "pyproject.toml").read_text(encoding="utf-8"),
                    source.replace('"0.3.0"', f'"{version}"'),
                )
        self.assertEqual(versions[0], "0.3.0.dev20260914000000")
        self.assertEqual(versions[0], versions[1])
        self.assertLess(versions[1], versions[2])

    def test_each_main_commit_sorts_after_its_parent(self) -> None:
        start = int(datetime(2026, 11, 10, tzinfo=timezone.utc).timestamp())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def git(*args: str, offset: int = 0) -> None:
                subprocess.run(
                    ["git", *args],
                    cwd=root,
                    env={
                        **os.environ,
                        "GIT_AUTHOR_NAME": "ci",
                        "GIT_AUTHOR_EMAIL": "ci@example.com",
                        "GIT_COMMITTER_NAME": "ci",
                        "GIT_COMMITTER_EMAIL": "ci@example.com",
                        "GIT_COMMITTER_DATE": f"{start + offset} +0000",
                        "GIT_CONFIG_GLOBAL": os.devnull,
                        "GIT_CONFIG_NOSYSTEM": "1",
                    },
                    check=True,
                    capture_output=True,
                )

            git("init", "-q", "-b", "main")
            epochs = []
            # Two merges in one second, a clock one minute behind, then normal time.
            for offset in (100, 100, 40, 200):
                git("commit", "-q", "--allow-empty", "-m", str(offset), offset=offset)
                epochs.append(development_epoch(cwd=root))
            self.assertEqual([epoch - start for epoch in epochs], [100, 101, 102, 200])
            git("clone", "-q", "--depth=1", f"file://{root}", "shallow")
            with self.assertRaisesRegex(ValueError, "complete commit history"):
                development_epoch(cwd=root / "shallow")

    def test_rejects_non_release_base_without_editing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            path = project / "pyproject.toml"
            source = 'version = "0.3.0.dev20260101"\n'
            path.write_text(source, encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_version(project, 0)
            self.assertEqual(path.read_text(encoding="utf-8"), source)

    def test_records_the_commit_the_package_defaults_its_images_to(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "cli").mkdir()
            path = project / "cli" / "source_revision.py"
            shutil.copy(REPO_ROOT / "src/vllm-sr/cli/source_revision.py", path)
            source = path.read_text(encoding="utf-8")
            for revision in ("61c9e248d", COMMIT.upper(), ""):
                with self.subTest(revision=revision), self.assertRaises(ValueError):
                    record_source_revision(project, revision)
                self.assertEqual(path.read_text(encoding="utf-8"), source)
            record_source_revision(project, COMMIT)
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                source.replace('SOURCE_REVISION = ""', f'SOURCE_REVISION = "{COMMIT}"'),
            )
            with self.assertRaises(ValueError):
                record_source_revision(project, COMMIT)


class SourceInstallRevisionTests(unittest.TestCase):
    """A non-editable install from a git checkout runs that commit's images."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.build_lib = self.root / "build"
        (self.build_lib / "cli").mkdir(parents=True)
        self.module = self.build_lib / "cli" / "source_revision.py"
        shutil.copy(REPO_ROOT / "src/vllm-sr/cli/source_revision.py", self.module)
        self.source = self.module.read_text(encoding="utf-8")

    def checkout(self) -> tuple[Path, str]:
        repository = self.root / "checkout"
        repository.mkdir()
        source_module = repository / "src/vllm-sr/cli/source_revision.py"
        source_module.parent.mkdir(parents=True)
        source_module.write_text(self.source, encoding="utf-8")

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args],
                capture_output=True,
                check=True,
                cwd=repository,
                text=True,
            ).stdout.strip()

        git("init", "-q")
        (repository / "README.md").write_text("checkout\n", encoding="utf-8")
        git("add", ".")
        git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", ".")
        return repository, git("rev-parse", "HEAD")

    def test_records_the_checked_out_commit_in_the_build_output(self) -> None:
        repository, commit = self.checkout()
        checkout_module = REPO_ROOT / "src/vllm-sr/cli/source_revision.py"
        before = checkout_module.read_text(encoding="utf-8")

        record_checkout_revision(self.build_lib, repository, repository / "src/vllm-sr")

        self.assertEqual(
            self.module.read_text(encoding="utf-8"),
            self.source.replace(
                'SOURCE_REVISION = ""', f'SOURCE_REVISION = "{commit}"'
            ),
        )
        self.assertEqual(checkout_module.read_text(encoding="utf-8"), before)

    def test_a_tree_without_git_metadata_records_nothing(self) -> None:
        source_project = self.root / "sdist"
        source_module = source_project / "cli/source_revision.py"
        source_module.parent.mkdir(parents=True)
        source_module.write_text(self.source, encoding="utf-8")
        record_checkout_revision(self.build_lib, source_project, source_project)

        self.assertEqual(self.module.read_text(encoding="utf-8"), self.source)

    def test_keeps_the_commit_a_package_build_already_recorded(self) -> None:
        repository, _ = self.checkout()
        source_project = repository / "src/vllm-sr"
        record_source_revision(source_project, COMMIT)
        record_source_revision(self.build_lib, COMMIT)
        recorded = self.module.read_text(encoding="utf-8")

        record_checkout_revision(self.build_lib, repository, source_project)

        self.assertEqual(self.module.read_text(encoding="utf-8"), recorded)

    def test_reused_build_output_records_the_new_checkout_commit(self) -> None:
        repository, first = self.checkout()
        source_project = repository / "src/vllm-sr"
        record_checkout_revision(self.build_lib, repository, source_project)
        self.assertIn(first, self.module.read_text(encoding="utf-8"))

        (repository / "README.md").write_text("next commit\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=repository, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.com",
                "commit",
                "-qm",
                "next",
            ],
            cwd=repository,
            check=True,
        )
        second = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
        record_checkout_revision(self.build_lib, repository, source_project)

        self.assertNotEqual(first, second)
        self.assertIn(second, self.module.read_text(encoding="utf-8"))
        self.assertNotIn(first, self.module.read_text(encoding="utf-8"))


class PythonPublisherContractTests(unittest.TestCase):
    def setUp(self) -> None:
        errors: list[str] = []
        self.workflows = load_workflows(errors)
        self.assertEqual(errors, [])
        self.publisher = self.workflows["pypi-publish.yml"]

    def test_main_dev_publication_survives_skipped_domains_after_gate(self) -> None:
        main = self.workflows["main.yml"]
        publisher = main.jobs["pypi"]
        self.assertEqual(publisher["uses"], "./.github/workflows/pypi-publish.yml")
        self.assertEqual(publisher["with"]["channel"], "dev")
        for job_name in ("pypi", "images", "latest", "helm"):
            job = main.jobs[job_name]
            self.assertIn("ci", needs(job))
            self.assertIn("!cancelled()", job["if"])
            self.assertIn("needs.ci.result == 'success'", job["if"])

    def test_main_publishes_a_dev_cli_only_after_its_commit_images(self) -> None:
        publisher = self.workflows["main.yml"].jobs["pypi"]
        self.assertIn("images", needs(publisher))
        self.assertIn("needs.images.result == 'success'", publisher["if"])
        errors: list[str] = []
        validate_main_publishers(self.workflows, errors)
        self.assertEqual(errors, [])
        for job in (
            {**publisher, "needs": ["ci"]},
            {
                **publisher,
                "if": publisher["if"].replace("needs.images.result == 'success'", ""),
            },
        ):
            with self.subTest(job=job):
                errors = []
                validate_main_publishers(
                    {"main.yml": SimpleNamespace(jobs={"pypi": job})}, errors
                )
                self.assertEqual(len(errors), 1)

    def test_dev_build_path_records_and_checks_its_commit(self) -> None:
        steps = {
            step.get("name"): step.get("run", "")
            for step in self.publisher.jobs["build"]["steps"]
        }
        self.assertIn(
            '--source-revision "$(git rev-parse HEAD)"',
            steps["Prepare development package version"],
        )
        self.assertIn(
            '--image-tag "$(git rev-parse HEAD)"',
            steps["Verify installed wheel capabilities"],
        )
        implementation = (REPO_ROOT / "tools/ci/package_contract.py").read_text()
        self.assertIn(
            'record_source_revision(project, manifest["source_sha"])', implementation
        )

    def test_only_trusted_main_and_release_events_can_publish(self) -> None:
        condition = " ".join(self.publisher.jobs["pypi"]["if"].split())
        self.assertIn("github.repository == 'vllm-project/semantic-router'", condition)
        self.assertIn("github.event_name == 'push'", condition)
        self.assertIn(
            "inputs.channel == 'dev' && inputs.prebuilt-dist && (github.event_name == 'push' || github.event_name == 'workflow_dispatch') && github.ref == 'refs/heads/main'",
            condition,
        )
        self.assertIn(
            "inputs.channel == 'stable' && github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')",
            condition,
        )
        self.assertEqual(
            set(self.publisher.events), {"workflow_call", "workflow_dispatch"}
        )
        self.assertEqual(
            self.publisher.jobs["testpypi"]["if"],
            "github.event_name == 'workflow_dispatch' && !inputs.build-only && inputs.channel != 'dev'",
        )
        callers = {
            workflow.path.name
            for workflow in self.workflows.values()
            for job in workflow.jobs.values()
            if job.get("uses") == "./.github/workflows/pypi-publish.yml"
        }
        self.assertEqual(callers, {"main.yml", "release.yml"})
        for step in self.publisher.jobs["build"]["steps"]:
            self.assertNotIn("secrets.", str(step))

    def test_release_builds_distribution_without_runtime_wheel_smoke(self) -> None:
        steps = self.publisher.jobs["build"]["steps"]
        stable = next(
            step
            for step in steps
            if step.get("name") == "Build stable package and manifest"
        )
        self.assertIn("--build-only", stable["run"])
        self.assertIn("mv .agent-harness/package/dist src/vllm-sr/dist", stable["run"])
        self.assertEqual(stable["if"], "inputs.channel != 'dev'")
        smoke_index = next(
            index
            for index, step in enumerate(steps)
            if "check_cli_wheel.py" in step.get("run", "")
        )
        upload_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("uses", "").startswith("actions/upload-artifact@")
        )
        self.assertLess(smoke_index, upload_index)
        self.assertEqual(steps[smoke_index]["if"], "inputs.channel == 'dev'")
        self.assertEqual(steps[upload_index]["with"]["path"], "src/vllm-sr/dist/*")
        self.assertEqual(needs(self.publisher.jobs["pypi"]), {"build"})
        package = self.workflows["package-check.yml"]
        self.assertIn("package_contract.py", str(package.jobs))
        implementation = (REPO_ROOT / "tools/ci/package_contract.py").read_text()
        self.assertIn("check_wheel(wheels[0], image_tag)", implementation)
        self.assertTrue(
            self.workflows["main.yml"].jobs["pypi"]["with"]["prebuilt-dist"]
        )
        self.assertTrue(
            self.workflows["release.yml"].jobs["pypi"]["with"]["prebuilt-dist"]
        )
        self.assertTrue(
            self.workflows["release.yml"].jobs["python-build"]["with"]["build-only"]
        )

    def test_first_tag_push_uses_head_instead_of_zero_before_sha(self) -> None:
        package = self.workflows["package-check.yml"]
        step = next(
            step
            for step in package.jobs["package"]["steps"]
            if step.get("name") == "Qualify the final candidate"
        )
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        previous = "a" * 40
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            executable = directory / "python"
            executable.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n',
                encoding="utf-8",
            )
            executable.chmod(0o755)
            capture = directory / "arguments"
            for before, expected in (("0" * 40, head), (previous, previous)):
                with self.subTest(before=before):
                    subprocess.run(
                        ["bash", "-e", "-c", step["run"]],
                        cwd=REPO_ROOT,
                        env={
                            **os.environ,
                            "PATH": f"{directory}:{os.environ['PATH']}",
                            "CAPTURE": str(capture),
                            "BASE_REF": before,
                            "GITHUB_SHA": head,
                            "MODE": "release",
                            "TAG": "v0.4.0",
                        },
                        check=True,
                    )
                    arguments = capture.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(
                        arguments[arguments.index("--base-ref") + 1], expected
                    )

    def test_prebuilt_publication_installs_qualification_dependency_before_verify(
        self,
    ) -> None:
        steps = self.publisher.jobs["pypi"]["steps"]
        install_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("name") == "Install qualification dependencies"
        )
        verify_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("name") == "Verify qualified source and package content"
        )
        publish_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("name") == "Publish verified package"
        )
        self.assertLess(install_index, verify_index)
        self.assertLess(verify_index, publish_index)
        install = steps[install_index]
        self.assertEqual(
            install["if"], "inputs.prebuilt-dist || inputs.channel != 'dev'"
        )
        self.assertIn("PyYAML==6.0.3", install["run"])
        self.assertIn("PyYAML==6.0.3", str(self.workflows["package-check.yml"].jobs))

    def test_installer_uses_isolated_home_without_runtime_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            wheel = Path(temporary) / "candidate.whl"
            wheel.touch()
            with (
                patch.dict(
                    os.environ,
                    {
                        "VLLM_SR_INSTALL_ROOT": "/outside",
                        "VLLM_SR_PIP_SPEC": "/outside.whl",
                        "BASH_ENV": "/outside",
                        "PYTHONPATH": "/outside",
                    },
                ),
                patch("check_cli_wheel.sys.platform", "linux"),
                patch("check_cli_wheel.venv.EnvBuilder.create"),
                patch(
                    "check_cli_wheel.subprocess.run",
                    side_effect=RuntimeError("stop before installation"),
                ) as run,
                self.assertRaisesRegex(RuntimeError, "stop before installation"),
            ):
                check_wheel(wheel)

            command = run.call_args.kwargs["args"]
            environment = run.call_args.kwargs["env"]
            self.assertEqual(command[:2], ["bash", str(REPO_ROOT / "install.sh")])
            self.assertEqual(command[command.index("--mode") + 1], "cli")
            self.assertEqual(command[command.index("--runtime") + 1], "skip")
            self.assertIn("--no-launch", command)
            self.assertEqual(
                command[command.index("--pip-spec") + 1], str(wheel.resolve())
            )
            for name in (
                "VLLM_SR_INSTALL_ROOT",
                "VLLM_SR_PIP_SPEC",
                "BASH_ENV",
                "PYTHONPATH",
            ):
                self.assertNotIn(name, environment)
            for option in ("--install-root", "--bin-dir"):
                self.assertTrue(
                    Path(command[command.index(option) + 1]).is_relative_to(
                        run.call_args.kwargs["cwd"]
                    )
                )
            self.assertEqual(environment["PIP_CONFIG_FILE"], os.devnull)
            self.assertNotEqual(Path(environment["HOME"]), Path.home())
            self.assertTrue(
                Path(environment["HOME"]).is_relative_to(run.call_args.kwargs["cwd"])
            )

    def test_windows_keeps_the_direct_wheel_installation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            wheel = Path(temporary) / "candidate.whl"
            wheel.touch()
            with (
                patch("check_cli_wheel.sys.platform", "win32"),
                patch("check_cli_wheel.venv.EnvBuilder.create") as create,
                patch(
                    "check_cli_wheel.subprocess.run",
                    side_effect=RuntimeError("stop before installation"),
                ) as run,
                self.assertRaisesRegex(RuntimeError, "stop before installation"),
            ):
                check_wheel(wheel)

            create.assert_called_once()
            command = run.call_args.kwargs["args"]
            self.assertEqual(
                command[1:],
                [
                    "-I",
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    str(wheel.resolve()),
                ],
            )

    def _run_version_contract(
        self, *, channel: str, version: str, tag: str, snapshot: str
    ) -> subprocess.CompletedProcess[str]:
        contract = next(
            step
            for step in self.publisher.jobs["build"]["steps"]
            if step.get("id") == "contract"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "src" / "vllm-sr"
            project.mkdir(parents=True)
            (project / "pyproject.toml").write_text(
                f'version = "{version}"\n', encoding="utf-8"
            )
            (root / "config" / "recipes" / "built-in" / snapshot).mkdir(parents=True)
            result = subprocess.run(
                [
                    "bash",
                    "-e",
                    "-c",
                    contract["run"].replace("${{ github.event_name }}", "push"),
                ],
                cwd=project,
                env={
                    **os.environ,
                    "PACKAGE_CHANNEL": channel,
                    "RELEASE_VERSION": version,
                    "RELEASE_TAG": tag,
                    "INPUT_CATALOG_SNAPSHOT": "",
                    "GITHUB_OUTPUT": str(root / "output"),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                self.assertEqual(
                    (root / "output").read_text().strip(),
                    f"catalog_snapshot={snapshot}",
                )
            return result

    def test_dev_build_uses_latest_without_requiring_future_release_snapshot(
        self,
    ) -> None:
        result = self._run_version_contract(
            channel="dev", version="9.8.0.dev20260914000000", tag="", snapshot="latest"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_stable_release_keeps_minor_snapshot_and_tag_contract(self) -> None:
        for tag, expected in (("v0.3.0", 0), ("v0.2.0", 1)):
            result = self._run_version_contract(
                channel="stable", version="0.3.0", tag=tag, snapshot="v0.3"
            )
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_unknown_channel_fails_before_build(self) -> None:
        result = self._run_version_contract(
            channel="preview", version="0.3.0", tag="v0.3.0", snapshot="v0.3"
        )
        self.assertNotEqual(result.returncode, 0)


class ProjectMetadataTests(unittest.TestCase):
    def test_project_links_name_the_repository_and_the_docs_site(self) -> None:
        pyproject = REPO_ROOT / "src" / "vllm-sr" / "pyproject.toml"
        urls = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["urls"]
        self.assertEqual(
            urls,
            {
                "Homepage": "https://vllm-sr.ai",
                "Documentation": "https://vllm-sr.ai/docs/intro",
                "Repository": "https://github.com/vllm-project/semantic-router",
                "Issues": "https://github.com/vllm-project/semantic-router/issues",
            },
        )


if __name__ == "__main__":
    unittest.main()
