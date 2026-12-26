#!/usr/bin/env python3
"""Verify that two wheel builds from one checkout pin their own commits."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(*args: str, cwd: Path) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def wheel_revision(project: Path, output: Path) -> str:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            str(output),
        ],
        cwd=project,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    wheels = list(output.glob("*.whl"))
    if len(wheels) != 1:
        raise AssertionError(f"expected one wheel, found {len(wheels)}")
    with zipfile.ZipFile(wheels[0]) as wheel:
        for line in wheel.read("cli/source_revision.py").decode().splitlines():
            if line.startswith("SOURCE_REVISION = "):
                return line.partition('"')[2].partition('"')[0]
    raise AssertionError("wheel has no source revision")


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        project = root / "src/vllm-sr"
        project.mkdir(parents=True)
        copy(ROOT / "src/vllm-sr/build_support.py", project / "build_support.py")
        (project / "cli").mkdir()
        (project / "cli/source_revision.py").write_text('SOURCE_REVISION = ""\n')
        (project / "cli/__init__.py").write_text("")
        (project / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools", "wheel"]\n'
            'build-backend = "setuptools.build_meta"\n'
            '[project]\nname = "source-pin-rebuild-test"\nversion = "0.0.1"\n'
            '[tool.setuptools]\npackages = ["cli"]\n'
            '[tool.setuptools.cmdclass]\nbuild_py = "build_support.BuildPy"\n'
        )
        copy(
            ROOT / "tools/ci/prepare_dev_package.py",
            root / "tools/ci/prepare_dev_package.py",
        )
        copy(
            ROOT
            / "src/semantic-router/pkg/configschema/router-config-v0.5.schema.json",
            root
            / "src/semantic-router/pkg/configschema/router-config-v0.5.schema.json",
        )
        copy(
            ROOT / "src/model-runtime/vllm_srun/registry/releases.generated.json",
            root / "src/model-runtime/vllm_srun/registry/releases.generated.json",
        )
        copy(
            ROOT / "config/fragments/algorithm/selection/latency-aware.yaml",
            root / "config/fragments/algorithm/selection/latency-aware.yaml",
        )
        (root / "README.md").write_text("first\n")
        run("git", "init", "-q", cwd=root)
        run("git", "add", ".", cwd=root)
        run(
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "first",
            cwd=root,
        )
        first = run("git", "rev-parse", "HEAD", cwd=root)
        output = root / "dist"
        if wheel_revision(project, output) != first:
            raise AssertionError("first wheel does not record its checkout commit")

        (root / "README.md").write_text("second\n")
        run("git", "add", "README.md", cwd=root)
        run(
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "second",
            cwd=root,
        )
        second = run("git", "rev-parse", "HEAD", cwd=root)
        if first == second or wheel_revision(project, output) != second:
            raise AssertionError("rebuild reused the previous checkout commit")


if __name__ == "__main__":
    main()
