#!/usr/bin/env python3
"""Report new contradictions between local Python pins, without installing them.

Only the unconditional numeric pins and half-open ranges used by these projects
are in scope. Unknown inputs do not establish compatibility. Read both trees
from the existing CI plan, never import the exporter or follow arbitrary -r paths.
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
import shlex
import subprocess
import sys
from functools import cache
from pathlib import Path

import tomllib

OMNI = "tools/models/vela_omni"
MMBERT = "src/training/model_embeddings/mmbert_32k"
PINS = f"{OMNI}/requirements.txt"
TRAIN = f"{MMBERT}/requirements.txt"
PROJECT = f"{MMBERT}/pyproject.toml"
CI = "tools/ci/training-test-requirements.txt"
HEADING = "### Python dependency compatibility (advisory)"
NAME = r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"
RELEASE = r"[0-9]+(?:\.[0-9]+){0,2}"


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(text: str) -> dict[str, str]:
    result = {}
    for line in text.splitlines():
        value = line.partition("#")[0].strip()
        if not value:
            continue
        match = re.fullmatch(rf"({NAME})\s*==\s*({RELEASE})", value)
        if not match or normalize(match[1]) in result:
            raise ValueError("Expected one exact pin per package")
        result[normalize(match[1])] = match[2]
    if not result:
        raise ValueError("Missing pins")
    return result


def differences(actual: dict[str, str], expected: dict[str, str]) -> set[str]:
    return {
        f"`{name}=={actual[name]}` conflicts with `{name}=={version}`"
        for name, version in expected.items()
        if release(actual[name]) != release(version)
    }


def exporter(requirements: str, source: str) -> set[str]:
    # Read only the literal (package, version) pairs in require_versions().
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef) or node.name != "require_versions":
            continue
        for loop in node.body:
            if isinstance(loop, ast.For) and isinstance(loop.target, ast.Tuple):
                pairs = ast.literal_eval(loop.iter)
                expected = pins("\n".join(f"{k}=={v}" for k, v in pairs))
                if {"torch", "torchaudio", "transformers"} <= expected.keys():
                    return differences(pins(requirements), expected)
    raise ValueError("Unrecognized exporter guard")


def cpu_build(requirements: str, dockerfile: str) -> set[str]:
    for line in re.sub(r"\\\r?\n", " ", dockerfile).splitlines():
        if not line.strip().startswith("RUN pip install "):
            continue
        args = shlex.split(line.partition("&&")[0], comments=True)
        if "https://download.pytorch.org/whl/cpu" not in args:
            continue
        cpu = pins("\n".join(arg for arg in args if "==" in arg))
        if {"torch", "torchaudio"} <= cpu.keys():
            return differences(pins(requirements), cpu)
    raise ValueError("Unrecognized CPU install")


def release(version: str) -> tuple[int, ...]:
    # Numeric release segments compare with zero padding (e.g. 4.58 == 4.58.0).
    parts = tuple(map(int, version.split(".")))
    return parts + (0,) * (3 - len(parts))


def outside_bounds(actual: dict[str, str], project: str) -> set[str]:
    conflicts = set()
    matched = False
    for item in tomllib.loads(project)["project"]["dependencies"]:
        match = re.fullmatch(
            rf"({NAME})\s*>=\s*({RELEASE})\s*,\s*<\s*({RELEASE})", item
        )
        if not match:
            raise ValueError("Unrecognized project requirement")
        name, lower, upper = normalize(match[1]), match[2], match[3]
        if name not in actual:
            continue
        matched = True
        if not release(lower) <= release(actual[name]) < release(upper):
            conflicts.add(f"`{name}=={actual[name]}` is outside `>={lower},<{upper}`")
    if not matched:
        raise ValueError("No pins overlap the project dependencies")
    return conflicts


def training(requirements: str, project: str) -> set[str]:
    return outside_bounds(pins(requirements), project)


def training_ci(requirements: str, project: str, ci: str) -> set[str]:
    lines = [line.partition("#")[0].strip() for line in ci.splitlines()]
    includes = [line for line in lines if line.startswith(("-r ", "--requirement "))]
    if (
        len(includes) != 1
        or posixpath.normpath(
            posixpath.join(posixpath.dirname(CI), includes[0].split(maxsplit=1)[1])
        )
        != TRAIN
    ):
        raise ValueError("Unrecognized training include")
    extra = pins("\n".join(line for line in lines if line not in includes))
    included = pins(requirements)
    common = {key: included[key] for key in included.keys() & extra.keys()}
    return differences(extra, common) | outside_bounds(extra, project)


CHECKS = (
    ("Vela Omni exporter", (PINS, f"{OMNI}/export.py"), exporter),
    ("Vela Omni CPU build", (PINS, f"{OMNI}/Dockerfile"), cpu_build),
    ("mmBERT", (TRAIN, PROJECT), training),
    ("Training CI extra pins", (TRAIN, PROJECT, CI), training_ci),
)
# These manifests often change in the same PR but have no equivalent local
# version guard. In particular, Safety depends on upstream package metadata.
UNVERIFIED = {
    "src/training/model_classifier/safety_classifier/requirements.txt": "Safety classifier",
    "tools/models/vela_halu/requirements.txt": "Vela Halu",
}


@cache
def blob(sha: str, path: str) -> str:
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Expected a full commit SHA")
    return subprocess.run(
        ["git", "cat-file", "blob", f"{sha}:{path}"],
        capture_output=True,
        check=True,
        timeout=5,
    ).stdout.decode()


def summary(plan: dict) -> str:
    changed = set(plan["paths"])
    rows = []
    for label, paths, check in CHECKS:
        if changed.isdisjoint(paths):
            continue
        try:
            before = check(*(blob(plan["base_sha"], path) for path in paths))
            after = check(*(blob(plan["source_sha"], path) for path in paths))
        except (
            KeyError,
            TypeError,
            ValueError,
            SyntaxError,
            subprocess.SubprocessError,
        ):
            result = "Unverified (missing or unsupported inputs)"
        else:
            result = "<br>".join(sorted(after - before)) or "No new conflicts"
        rows.append(f"| {label} | `{paths[-1]}` | {result} |")
    for path, label in UNVERIFIED.items():
        if path in changed:
            rows.append(f"| {label} | `{path}` | Unverified (no local version check) |")
    if not rows:
        return ""
    return "\n".join(
        [
            HEADING,
            "",
            "New conflicts relative to the PR base. This check compares local pins and bounds only.",
            "",
            "| Component | Contract or manifest | Result |",
            "| --- | --- | --- |",
            *rows,
        ]
    )


if __name__ == "__main__":
    try:
        report = summary(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        report = f"{HEADING}\n\nUnverified (could not read the CI plan)"
    if report:
        print(report)
