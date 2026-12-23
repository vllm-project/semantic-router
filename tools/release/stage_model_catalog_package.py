#!/usr/bin/env python3
"""Stage built-in model catalog resources into the installable CLI package.

The latest catalog and its bundles are composed from ``recipes/`` when a wheel
or sdist is built (``tools/catalog/generate_model_catalog.py --cli-catalog``);
released snapshots under ``config/recipes/built-in/<version>`` are copied as
they are. Both land in the ignored ``cli.model_assets`` packaging workspace.
"""

from __future__ import annotations

import argparse
import filecmp
import re
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "config" / "recipes" / "built-in"
DESTINATION = REPO_ROOT / "src" / "vllm-sr" / "cli" / "model_assets"
CLI_ROOT = REPO_ROOT / "src" / "vllm-sr"
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from cli.model_bundle import MODEL_BUNDLE_FILES, model_bundle_digest  # noqa: E402

CATALOG_TOOLS = REPO_ROOT / "tools" / "catalog"

_VERSION_DIRECTORY = re.compile(r"^(?:latest|v\d+\.\d+)$")


def _shown(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resource_paths(version_dir: Path) -> tuple[Path, ...]:
    catalog_path = version_dir / "catalog.yaml"
    if not catalog_path.is_file():
        raise ValueError(f"built-in catalog is missing {_shown(catalog_path)}")
    document = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    assets = document.get("assets") if isinstance(document, dict) else None
    if not isinstance(assets, list) or not assets:
        raise ValueError(f"built-in catalog has no assets: {_shown(catalog_path)}")
    bundles: list[str] = []
    for asset in assets:
        bundle = asset.get("bundle") if isinstance(asset, dict) else None
        if (
            not isinstance(bundle, str)
            or Path(bundle).name != bundle
            or not re.fullmatch(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", bundle)
        ):
            raise ValueError(
                f"built-in catalog asset path is invalid: {_shown(catalog_path)}"
            )
        if bundle in bundles:
            raise ValueError(f"built-in catalog asset is duplicated: {bundle}")
        bundles.append(bundle)
        bundle_path = version_dir / bundle
        actual_digest = model_bundle_digest(bundle_path)
        expected_digest = asset.get("sha256")
        if actual_digest != expected_digest:
            raise ValueError(f"built-in catalog asset digest drifted: {bundle}")

    declared = {"catalog.yaml", *bundles}
    actual = {path.name for path in version_dir.iterdir()}
    if actual != declared:
        raise ValueError(
            "built-in catalog version contents differ from the declared assets; "
            f"missing={sorted(declared - actual)}, extra={sorted(actual - declared)}"
        )
    return (
        Path("catalog.yaml"),
        *(Path(bundle) / name for bundle in bundles for name in MODEL_BUNDLE_FILES),
    )


def _version_dirs(staging: Path) -> list[Path]:
    """The latest catalog, composed from recipes/ into staging, then each released snapshot."""
    released = (
        sorted(path for path in SOURCE.iterdir() if path.is_dir())
        if SOURCE.is_dir()
        else []
    )
    if any(path.name == "latest" for path in released):
        raise ValueError(
            "config/recipes/built-in/latest is composed from recipes/; remove it"
        )
    if str(CATALOG_TOOLS) not in sys.path:
        sys.path.insert(0, str(CATALOG_TOOLS))
    import generate_model_catalog  # noqa: PLC0415

    latest = staging / "latest"
    generate_model_catalog.write_cli_catalog(latest)
    return [latest, *released]


def _expected_files(staging: Path) -> dict[Path, Path]:
    expected: dict[Path, Path] = {}
    for version_dir in _version_dirs(staging):
        if not _VERSION_DIRECTORY.fullmatch(version_dir.name):
            raise ValueError(
                f"built-in catalog version directory is invalid: {version_dir.name}"
            )
        for relative in _resource_paths(version_dir):
            source = version_dir / relative
            if not source.is_file():
                raise ValueError(
                    f"built-in catalog is missing {version_dir.name}/{relative}"
                )
            expected[Path(version_dir.name) / relative] = source
    return expected


def _actual_resource_files() -> set[Path]:
    return {
        path.relative_to(DESTINATION)
        for path in DESTINATION.rglob("*")
        if path.is_file()
        and path.name != "__init__.py"
        and path.suffix != ".pyc"
        and "__pycache__" not in path.parts
    }


def check() -> int:
    with tempfile.TemporaryDirectory() as staging:
        return _check(_expected_files(Path(staging)))


def _check(expected: dict[Path, Path]) -> int:
    errors: list[str] = []
    for relative, source in expected.items():
        destination = DESTINATION / relative
        if not destination.is_file():
            errors.append(f"missing generated model asset: {relative}")
        elif not filecmp.cmp(source, destination, shallow=False):
            errors.append(f"stale generated model asset: {relative}")
    extra = sorted(_actual_resource_files() - set(expected))
    errors.extend(f"unexpected generated model asset: {relative}" for relative in extra)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


def stage() -> int:
    with tempfile.TemporaryDirectory() as staging:
        return _stage(_expected_files(Path(staging)))


def _stage(expected: dict[Path, Path]) -> int:
    for relative, source in expected.items():
        destination = DESTINATION / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    for relative in _actual_resource_files() - set(expected):
        (DESTINATION / relative).unlink()
    for directory in sorted(DESTINATION.rglob("*"), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    return _check(expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="reject staged package-resource drift"
    )
    args = parser.parse_args()
    return check() if args.check else stage()


if __name__ == "__main__":
    raise SystemExit(main())
