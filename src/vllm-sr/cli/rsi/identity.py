"""Identity of the source tree, config, model, adapter, and data."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from cli import __version__
from cli.rsi.contract import SCHEMA_VERSION
from cli.rsi.digest import directory_digest, file_digest, optional_digest


@dataclass(frozen=True)
class Identity:
    source_root: str
    source_revision: str
    source_digest: str
    config_path: str
    config_digest: str
    package_version: str
    model_root: str = ""
    model_digest: str = ""
    adapter_path: str = ""
    adapter_digest: str = ""
    data_path: str = ""
    data_digest: str = ""
    measure_path: str = ""
    measure_digest: str = ""

    def as_dict(self) -> dict[str, str]:
        payload = asdict(self)
        payload["schema_version"] = SCHEMA_VERSION
        return payload


def collect_identity(
    source_root: Path,
    config_path: Path,
    *,
    model_root: Path | None = None,
    adapter_path: Path | None = None,
    data_path: Path | None = None,
    measure_path: Path | None = None,
) -> Identity:
    root = source_root.expanduser().resolve()
    config = config_path.expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError(f"config file not found: {config}")
    model = model_root.expanduser().resolve() if model_root else None
    adapter = adapter_path.expanduser().resolve() if adapter_path else None
    data = data_path.expanduser().resolve() if data_path else None
    measure = measure_path.expanduser().resolve() if measure_path else None
    return Identity(
        source_root=str(root),
        source_revision=_git_revision(root),
        source_digest=_source_digest(root),
        config_path=str(config),
        config_digest=file_digest(config),
        package_version=__version__,
        model_root=str(model) if model else "",
        model_digest=optional_digest(model),
        adapter_path=str(adapter) if adapter else "",
        adapter_digest=optional_digest(adapter),
        data_path=str(data) if data else "",
        data_digest=optional_digest(data),
        measure_path=str(measure) if measure else "",
        measure_digest=optional_digest(measure),
    )


def _git_revision(root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    revision = completed.stdout.strip()
    if completed.returncode != 0 or not revision:
        return "unknown"
    return revision


def _source_digest(root: Path) -> str:
    tree = _git_output(root, ["rev-parse", "HEAD^{tree}"])
    dirty = _git_output(root, ["status", "--porcelain"])
    if tree is not None:
        checksum = hashlib.sha256()
        checksum.update(tree.encode())
        checksum.update(b"\0")
        checksum.update((dirty or "").encode())
        return checksum.hexdigest()
    return directory_digest(root)


def _git_output(root: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()
