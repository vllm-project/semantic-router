"""Identity of the source tree, config, model, adapter, and data."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from cli import __version__
from cli.rsi.contract import SCHEMA_VERSION
from cli.rsi.digest import (
    SKIP_NAMES,
    directory_digest,
    file_digest,
    is_own,
    optional_digest,
)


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
    workdir: Path | None = None,
) -> Identity:
    root = source_root.expanduser().resolve()
    config = config_path.expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError(f"config file not found: {config}")
    model = model_root.expanduser().resolve() if model_root else None
    adapter = adapter_path.expanduser().resolve() if adapter_path else None
    data = data_path.expanduser().resolve() if data_path else None
    measure = measure_path.expanduser().resolve() if measure_path else None
    campaign = workdir.expanduser().resolve() if workdir else None
    # Identity tracks these on their own; as source they would freeze the
    # recipe and model layers' permitted edits.
    own = tuple(
        path
        for path in (config, model, adapter, data, measure, campaign)
        if path is not None
    )
    return Identity(
        source_root=str(root),
        source_revision=_git_revision(root),
        source_digest=_source_digest(root, own),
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


def _source_digest(root: Path, own: tuple[Path, ...]) -> str:
    """Digest the Git blob of every file under root, committed or not."""

    listed = _git_output(root, ["ls-tree", "-r", "-z", "HEAD"])
    changed = _git_output(
        root, ["diff", "-z", "--name-only", "--no-renames", "--relative", "HEAD"]
    )
    untracked = _git_output(root, ["ls-files", "-z", "--others", "--exclude-standard"])
    if listed is None or changed is None or untracked is None:
        return directory_digest(root, own)
    pending = {
        relative
        for relative in f"{changed}\0{untracked}".split("\0")
        if relative and not _skipped(root, relative, own)
    }
    blobs: dict[str, str] = {}
    for entry in listed.split("\0"):
        meta, _, relative = entry.partition("\t")
        if relative and relative not in pending and not _skipped(root, relative, own):
            blobs[relative] = meta.rsplit(" ", 1)[-1]
    # Hash working-tree files as Git would, so committing them keeps the digest.
    # Git resolves --stdin-paths from the repository top, so they go in absolute.
    # shortcut: --stdin-paths takes one path per line (git 2.34 has no -z), so a
    # path holding a newline falls back to the content digest.
    present = sorted(relative for relative in pending if (root / relative).is_file())
    paths = [str(root / relative) for relative in present]
    if any("\n" in path for path in paths):
        return directory_digest(root, own)
    if present:
        hashed = _git_output(
            root,
            ["hash-object", "--stdin-paths"],
            stdin="".join(f"{path}\n" for path in paths),
        )
        if hashed is None:
            return directory_digest(root, own)
        try:
            blobs.update(zip(present, hashed.split("\n"), strict=True))
        except ValueError:
            return directory_digest(root, own)
    checksum = hashlib.sha256()
    for relative in sorted(blobs):
        checksum.update(f"{blobs[relative]}\0{relative}\0".encode())
    return checksum.hexdigest()


def _skipped(root: Path, relative: str, own: tuple[Path, ...]) -> bool:
    if any(part in SKIP_NAMES for part in Path(relative).parts):
        return True
    return is_own(root / relative, own)


def _git_output(root: Path, args: list[str], stdin: str | None = None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            input=stdin,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()
