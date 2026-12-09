"""Resolve declared edit spaces once, pinning the bytes replay and planning use."""

from pathlib import Path

from recipe_lab.actions.window_action import space_mapping
from recipe_lab.core.loop_evidence import check, digest, pinned_file

SCHEMA = "recipe-lab-edit-spaces-v1"


def _manifest_files(path, manifest):
    entries = manifest.get("files")
    check(
        set(manifest) == {"schema", "files"} and isinstance(entries, list) and entries,
        "expected a nonempty edit-space manifest",
    )
    seen = set()
    for entry in entries:
        check(
            isinstance(entry, dict) and set(entry) == {"file", "sha256"},
            "each edit-space pin needs file and sha256",
        )
        name = entry["file"]
        raw = pinned_file(path.parent, name, entry["sha256"])
        check(name not in seen, "duplicate edit-space filename in manifest")
        seen.add(name)
        yield path.parent / name, raw


def resolve(inputs):
    """Accept individual declarations, a dedicated directory or a frozen list."""
    files = []
    pinned = False
    for source in inputs:
        if isinstance(source, bytes):
            files.append((None, source))
            continue
        path = Path(source)
        if path.is_dir():
            members = sorted(
                p
                for p in path.iterdir()
                if p.suffix.lower() in {".json", ".yaml", ".yml"}
            )
            check(members, f"no edit spaces in {path}")
            for member in members:
                check(member.resolve().parent == path.resolve(), "external edit space")
                files.append((member, member.read_bytes()))
            continue
        raw = path.read_bytes()
        declared = space_mapping(raw)
        if declared.get("schema") == SCHEMA:
            files.extend(_manifest_files(path, declared))
            pinned = len(inputs) == 1
        else:
            files.append((path, raw))
    pins = [
        {"file": path.name if path else None, "sha256": digest(raw)}
        for path, raw in files
    ]
    folders = {path.parent.resolve() for path, _ in files if path}
    manifest = None
    if len(folders) == 1 and len({p["file"] for p in pins if p["file"]}) == len(files):
        manifest = {"schema": SCHEMA, "files": pins}
    return files, {"pinned": pinned, "files": pins, "manifest": manifest}


def proposal(path, member):
    if member is None:
        return path.read_bytes()
    files, scope = resolve([path])
    check(scope["pinned"], "--space-member requires a pinned edit-space manifest")
    for source, raw in files:
        if source.name == member:
            return raw
    raise ValueError("space member is missing from the manifest")
