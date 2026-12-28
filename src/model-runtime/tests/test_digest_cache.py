"""The verified-digest cache (``--digest-cache``): a file is hashed again whenever it may have changed.

Every installed family's fixture variants run here: with the cache on,
verification must give exactly what it gives without it.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import stat
import time
from functools import partial
from pathlib import Path

import pytest
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PackageError
from vllm_srun.plugins import registry
from vllm_srun.plugins.base import PackageRef, RegistryOptions
from vllm_srun.registry import artifacts
from vllm_srun.registry.artifacts import (
    digest_counts,
    sha256_file,
    sha256_files,
    use_digest_cache,
)
from vllm_srun.runtime import Runtime
from vllm_srun.testing.fixtures import write_fixture

from .conftest import start_runtime

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
posix = pytest.mark.skipif(
    not hasattr(os, "geteuid"), reason="Windows files have no POSIX owner and mode"
)
# Cache entries another user could write: (mode, how far the owner is from us, why).
UNSAFE = {
    "group-writable": (0o770, 0, "other users can write it"),
    "others-writable": (0o702, 0, "other users can write it"),
    "another-owner": (0o700, 1, "it is owned by another user"),
}


@pytest.fixture(autouse=True)
def no_cache_afterwards():
    yield
    use_digest_cache(None)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A digest cache that records files written just now, as the tests' files are."""
    monkeypatch.setattr(artifacts, "RACY_NS", -1)
    return use_digest_cache(str(tmp_path / "digests"))


def counted(call):
    """``call()``'s result, with the files it hashed and the digests it reused."""
    hashed, reused = digest_counts()
    result = call()
    now_hashed, now_reused = digest_counts()
    return result, now_hashed - hashed, now_reused - reused


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flip_in_place(path: Path) -> None:
    """Change one byte without changing the size, then put the old mtime back."""
    before = os.stat(path)
    with path.open("r+b") as stream:
        stream.seek(before.st_size // 2)
        byte = stream.read(1)
        stream.seek(before.st_size // 2)
        stream.write(bytes([byte[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def write_in_place(path: Path) -> None:
    with path.open("r+b") as stream:
        stream.write(b"\xff")


def grow(path: Path) -> None:
    with path.open("ab") as stream:
        stream.write(b"\0")


def replace_keeping_mtime(path: Path) -> None:
    before = os.stat(path)
    other = path.with_name(path.name + ".new")
    other.write_bytes(bytes(reversed(path.read_bytes())))
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(other, path)


def link(path: Path) -> None:
    os.link(path, path.with_name(path.name + ".link"))


def test_an_unchanged_file_is_hashed_once(cache, tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(os.urandom(1 << 20))
    first = counted(lambda: sha256_file(path))
    second = counted(lambda: sha256_file(path))
    assert first == (digest(path), 1, 0)
    assert second == (digest(path), 0, 1)
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "change",
    [flip_in_place, write_in_place, grow, replace_keeping_mtime, link],
    ids=lambda change: change.__name__,
)
def test_every_change_to_a_file_is_hashed_again(cache, tmp_path, change):
    path = tmp_path / "weights.bin"
    path.write_bytes(os.urandom(1 << 20))
    sha256_file(path)
    # The fixture disables the recent-write guard. Wait for a distinguishable
    # ctime on this filesystem before applying the one mutation under test.
    previous = path.stat().st_ctime_ns
    probe = tmp_path / "clock"
    deadline = time.monotonic() + 3
    while True:
        probe.touch()
        if probe.stat().st_ctime_ns > previous:
            break
        if time.monotonic() >= deadline:
            pytest.fail("temporary filesystem ctime did not advance within 3 seconds")
        time.sleep(0.001)
    change(path)
    assert counted(lambda: sha256_file(path)) == (digest(path), 1, 0)
    assert counted(lambda: sha256_file(path)) == (digest(path), 0, 1)


def test_a_file_changed_in_the_last_two_seconds_is_not_recorded(tmp_path):
    directory = use_digest_cache(str(tmp_path / "digests"))
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    assert counted(lambda: sha256_file(path)) == (digest(path), 1, 0)
    assert counted(lambda: sha256_file(path)) == (digest(path), 1, 0)
    assert list(directory.iterdir()) == []


def test_a_file_written_while_it_is_hashed_is_not_recorded(
    cache, tmp_path, monkeypatch
):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"first")
    hash_file = artifacts._hash

    def written_meanwhile(target):
        value = hash_file(target)
        target.write_bytes(b"second")
        return value

    monkeypatch.setattr(artifacts, "_hash", written_meanwhile)
    sha256_file(path)
    monkeypatch.setattr(artifacts, "_hash", hash_file)
    assert list(cache.iterdir()) == []
    assert counted(lambda: sha256_file(path)) == (digest(path), 1, 0)


@pytest.mark.parametrize(
    "record",
    ["not json", '["a list"]', None],
    ids=["malformed", "not-an-object", "another-path"],
)
def test_a_record_that_does_not_match_is_a_miss(cache, tmp_path, record):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    sha256_file(path)
    (stored,) = cache.iterdir()
    entry = json.loads(stored.read_text(encoding="utf-8"))
    if record is None:
        entry["path"] = str(tmp_path / "other.bin")
        entry["sha256"] = "0" * 64
        record = json.dumps(entry)
    stored.write_text(record, encoding="utf-8")
    assert counted(lambda: sha256_file(path)) == (digest(path), 1, 0)
    assert counted(lambda: sha256_file(path)) == (digest(path), 0, 1)


def test_without_a_cache_every_file_is_hashed_and_nothing_is_written(tmp_path):
    assert use_digest_cache(None) is None
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    for _ in range(2):
        assert counted(lambda: sha256_file(path)) == (digest(path), 1, 0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["weights.bin"]


def test_parallel_hashing_reuses_every_record(cache, tmp_path):
    for index in range(12):
        (tmp_path / f"part-{index}.bin").write_bytes(
            bytes([index]) * (index * 4099 + 1)
        )
    paths = {path.name: path for path in sorted(tmp_path.glob("part-*.bin"))}
    expected = {name: digest(path) for name, path in paths.items()}
    assert counted(lambda: sha256_files(paths)) == (expected, 12, 0)
    assert counted(lambda: sha256_files(paths)) == (expected, 0, 12)
    assert len(list(cache.glob("*.json"))) == 12


def test_a_cache_that_cannot_be_written_warns_once_and_still_hashes(
    cache, tmp_path, monkeypatch, caplog
):
    def refused(**_):
        raise PermissionError("read-only")

    monkeypatch.setattr(artifacts.tempfile, "mkstemp", refused)
    paths = []
    for index in range(2):
        paths.append(tmp_path / f"part-{index}.bin")
        paths[-1].write_bytes(bytes([index]) * 10)
    with caplog.at_level(logging.WARNING, logger="vllm_srun"):
        for path in paths * 2:
            assert counted(partial(sha256_file, path)) == (digest(path), 1, 0)
    assert [r.getMessage() for r in caplog.records] == [
        f"cannot record verified digests in {cache}: read-only"
    ]


@pytest.mark.parametrize("where", ["a-file", "under-a-file"])
def test_a_cache_directory_that_cannot_be_created_is_not_used(tmp_path, caplog, where):
    blocker = tmp_path / "blocker"
    blocker.write_bytes(b"")
    directory = blocker if where == "a-file" else blocker / "digests"
    with caplog.at_level(logging.WARNING, logger="vllm_srun"):
        assert use_digest_cache(str(directory)) is None
    (message,) = [r.getMessage() for r in caplog.records]
    assert message.startswith(f"not using the digest cache {directory.resolve()}: ")
    assert message.endswith("; every file is hashed")
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    for _ in range(2):
        assert counted(partial(sha256_file, path)) == (digest(path), 1, 0)


@posix
@pytest.mark.parametrize(("mode", "shift", "reason"), UNSAFE.values(), ids=UNSAFE)
def test_a_cache_directory_other_users_can_write_is_not_used(
    tmp_path, monkeypatch, caplog, mode, shift, reason
):
    directory = tmp_path / "digests"
    directory.mkdir()
    directory.chmod(mode)
    owner = directory.stat().st_uid
    monkeypatch.setattr(os, "geteuid", lambda: owner + shift)
    with caplog.at_level(logging.WARNING, logger="vllm_srun"):
        assert use_digest_cache(str(directory)) is None
    assert [r.getMessage() for r in caplog.records] == [
        f"not using the digest cache {directory.resolve()}: {reason}; every file is hashed"
    ]


@posix
@pytest.mark.parametrize(("mode", "shift", "reason"), UNSAFE.values(), ids=UNSAFE)
def test_a_record_other_users_can_write_is_not_reused(
    cache, tmp_path, monkeypatch, caplog, mode, shift, reason
):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    sha256_file(path)
    (stored,) = cache.iterdir()
    stored.chmod(mode)
    owner = stored.stat().st_uid
    monkeypatch.setattr(os, "geteuid", lambda: owner + shift)
    with caplog.at_level(logging.WARNING, logger="vllm_srun"):
        assert counted(partial(sha256_file, path)) == (digest(path), 1, 0)
    assert [r.getMessage() for r in caplog.records] == [
        f"ignoring the digest record {stored}: {reason}"
    ]


def family_fixtures() -> list:
    """Every installed family's fixture variants; a family without a writer is a named skip."""
    params = []
    for name in registry.names("families"):
        family = registry.plugin("families", name).load()
        if not family.fixture_writer:
            skip = pytest.mark.skip(reason=f"{name} names no fixture writer")
            params.append(pytest.param((name, None), id=name, marks=skip))
            continue
        variants = importlib.import_module(family.fixture_writer).VARIANTS
        params += [pytest.param((name, v), id=f"{name}-{v}") for v in variants]
    return params


def verified(name: str, root: Path):
    """What the family's verification gives for the package at ``root``: its identity, or the refusal."""
    base = root.parent / f"{root.name}-base"
    options = RegistryOptions(base_path=base if base.is_dir() else None)
    family = registry.plugin("families", name).load()(options)
    try:
        return family.verify(PackageRef(root)).model_sha256
    except PackageError as exc:
        return f"refused: {exc}"


@pytest.mark.parametrize("fixture", family_fixtures())
def test_verification_with_the_cache_matches_verification_without_it(
    tmp_path, monkeypatch, fixture
):
    name, variant = fixture
    # Written before the cache is on: some writers hash what they write.
    root = write_fixture(tmp_path / "package", family=name, variant=variant)
    monkeypatch.setattr(artifacts, "RACY_NS", -1)
    use_digest_cache(str(tmp_path / "digests"))
    # decision2 and the bundles hash their manifest twice, so this run reuses one already.
    identity, hashed, reused = counted(lambda: verified(name, root))
    assert hashed > 0 and not identity.startswith("refused")
    assert counted(lambda: verified(name, root)) == (identity, 0, hashed + reused)

    largest = max(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.stat().st_size,
    )
    flip_in_place(largest)
    changed, hashed_again, _ = counted(lambda: verified(name, root))
    use_digest_cache(None)
    assert changed == verified(name, root) != identity
    assert hashed_again >= 1


def test_the_runtime_logs_each_verification(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(artifacts, "RACY_NS", -1)
    root = write_fixture(tmp_path / "package", family="vela3_pico")
    cache = str(tmp_path / "digests")
    lines = []
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="vllm_srun"):
            runtime = start_runtime(root, digest_cache=cache)
            runtime.stop()
        lines += [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("verified ")
        ]
    first, second = lines
    hashed = int(first.split("(")[1].split()[0])
    assert hashed > 0 and first.endswith(f"({hashed} files hashed, 0 digests reused)")
    assert second.endswith(f"(0 files hashed, {hashed} digests reused)")


def test_a_cache_that_cannot_be_used_does_not_stop_a_background_load(tmp_path, caplog):
    root = write_fixture(tmp_path / "package", family="vela3_pico")
    blocker = tmp_path / "digests"
    blocker.write_bytes(b"")
    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(root), device="cpu"),),
            digest_cache=str(blocker),
        )
    )
    with caplog.at_level(logging.WARNING, logger="vllm_srun"):
        runtime.start(background=True)
        runtime.wait(timeout=60)
    try:
        assert runtime.health.ready
    finally:
        runtime.stop()
    assert f"not using the digest cache {blocker.resolve()}: " in caplog.text
