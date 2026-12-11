from __future__ import annotations

import errno
import hashlib
import multiprocessing
import signal
import sys

import httpx
import pytest
from huggingface_hub import constants
from huggingface_hub.utils import _http
from vllm_srun.registry.resolve import snapshot

REPO = "fixture/encoder"
REVISION = "e" * 40
FILENAME = "model.safetensors"
WEIGHTS = b"fixture model weights"
ETAG = hashlib.sha256(WEIGHTS).hexdigest()


def _cache_paths(cache):
    blobs = cache / "models--fixture--encoder" / "blobs"
    locks = cache / ".locks" / "models--fixture--encoder"
    blobs.mkdir(parents=True)
    locks.mkdir(parents=True)
    return blobs, locks


def _snapshot_from_mock_hub(monkeypatch, cache, get_weights, *, default_cache=False):
    def hub(request):
        if request.url.path == f"/api/models/{REPO}/tree/{REVISION}":
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": FILENAME,
                        "size": len(WEIGHTS),
                        "oid": "f" * 40,
                    }
                ],
            )
        assert request.url.path == f"/{REPO}/resolve/{REVISION}/{FILENAME}"
        if request.method == "HEAD":
            return httpx.Response(
                200,
                headers={
                    "X-Repo-Commit": REVISION,
                    "ETag": ETAG,
                    "Content-Length": str(len(WEIGHTS)),
                },
            )
        assert request.method == "GET"
        return get_weights()

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    with httpx.Client(transport=httpx.MockTransport(hub)) as client:
        monkeypatch.setattr(_http, "_GLOBAL_CLIENT", client)
        return snapshot(
            REPO, REVISION, [FILENAME], None if default_cache else cache, False
        )


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux cache locking")
@pytest.mark.parametrize("default_cache", [False, True])
def test_snapshot_recovers_abandoned_partials(monkeypatch, tmp_path, default_cache):
    from filelock import FileLock

    blobs, locks = _cache_paths(tmp_path)
    stale = [blobs / f"{ETAG}.{nonce}.incomplete" for nonce in ("1234abcd", "2345abcd")]
    for path in stale:
        path.write_bytes(WEIGHTS[:7])
    (locks / f"{ETAG}.lock").touch()

    active_etag = "a" * 64
    active = blobs / f"{active_etag}.3456abcd.incomplete"
    soft_etag = "b" * 64
    (locks / f"{soft_etag}.lock").write_text("123\nwriter\n")
    soft_locked = blobs / f"{soft_etag}.4567abcd.incomplete"
    unlocked = blobs / f"{'c' * 64}.5678abcd.incomplete"
    resumable = blobs / f"{ETAG}.incomplete"
    unrelated_blob = blobs / ("d" * 64)
    for path in (active, soft_locked, unlocked, resumable, unrelated_blob):
        path.write_bytes(b"keep")
    linked = blobs / f"{ETAG}.6789abcd.incomplete"
    linked.symlink_to(unrelated_blob)

    def get_weights():
        assert not any(path.exists() for path in stale)
        return httpx.Response(200, content=WEIGHTS)

    with FileLock(locks / f"{active_etag}.lock"):
        package = _snapshot_from_mock_hub(
            monkeypatch, tmp_path, get_weights, default_cache=default_cache
        )

    assert (package / FILENAME).read_bytes() == WEIGHTS
    assert not any(path.exists() for path in stale)
    for path in (active, soft_locked, unlocked, resumable, unrelated_blob):
        assert path.read_bytes() == b"keep"
    assert linked.is_symlink()


def _hold_partial_download(lock_path, partial, ready):
    from filelock import FileLock

    with FileLock(lock_path):
        partial.write_bytes(WEIGHTS[:7])
        ready.set()
        signal.pause()


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux cache locking")
def test_snapshot_recovers_when_waiting_for_the_interrupted_blob(monkeypatch, tmp_path):
    from filelock import FileLock

    blobs, locks = _cache_paths(tmp_path)
    partial = blobs / f"{ETAG}.1234abcd.incomplete"
    lock_path = locks / f"{ETAG}.lock"
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    holder = context.Process(
        target=_hold_partial_download, args=(lock_path, partial, ready)
    )
    acquire = FileLock._acquire

    def kill_holder_after_contention(lock):
        acquire(lock)
        if lock.is_locked:
            return
        # The Hub's real lock attempt in the waiting replica lost to the writer.
        assert lock.lock_file == str(lock_path)
        assert partial.is_file()
        holder.kill()
        holder.join(timeout=10)
        assert holder.exitcode == -signal.SIGKILL

    blocked_by_partial = []

    def get_weights():
        disk_full = partial.exists()
        blocked_by_partial.append(disk_full)
        if disk_full:
            raise OSError(errno.ENOSPC, "fixture cache is full")
        return httpx.Response(200, content=WEIGHTS)

    holder.start()
    try:
        assert ready.wait(
            timeout=10
        ), "interrupted replica did not acquire the blob lock"
        monkeypatch.setattr(FileLock, "_acquire", kill_holder_after_contention)
        package = _snapshot_from_mock_hub(monkeypatch, tmp_path, get_weights)
    finally:
        if holder.is_alive():
            holder.kill()
        holder.join(timeout=10)

    assert blocked_by_partial == [True, False]
    assert not partial.exists()
    assert hashlib.sha256((package / FILENAME).read_bytes()).hexdigest() == ETAG


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux cache locking")
def test_cleanup_preserves_partial_if_the_lock_path_was_replaced(monkeypatch, tmp_path):
    import fcntl

    from vllm_srun.registry.download_cache import reclaim_abandoned_downloads

    blobs, locks = _cache_paths(tmp_path)
    partial = blobs / f"{ETAG}.1234abcd.incomplete"
    partial.touch()
    lock = locks / f"{ETAG}.lock"
    lock.touch()
    flock = fcntl.flock

    def replace_lock(fd, operation):
        flock(fd, operation)
        lock.unlink()
        lock.touch()

    monkeypatch.setattr(fcntl, "flock", replace_lock)
    reclaim_abandoned_downloads(tmp_path, REPO)

    assert partial.is_file()


@pytest.mark.parametrize("offline, hub_offline", [(True, False), (False, True)])
def test_offline_snapshot_leaves_partial_downloads_untouched(
    monkeypatch, tmp_path, offline, hub_offline
):
    import huggingface_hub

    blobs, locks = _cache_paths(tmp_path)
    partial = blobs / f"{ETAG}.1234abcd.incomplete"
    partial.touch()
    (locks / f"{ETAG}.lock").touch()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", hub_offline)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda **_: str(tmp_path / REVISION)
    )

    assert snapshot(REPO, REVISION, [FILENAME], tmp_path, offline).name == REVISION
    assert partial.is_file()


@pytest.mark.parametrize(
    "filesystem, options, supported",
    [
        ("ext4", "rw", True),
        ("nfs4", "rw,vers=4.2,local_lock=none", True),
        ("nfs", "rw,vers=3,local_lock=flock", False),
        ("nfs", "rw,vers=3,nolock,local_lock=all", False),
        ("nfs4", "rw,vers=4.2", False),
        ("ceph", "rw", False),
    ],
)
def test_cleanup_requires_a_filesystem_with_shared_locks(
    filesystem, options, supported
):
    from vllm_srun.registry.download_cache import _mount_supports_flock

    assert _mount_supports_flock(filesystem, options) is supported
