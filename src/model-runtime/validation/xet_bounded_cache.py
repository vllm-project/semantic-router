"""Verify native Xet takeover with a disposable 2 MiB Linux cache.

Run explicitly from src/model-runtime with VLLM_SR_TEST_XET_CACHE_DIR set to
the mount path and pass validation/xet_bounded_cache.py to pytest.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import hf_xet
from huggingface_hub import constants, file_download
from tests.test_download_cache import (
    FILENAME,
    XET_DISK_FULL,
    _cache_paths,
    _interrupt_writer_on_contention,
    _snapshot_from_mock_hub,
)


def test_xet_snapshot_recovers_on_a_bounded_cache(monkeypatch, tmp_path):
    assert sys.platform == "linux", "the download cache uses Linux file locking"
    volume = os.environ.get("VLLM_SR_TEST_XET_CACHE_DIR")
    assert (
        volume is not None
    ), "set VLLM_SR_TEST_XET_CACHE_DIR to a disposable 2 MiB volume"

    weights = bytes(range(256)) * 6144
    abandoned = b"x" * (1024 * 1024)
    digest = hashlib.sha256(weights).hexdigest()
    endpoint = f"local://{tmp_path / 'cas'}"
    upload = hf_xet.XetSession().new_upload_commit(endpoint=endpoint)
    handle = upload.start_upload_bytes(weights, sha256=hf_xet.SKIP_SHA256)
    upload.wait_to_finish()
    xet_hash = handle.result().xet_info.hash
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", False)

    download = file_download.xet_get
    errors = []
    with TemporaryDirectory(dir=volume) as cache_dir:
        cache = Path(cache_dir)
        free = shutil.disk_usage(cache).free
        assert len(weights) <= free < len(weights) + len(abandoned)
        blobs, locks = _cache_paths(cache)
        partial = blobs / f"{digest}.1234abcd.incomplete"

        def observe_xet_download(**kwargs):
            try:
                download(**kwargs)
            except (OSError, RuntimeError) as error:
                assert partial.is_file()
                assert XET_DISK_FULL in str(error)
                errors.append(error)
                raise

        monkeypatch.setattr(file_download, "xet_get", observe_xet_download)
        with _interrupt_writer_on_contention(
            monkeypatch, locks / f"{digest}.lock", partial, abandoned
        ):
            package = _snapshot_from_mock_hub(
                monkeypatch, cache, None, weights=weights, xet=(xet_hash, endpoint)
            )

        assert len(errors) == 1
        assert not partial.exists()
        assert hashlib.sha256((package / FILENAME).read_bytes()).hexdigest() == digest
