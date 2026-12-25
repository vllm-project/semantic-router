"""Regression tests for durable, scoped replay work."""

from pathlib import Path

import pytest

from recipe_lab import loop
from recipe_lab.core import durable
from recipe_lab.search import delivery_replay as dr


def test_failed_sync_does_not_publish_or_overwrite(tmp_path, monkeypatch):
    ledger = loop.Ledger(tmp_path)
    ledger.append({"kind": "measurement", "split": "dev"})
    before = ledger.path.read_bytes()
    source = tmp_path / "proof"
    source.write_bytes(b"abc")
    synced = []

    def fail(paths):
        synced.extend(paths)
        raise OSError("disk unavailable")

    monkeypatch.setattr(durable, "sync_files", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        ledger.append(
            {
                "kind": "measurement",
                "split": "dev",
                "evidence": {str(source): dr.digest(b"abc")},
            }
        )
    assert synced == [str(source)] and ledger.path.read_bytes() == before
    with pytest.raises(FileExistsError):
        durable.publish(source, b"replacement")
    assert Path(source).read_bytes() == b"abc"
