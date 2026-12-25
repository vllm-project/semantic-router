"""Regression tests for durable, scoped replay work."""

from pathlib import Path

import pytest

from recipe_lab import loop
from recipe_lab.core import durable, workset
from recipe_lab.search import delivery_replay as dr


def test_measurement_index_is_private_and_refreshes_after_append(tmp_path):
    ledger = loop.Ledger(tmp_path)
    stats = {}
    row = {"kind": "measurement", "split": "dev", "cases": {"task": {}}}
    key = ledger.append(row)["record_id"]
    with workset.scope(metrics=stats):
        ledger.measure(key)["cases"].clear()
        assert ledger.measure(key) == row
        second = ledger.append(dict(row, cases={}))
        assert ledger.measure(second["record_id"]) == second
    assert stats["ledger_index_hits"] == 1 and stats["ledger_index_misses"] == 2
    ledger.path.write_bytes(ledger.path.read_bytes().replace(b"task", b"fake"))
    with workset.scope(), pytest.raises(ValueError, match="fingerprint"):
        ledger.measure(key)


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
