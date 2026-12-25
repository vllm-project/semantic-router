"""A replay hit must preserve the native observations, not a previous score."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from recipe_lab import loop
from recipe_lab.core import durable, workset
from recipe_lab.run.decision_cache import Decisions
from recipe_lab.search import delivery_replay as dr


def test_only_successful_exact_runtime_answers_are_reused():
    memo = Decisions(4096)
    path = "/v1/bundle"
    query = {
        "questions": {"q": {"type": "choice"}},
        "state": "abc",
        "options": {"deadline_ms": 1200, "max_tokens": 14},
        "model": "local",
    }
    task = {"id": "x", "decisions": query}
    result = {
        "id": "x",
        "status": 200,
        "decisions": {"model": "local", "answers": {"q": {"choice": "a"}}},
    }

    def resolve(reply, status=200):
        return memo.resolve(
            path,
            {},
            json.dumps({"tasks": [task]}).encode(),
            lambda: (status, "application/json", json.dumps(reply).encode()),
        )

    resolve({"results": []})
    resolve({"results": [dict(result, status=500)]})
    resolve({"results": [dict(result, id="other")]})
    resolve(
        {
            "results": [
                dict(
                    result,
                    decisions={"model": "local", "answers": {"q": {"error": "failed"}}},
                )
            ]
        }
    )
    resolve({"results": [result]}, 503)
    answer = resolve({"results": [result]})
    assert memo.stats["not_stored"] == 5 and not memo.stats["hits"]
    query["options"]["deadline_ms"] -= 10
    assert resolve({}) == answer
    query["options"]["max_tokens"] += 1
    assert resolve({}) != answer
    query["options"]["max_tokens"] -= 1
    query["state"] += "more"
    assert resolve({}) != answer
    query["state"] = "abc"
    query["questions"]["q"]["type"] = "score"
    assert resolve({}) != answer


def test_identical_concurrent_requests_share_only_one_inference():
    memo = Decisions(4096)
    ready, release = Event(), Event()
    query = b'{"questions":{"q":{}},"model":"frozen","state":"text"}'
    data = b'{"model":"frozen","answers":{"q":{"score":0}}}'

    def fetch():
        ready.set()
        assert release.wait(timeout=5)
        return 200, "application/json", data

    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(memo.resolve, "/v1/decisions", {}, query, fetch)
            for _ in range(2)
        ]
        assert ready.wait(timeout=5)
        release.set()
        assert jobs[0].result() == jobs[1].result()
    assert memo.stats["misses"] == memo.stats["hits"] == 1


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
