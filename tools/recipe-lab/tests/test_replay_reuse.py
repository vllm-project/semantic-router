"""A replay hit must preserve the native observations, not a previous score."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from recipe_lab import loop
from recipe_lab.core import durable, workset
from recipe_lab.run.decision_cache import Decisions
from recipe_lab.search import delivery_replay as dr
from recipe_lab.search import vector_cache
from tests.test_delivery_replay import inputs
from tests.test_maintained_recipes import bound
from tests.test_recipe_draft import PUBLIC, STRONG


def test_native_cache_is_shared_across_batches_but_not_inputs(tmp_path):
    doc, *_ = bound()
    messages = [{"role": "user", "content": "never cache this prompt"}]
    _, path, prefixes = inputs(tmp_path, doc, [("plan-hard", STRONG, messages)] * 2)
    rows = json.loads(path.read_bytes())["requests"]
    cache = tmp_path / "private"
    helper = tmp_path / "router"
    helper.write_bytes(b"pinned")
    calls = []

    def evaluate(key, cfg, parent):
        calls.append(key)
        assert (parent is None) == (key == "root")
        return [STRONG] * 2, ["f" * 64, dr.fingerprint(key)]

    def batch(keys, runtime="b" * 64):
        return dr.route_vectors(
            dict.fromkeys(keys, doc),
            rows,
            prefixes,
            helper,
            PUBLIC,
            STRONG,
            executor=evaluate,
            workers=2,
            cache_dir=cache,
            runtime=runtime,
        )[0]

    original = batch(["root", "a", "b"])
    calls.clear()
    stats = {}
    with workset.scope(metrics=stats):
        result = batch(["root", "b", "c", "a"])
    assert list(result) == ["root", "b", "c", "a"]
    assert calls == ["c"] and stats["vector_hits"] == 3
    assert all(result[k] == original[k] for k in original)
    assert result["c"]["policy_mask"] == "01"
    assert all(b"never cache" not in f.read_bytes() for f in cache.iterdir())
    for entry in cache.iterdir():
        entry.write_bytes(b"")
    calls.clear()
    assert batch(original) == original and len(calls) == 3
    calls.clear()
    batch(original, "d" * 64)
    helper.write_bytes(b"different")
    batch(original)
    prefixes.write_text(prefixes.read_text().replace("321", "322"))
    batch(original)
    rows[0]["duration_ms"] += 1
    batch(original)
    assert len(calls) == 12
    args = SimpleNamespace(replay_cache=cache)
    with pytest.raises(ValueError), vector_cache.session(args):
        pass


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


def test_sync_closed_evidence_keeps_source_bytes(tmp_path):
    source = tmp_path / "proof"
    source.write_bytes(b"original")
    durable.sync_files([source])
    assert source.read_bytes() == b"original"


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
