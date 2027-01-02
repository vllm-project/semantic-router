"""RSI contracts the managed signal-model runtime depends on."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from cli.rsi.digest import directory_digest
from cli.rsi.ledger import Ledger
from cli.rsi.model.data import export_snapshot, load_snapshot
from cli.rsi.model.overlay import materialize_runtime_model
from cli.rsi.model.qualify import qualify_adapter
from cli.rsi.native_runtime import _ports
from cli.rsi.runtime import StartSpec

WEIGHTS = "decision_lora.safetensors"


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _adapter(root: Path, predictions: list[dict[str, str]]) -> Path:
    root.mkdir()
    (root / WEIGHTS).write_bytes(b"candidate")
    manifest = {
        "schema": "vllm-sr.signal-adapter.v1",
        "adapter_name": "decision",
        "base_revision": "local",
        "weights_file": WEIGHTS,
        "sha256": _sha(b"candidate"),
    }
    (root / "adapter.json").write_text(json.dumps(manifest), encoding="utf-8")
    _jsonl(root / "predictions.jsonl", predictions)
    return root


def test_overlay_is_a_link_free_package_with_matching_checksums(tmp_path):
    model = tmp_path / "model"
    (model / "assets").mkdir(parents=True)
    (model / "assets" / "card.txt").write_bytes(b"card")
    config = json.dumps({"adapters": {"decision": {"file": WEIGHTS}}}).encode()
    (model / "vela3_config.json").write_bytes(config)
    (model / WEIGHTS).write_bytes(b"frozen")
    sums = f"{_sha(config)}  vela3_config.json\n{_sha(b'frozen')}  {WEIGHTS}\n"
    (model / "SHA256SUMS").write_text(sums, encoding="utf-8")

    overlay = tmp_path / "overlay"
    result = materialize_runtime_model(
        model, _adapter(tmp_path / "adapter", []), overlay
    )

    assert result["signal_config"] == "vela3_config.json"
    assert not [path for path in overlay.rglob("*") if path.is_symlink()]
    assert (overlay / "assets" / "card.txt").read_bytes() == b"card"
    for line in (overlay / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        assert _sha((overlay / name).read_bytes()) == digest
    assert (model / WEIGHTS).read_bytes() == b"frozen"
    assert (model / "SHA256SUMS").read_text(encoding="utf-8") == sums


def test_router_runtime_state_does_not_change_the_source_digest(tmp_path):
    (tmp_path / "config.yaml").write_text("version: v0.5\n", encoding="utf-8")
    before = directory_digest(tmp_path)
    (tmp_path / ".vllm-sr").mkdir()
    (tmp_path / ".vllm-sr" / "router-replay.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "router-runtime.json").write_text("{}", encoding="utf-8")
    assert directory_digest(tmp_path) == before


def test_native_url_uses_the_port_the_router_listens_on(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("listeners:\n  - port: 31899\n", encoding="utf-8")
    spec = StartSpec(config, tmp_path, "rsi", 100, 1.0)
    assert _ports(spec) == (31899, 8180)


def test_qualify_matches_predictions_by_text(tmp_path):
    labels = tmp_path / "labels.jsonl"
    _jsonl(labels, [{"text": "one", "label": "a"}, {"text": "two", "label": "b"}])
    export_snapshot("labels", labels, tmp_path / "snapshot")
    rows = [{"text": "two", "prediction": "b"}, {"text": "one", "prediction": "a"}]
    adapter = _adapter(tmp_path / "adapter", rows)
    assert qualify_adapter(adapter, tmp_path / "snapshot")["accuracy"] == 1

    _jsonl(adapter / "predictions.jsonl", rows[:1])
    with pytest.raises(ValueError, match="does not cover"):
        qualify_adapter(adapter, tmp_path / "snapshot")


def test_unicode_line_separators_stay_inside_one_record(tmp_path):
    text = "first\u2028second\u0085third"
    labels = tmp_path / "labels.jsonl"
    _jsonl(labels, [{"text": text, "label": "a"}])
    export_snapshot("labels", labels, tmp_path / "snapshot")
    assert load_snapshot(tmp_path / "snapshot") == [{"text": text, "label": "a"}]

    ledger = Ledger(tmp_path / "state")
    ledger.append("round", {"reason": text})
    assert ledger.read()[0]["reason"] == text
