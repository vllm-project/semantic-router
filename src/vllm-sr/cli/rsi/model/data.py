"""Export a frozen training snapshot from labels, replay, or sr-bench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.digest import directory_digest

SOURCES = ("labels", "replay", "bench")


def export_snapshot(source: str, input_path: Path, output_dir: Path) -> dict[str, Any]:
    kind = source.strip().lower()
    if kind not in SOURCES:
        raise ValueError("data source must be labels, replay, or bench")
    records = _load_records(kind, input_path)
    if not records:
        raise ValueError("training snapshot is empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "vllm-sr.rsi-snapshot.v1",
        "source": kind,
        "split": "dev",
        "samples": len(records),
        "records": records_path.name,
    }
    (output_dir / "snapshot.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["path"] = str(output_dir.resolve())
    manifest["data_digest"] = directory_digest(output_dir)
    return manifest


def load_snapshot(path: Path) -> list[dict[str, Any]]:
    root = path.expanduser().resolve()
    records_path = root / "records.jsonl" if root.is_dir() else root
    if not records_path.is_file():
        raise ValueError("snapshot records.jsonl is missing")
    records = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("snapshot records must be JSON objects")
        records.append(_normalize_record(item))
    if not records:
        raise ValueError("training snapshot is empty")
    return records


def _load_records(kind: str, input_path: Path) -> list[dict[str, Any]]:
    path = input_path.expanduser().resolve()
    if kind == "bench":
        return _from_bench(path)
    if kind == "replay":
        return _from_replay(path)
    return _from_labels(path)


def _from_labels(path: Path) -> list[dict[str, Any]]:
    return [_normalize_record(item) for item in _read_documents(path)]


def _from_replay(path: Path) -> list[dict[str, Any]]:
    records = []
    for item in _read_documents(path):
        text = (
            item.get("text")
            or item.get("prompt")
            or item.get("query")
            or _message_text(item.get("messages"))
        )
        label = item.get("label") or item.get("decision") or item.get("model")
        records.append(_normalize_record({"text": text, "label": label, "raw": item}))
    return records


def _from_bench(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("bench export must be a JSON object")
    split = str(payload.get("split") or "")
    if split != "dev":
        raise ValueError(
            "holdout and non-dev bench exports cannot be used for training"
        )
    if payload.get("kind") not in {None, "training-matrix"}:
        raise ValueError("bench export must be a training-matrix")
    records = []
    for case in payload.get("cases") or []:
        if not isinstance(case, dict):
            continue
        split_name = str((case.get("metadata") or {}).get("split") or "dev")
        if split_name != "dev":
            raise ValueError("holdout cases cannot be exported for training")
        text = _message_text(case.get("messages")) or str(case.get("id") or "")
        label = str(case.get("answer") or "")
        records.append(_normalize_record({"text": text, "label": label}))
    return records


def _read_documents(path: Path) -> list[dict[str, Any]]:
    if path.is_dir():
        nested = path / "records.jsonl"
        if nested.is_file():
            path = nested
        else:
            raise ValueError(f"no records found in {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = []
        for line in text.splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "cases", "items", "replays"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    raise ValueError("input must be JSON or JSONL")


def _normalize_record(item: dict[str, Any]) -> dict[str, Any]:
    text = str(item.get("text") or _message_text(item.get("messages")) or "").strip()
    label = str(item.get("label") or item.get("answer") or "").strip()
    if not text or not label:
        raise ValueError("each training record needs text and label")
    return {"text": text, "label": label}


def _message_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    parts = []
    for message in messages:
        if isinstance(message, dict) and message.get("content"):
            parts.append(str(message["content"]))
    return "\n".join(parts)
