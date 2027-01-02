"""Optional diagnosis recorded before a candidate is proposed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.planes import PLANES, plane_for_layer

SCHEMA = "vllm-sr.rsi.diagnosis.v1"
DIAGNOSIS_NAME = "diagnosis.json"


def load_diagnosis(path: Path) -> dict[str, Any]:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("diagnosis must be a JSON object")
    return validate_diagnosis(payload)


def validate_diagnosis(
    payload: dict[str, Any], *, layer: str | None = None
) -> dict[str, Any]:
    summary = str(payload.get("summary") or "").strip()
    if not summary:
        raise ValueError("diagnosis.summary is required")
    findings = payload.get("findings") or []
    if not isinstance(findings, list):
        raise ValueError("diagnosis.findings must be a list")
    normalized = [_finding(item) for item in findings]
    recommended = str(payload.get("recommended_plane") or "").strip().lower()
    if recommended and recommended not in PLANES:
        raise ValueError(
            "diagnosis.recommended_plane must be routing, system, or model"
        )
    diagnosis = {
        "schema_version": SCHEMA,
        "summary": summary,
        "findings": normalized,
        "recommended_plane": recommended,
        "evidence": list(payload.get("evidence") or []),
    }
    if layer:
        diagnosis["campaign_plane"] = plane_for_layer(layer)
        diagnosis["aligned"] = (not recommended) or recommended == plane_for_layer(
            layer
        )
    return diagnosis


def write_diagnosis(workdir: Path, diagnosis: dict[str, Any]) -> Path:
    path = workdir.expanduser().resolve() / DIAGNOSIS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(diagnosis, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def read_recorded_diagnosis(workdir: Path) -> dict[str, Any] | None:
    path = workdir.expanduser().resolve() / DIAGNOSIS_NAME
    if not path.is_file():
        return None
    return load_diagnosis(path)


def _finding(item: Any) -> dict[str, Any]:
    if isinstance(item, str):
        text = item.strip()
        if not text:
            raise ValueError("diagnosis finding text is empty")
        return {"class": "note", "detail": text}
    if not isinstance(item, dict):
        raise ValueError("diagnosis finding must be a string or object")
    detail = str(item.get("detail") or item.get("summary") or "").strip()
    if not detail:
        raise ValueError("diagnosis finding.detail is required")
    return {
        "class": str(item.get("class") or item.get("class_name") or "note"),
        "detail": detail,
        "severity": str(item.get("severity") or "medium"),
    }
