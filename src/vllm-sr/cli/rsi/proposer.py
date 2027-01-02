"""Proposer adapters. The campaign kernel never writes the candidate itself."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from cli.rsi.ports import ProposerPort

REQUEST_NAME = "propose-request.json"
RESULT_NAME = "propose-result.json"


class WorkspaceProposer:
    """Default adapter: Codex, InferRSI, or a human already wrote the candidate."""

    name = "workspace"

    def propose(self, request: dict[str, Any]) -> dict[str, Any]:
        workdir = Path(str(request.get("workdir") or ".")).expanduser()
        _write_request(workdir, request)
        return {
            "proposer": self.name,
            "status": "ready",
            "instruction": (
                "Edit only the mutable campaign surface, then run vllm-sr rsi round"
            ),
            "layer": request.get("layer"),
            "plane": request.get("plane"),
            "mutable": list(request.get("mutable") or []),
            "workdir": str(workdir),
        }


class CommandProposer:
    """Invoke an external proposer such as Codex or InferRSI through a command."""

    name = "command"

    def __init__(self, command: str) -> None:
        self.command = command

    def propose(self, request: dict[str, Any]) -> dict[str, Any]:
        workdir = Path(str(request.get("workdir") or ".")).expanduser().resolve()
        request_path = _write_request(workdir, request)
        result_path = workdir / RESULT_NAME
        env = os.environ.copy()
        env["VLLM_SR_RSI_WORKDIR"] = str(workdir)
        env["VLLM_SR_RSI_LAYER"] = str(request.get("layer") or "")
        env["VLLM_SR_RSI_PLANE"] = str(request.get("plane") or "")
        env["VLLM_SR_RSI_REQUEST"] = str(request_path)
        env["VLLM_SR_RSI_RESULT"] = str(result_path)
        completed = subprocess.run(
            shlex.split(self.command),
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(request.get("timeout") or 3600),
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "proposer failed").strip()
            raise ValueError(detail[-2000:])
        payload = _read_result(result_path, completed.stdout)
        payload.setdefault("proposer", self.name)
        payload.setdefault("status", "ready")
        payload.setdefault("workdir", str(workdir))
        return payload


def build_proposer(name: str | None = None) -> ProposerPort:
    chosen = (name or os.environ.get("VLLM_SR_RSI_PROPOSER_KIND") or "").strip().lower()
    command = os.environ.get("VLLM_SR_RSI_PROPOSER", "").strip()
    if chosen in {"", "auto"}:
        chosen = "command" if command else "workspace"
    if chosen == "workspace":
        return WorkspaceProposer()
    if chosen == "command":
        if not command:
            raise ValueError(
                "command proposer requires VLLM_SR_RSI_PROPOSER to name an executable"
            )
        return CommandProposer(command)
    raise ValueError("proposer must be workspace or command")


def _write_request(workdir: Path, request: dict[str, Any]) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / REQUEST_NAME
    path.write_text(
        json.dumps(request, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _read_result(path: Path, stdout: str) -> dict[str, Any]:
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
        raise ValueError("proposer result must be a JSON object")
    text = stdout.strip()
    if text.startswith("{"):
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    return {"stdout": text}
