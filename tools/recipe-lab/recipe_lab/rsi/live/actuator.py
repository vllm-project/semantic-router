"""ActuatorPort that writes the active recipe where the router reads its config."""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml


class FileActuator:
    """Atomic write of the document, a ``.prev`` copy for rollback, optional reload hook.

    Only ``mode == "full"`` replaces the active file. Shadow and canary writes go
    to ``<path>.<mode>`` so an operator or sidecar can consume them without
    touching live traffic.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        reload_command: str | None = None,
        render=None,
    ) -> None:
        self.path = Path(path)
        self.reload_command = reload_command
        self.render = render  # document -> full config (e.g. embed into a base config)
        self._baseline: dict[str, Any] | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _target(self, mode: str) -> Path:
        return (
            self.path
            if mode == "full"
            else self.path.with_name(f"{self.path.name}.{mode}")
        )

    @staticmethod
    def _dump(path: Path, document: dict[str, Any]) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        os.replace(tmp, path)

    def apply(
        self,
        document: dict,
        *,
        mode: str = "full",
        traffic_percent: float = 100.0,
        base_document: dict | None = None,
    ) -> dict:
        live_canary = mode == "canary" and (
            self.render is not None or base_document is not None
        )
        target = self.path if live_canary else self._target(mode)
        before = target.read_bytes() if target.exists() else None
        if live_canary:
            baseline = (
                copy.deepcopy(base_document)
                if base_document is not None
                else (
                    copy.deepcopy(self._baseline)
                    if self._baseline is not None
                    else self.current_config()
                )
            )
            if not baseline or not baseline.get("recipes"):
                raise RuntimeError(
                    "cannot apply canary without a baseline configuration"
                )
            pct = max(1.0, min(99.0, float(traffic_percent)))
            if self.render is not None:
                rendered = self.render(
                    baseline,
                    canary_document=copy.deepcopy(document),
                    canary_percent=pct,
                )
            else:
                from recipe_lab.rsi.live.renderer import render_router_config

                rendered = render_router_config(
                    baseline,
                    baseline,
                    canary_document=copy.deepcopy(document),
                    canary_percent=pct,
                )
            traffic_percent = pct
            self._dump(target, rendered)
        else:
            if mode == "full" and before is not None:
                shutil.copyfile(target, target.with_name(target.name + ".prev"))
            self._dump(
                target,
                (
                    self.render(copy.deepcopy(document))
                    if self.render
                    else copy.deepcopy(document)
                ),
            )
        out: dict[str, Any] = {
            "status": "applied",
            "mode": mode,
            "path": str(target),
            "traffic_percent": traffic_percent,
        }
        if (mode == "full" or live_canary) and self.reload_command:
            r = subprocess.run(
                self.reload_command,
                shell=True,
                capture_output=True,
                text=True,
                check=False,
            )
            out["reload_exit"] = r.returncode
            if r.returncode != 0:
                out["status"] = "applied_reload_failed"
                out["reload_stderr"] = r.stderr[-300:]
                # the Router still runs what the file held, so put that back
                if before is not None:
                    target.write_bytes(before)
                    out["restored"] = True
                return out
        if mode == "full":
            self._baseline = copy.deepcopy(document)
        return out

    def rollback(self, version_id: str) -> dict:
        prev = self.path.with_name(self.path.name + ".prev")
        if not prev.exists():
            return {"status": "no_previous", "version_id": version_id}
        os.replace(prev, self.path)
        return {
            "status": "rolled_back",
            "version_id": version_id,
            "path": str(self.path),
        }

    def current_config(self) -> dict:
        if not self.path.exists():
            return {}
        cfg = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        if self.render:  # the evolving object is the recipe inside the router config
            from recipe_lab.rsi.live.renderer import RECIPE_NAME

            mine = [r for r in cfg.get("recipes", []) if r.get("name") == RECIPE_NAME]
            return {"recipes": mine[:1]} if mine else {}
        return cfg
