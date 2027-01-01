"""Actuator over vllm-sr management API (GET/PUT config + If-Match)."""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml


def _ensure_vllm_sr_cli() -> None:
    """Put the in-tree vllm-sr CLI package on sys.path when needed."""
    try:
        import cli.router_management_client  # noqa: F401

        return
    except ImportError:
        pass
    here = Path(__file__).resolve()
    # .../semantic-router/tools/recipe-lab/recipe_lab/rsi/live/mgmt_actuator.py
    # -> semantic-router/src/vllm-sr
    for up in here.parents:
        cand = up / "src" / "vllm-sr"
        if (cand / "cli" / "router_management_client.py").exists():
            p = str(cand)
            if p not in sys.path:
                sys.path.insert(0, p)
            return
    raise ImportError(
        "RouterManagementClient not found; add semantic-router/src/vllm-sr to PYTHONPATH"
    )


class ManagementActuator:
    """Apply rendered router configs through ``PUT /api/v1/config`` with ETag."""

    def __init__(
        self,
        endpoint: str,
        *,
        token: str | None = None,
        render: Callable[..., dict[str, Any]] | None = None,
        mode: str = "replace",
    ) -> None:
        _ensure_vllm_sr_cli()
        from cli.router_management_client import RouterManagementClient

        # Large fullblood configs need a longer round-trip than the CLI default 15s.
        self.client = RouterManagementClient(endpoint, timeout=120, token=token)
        self.render = render
        self.mode = mode
        self._etag: str | None = None
        self._last_full: dict[str, Any] | None = None
        self._baseline: dict[str, Any] | None = None

    def _pull(self) -> dict[str, Any]:
        resp = self.client.get_config()
        self._etag = resp.etag or self._etag
        payload = resp.payload
        if isinstance(payload, dict) and "yaml" in payload and len(payload) <= 3:
            payload = yaml.safe_load(payload["yaml"]) or {}
        if not isinstance(payload, dict):
            raise RuntimeError(f"unexpected management config payload: {type(payload)}")
        self._last_full = copy.deepcopy(payload)
        return payload

    def current_config(self) -> dict:
        cfg = self._pull()
        if self.render:
            from recipe_lab.rsi.live.renderer import RECIPE_NAME

            mine = [r for r in cfg.get("recipes", []) if r.get("name") == RECIPE_NAME]
            return {"recipes": mine[:1]} if mine else {}
        return cfg

    def apply(
        self,
        document: dict,
        *,
        mode: str = "full",
        traffic_percent: float = 100.0,
        base_document: dict | None = None,
    ) -> dict:
        if mode == "shadow":
            return {
                "status": "skipped_non_full",
                "mode": mode,
                "traffic_percent": traffic_percent,
            }
        if mode == "canary":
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
                full = self.render(
                    baseline,
                    canary_document=copy.deepcopy(document),
                    canary_percent=pct,
                )
            else:
                from recipe_lab.rsi.live.renderer import render_router_config

                full = render_router_config(
                    baseline,
                    baseline,
                    canary_document=copy.deepcopy(document),
                    canary_percent=pct,
                )
            traffic_percent = pct
        elif mode == "full":
            full = (
                self.render(copy.deepcopy(document))
                if self.render is not None
                else copy.deepcopy(document)
            )
        else:
            return {
                "status": "skipped_non_full",
                "mode": mode,
                "traffic_percent": traffic_percent,
            }
        if self._etag is None:
            self._pull()
        etag = self._etag or ""
        yaml_text = yaml.safe_dump(full, sort_keys=False)
        # Refresh etag via plan when the router exposes /plan; surface validation errors.
        try:
            plan = self.client.plan_config(yaml_text, self.mode)
            etag = plan.etag or etag
        except Exception as exc:
            if getattr(exc, "status", None) not in (404, 405, 501):
                raise
        try:
            result = self.client.apply_config(yaml_text, self.mode, etag)
        except Exception:
            # a refused apply can still have changed the stored config (a 503
            # persists it), so the next apply reads the ETag afresh
            self._etag = None
            raise
        self._etag = result.etag or etag
        self._last_full = full
        if mode == "full":
            self._baseline = copy.deepcopy(document)
        return {
            "status": "applied",
            "mode": mode,
            "traffic_percent": traffic_percent,
            "etag": self._etag,
            "result": result.payload if hasattr(result, "payload") else result,
        }

    def rollback(self, version_id: str) -> dict:
        if self._etag is None:
            self._pull()
        etag = self._etag or ""
        result = self.client.rollback_config(str(version_id), etag)
        self._etag = result.etag or etag
        return {
            "status": "rolled_back",
            "version_id": version_id,
            "result": result.payload,
        }
