"""Actuator over vllm-sr management API (GET/PUT config + If-Match)."""

from __future__ import annotations

import copy
import os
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
        render: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        mode: str = "replace",
    ) -> None:
        _ensure_vllm_sr_cli()
        from cli.router_management_client import RouterManagementClient

        if token:
            os.environ.setdefault("VSR_MGMT_TOKEN", token)
        # Large fullblood configs need a longer round-trip than the CLI default 15s.
        self.client = RouterManagementClient(endpoint, timeout=120)
        self.render = render
        self.mode = mode
        self._etag: str | None = None
        self._last_full: dict[str, Any] | None = None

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
        self, document: dict, *, mode: str = "full", traffic_percent: float = 100.0
    ) -> dict:
        # Shadow/canary side files are not a management API concept: fall back to
        # embedding only on full traffic; non-full is recorded as a no-op apply of
        # the rendered hybrid only when mode == "full".
        if mode != "full":
            return {
                "status": "skipped_non_full",
                "mode": mode,
                "traffic_percent": traffic_percent,
            }
        full = (
            self.render(copy.deepcopy(document))
            if self.render
            else copy.deepcopy(document)
        )
        if self._etag is None:
            self._pull()
        etag = self._etag or ""
        yaml_text = yaml.safe_dump(full, sort_keys=False)
        # Refresh etag via plan when possible.
        try:
            plan = self.client.plan_config(yaml_text, self.mode)
            etag = plan.etag or etag
        except Exception:
            pass
        try:
            result = self.client.apply_config(yaml_text, self.mode, etag)
        except Exception:
            # a refused apply can still have changed the stored config (a 503
            # persists it), so the next apply reads the ETag afresh
            self._etag = None
            raise
        self._etag = result.etag or etag
        self._last_full = full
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
