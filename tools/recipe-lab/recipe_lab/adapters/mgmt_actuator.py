"""Actuator adapter over vllm-sr RouterManagementClient (optional dependency)."""

from __future__ import annotations

from typing import Any


class ManagementActuator:
    """Wraps plan/apply/rollback when vllm-sr client is importable.

    Falls back to raising ImportError with install guidance otherwise.
    """

    def __init__(self, client: Any) -> None:
        self.client = client
        self._etag: str | None = None

    @classmethod
    def from_endpoint(cls, endpoint: str, token: str | None = None) -> "ManagementActuator":
        try:
            from cli.router_management_client import RouterManagementClient
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RouterManagementClient requires the vllm-sr CLI package on PYTHONPATH"
            ) from exc
        return cls(RouterManagementClient(endpoint, token=token))

    def current_config(self) -> dict:
        doc, etag = self.client.get_config()
        self._etag = etag
        return doc

    def apply(
        self,
        document: dict,
        *,
        mode: str = "full",
        traffic_percent: float = 100.0,
    ) -> dict:
        # mode/traffic_percent are recorded for RSI saga; management API apply
        # installs the document. Canary percentage is enforced by RSI Guard
        # until the router exposes native canary traffic splitting.
        plan = self.client.plan_config(document)
        etag = plan.get("etag") or self._etag
        result = self.client.apply_config(document, etag=etag)
        self._etag = result.get("etag") or etag
        return {
            "status": "applied",
            "mode": mode,
            "traffic_percent": traffic_percent,
            "result": result,
        }

    def rollback(self, version_id: str) -> dict:
        # version_id is the RSI logical id; callers should pass the router
        # config version number when integrating with config_versions.
        result = self.client.rollback_config(version_id)
        return {"status": "rolled_back", "version_id": version_id, "result": result}
