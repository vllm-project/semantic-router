"""Read Router Replay records from the router's management API."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# Canonical management path (vllm-sr RouterManagementClient).
REPLAYS_PATH = "/api/v1/observability/replays"
PAGE = 100  # the API caps a page at 100 records


def _auth_headers(token: str | None = None) -> dict[str, str]:
    resolved = (
        token
        or os.environ.get("VSR_MGMT_TOKEN")
        or os.environ.get("VLLM_SR_API_KEY")
        or ""
    ).strip()
    if not resolved:
        return {"Accept": "application/json"}
    return {"Accept": "application/json", "Authorization": f"Bearer {resolved}"}


def fetch_records(
    base_url: str,
    *,
    max_records: int = 20000,
    timeout: float = 20.0,
    token: str | None = None,
) -> list[dict[str, Any]]:
    """Page through ``GET {base}/api/v1/observability/replays``."""
    root = base_url.rstrip("/")
    if root.endswith("/api/v1"):
        root = root[: -len("/api/v1")]
    out: list[dict[str, Any]] = []
    offset = 0
    headers = _auth_headers(token)
    while len(out) < max_records:
        q = urllib.parse.urlencode({"limit": PAGE, "offset": offset})
        req = urllib.request.Request(
            f"{root}{REPLAYS_PATH}?{q}",
            headers=headers,
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"router replay API HTTP {exc.code} at {root}{REPLAYS_PATH}"
            ) from exc
        page = body.get("data") or []
        out.extend(x for x in page if isinstance(x, dict))
        if len(page) < PAGE or not body.get("has_more"):
            break
        offset = int(body.get("next_offset") or (offset + PAGE))
    return out[:max_records]
