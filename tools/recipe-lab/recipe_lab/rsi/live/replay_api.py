"""Read Router Replay records from the router's management API."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any

PAGE = 100  # the API caps a page at 100 records


def fetch_records(base_url: str, *, max_records: int = 20000, timeout: float = 20.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = 0
    while len(out) < max_records:
        q = urllib.parse.urlencode({"limit": PAGE, "offset": offset})
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/router_replay?{q}", timeout=timeout) as r:
            page = json.loads(r.read().decode("utf-8")).get("data") or []
        out.extend(x for x in page if isinstance(x, dict))
        if len(page) < PAGE:
            break
        offset += PAGE
    return out[:max_records]
