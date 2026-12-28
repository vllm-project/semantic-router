"""The real d3 model served on this machine (no hosted API, no key).

``LocalD3Client`` speaks to ``d3_server.py`` of a d3 package (the one shipped in
the model repo, or a fine-tuned package made by ``ft_trainer``). It takes the
questions the proposer builds (``choices`` list) and sends the package's own
format (``criteria`` map), so the proposer does not change. Answers are cached
on disk per model version: a new version never reads an old version's answers.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from recipe_lab.rsi.d3.client import D3Client, D3Error

LOCAL_URL = "http://127.0.0.1:8765/v1/systemone"


def to_package_question(q: Mapping[str, Any]) -> dict[str, Any]:
    """``choices: [{key, description}]`` becomes ``criteria: {key: description}``."""
    if q.get("type") != "choice" or "choices" not in q:
        return dict(q)
    out = {k: v for k, v in q.items() if k != "choices"}
    out["criteria"] = {str(c["key"]): c.get("description") for c in q["choices"]}
    return out


class LocalD3Client(D3Client):
    wants_meta = False

    def __init__(
        self,
        version: str = "base",
        *,
        url: str = LOCAL_URL,
        cache_dir: str | Path | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(
            model=f"local-d3:{version}",
            url=url,
            api_key="local",
            cache_dir=cache_dir,
            timeout=timeout,
            retries=3,
        )
        self.version = version

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.model,
            "state": state,
            "questions": {k: to_package_question(q) for k, q in questions.items()},
        }
        cp = self._cache_path(body)
        if cp is not None and cp.exists():
            self.cache_hits += 1
            return json.loads(cp.read_text())
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                answers = json.loads(r.read())["answers"]
        except urllib.error.HTTPError as e:
            raise D3Error(
                f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
            ) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise D3Error(f"local d3 not reachable: {e}") from None
        bad = {k: a for k, a in answers.items() if a.get("error")}
        if bad:
            raise D3Error(f"local d3 rejected: {json.dumps(bad)[:300]}")
        self.calls += 1
        if cp is not None:
            cp.write_text(json.dumps(answers))
        return answers

    def set_version(self, version: str) -> None:
        """A new served version: its answers must not mix with the old one's in the cache."""
        self.version = version
        self.model = f"local-d3:{version}"

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(
                self.url.rsplit("/v1/", 1)[0] + "/health", timeout=5
            ) as r:
                return json.loads(r.read()).get("status") == "ready"
        except Exception:
            return False
