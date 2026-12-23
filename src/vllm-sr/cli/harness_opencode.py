"""Point OpenCode at a Router gateway, as `vllm-sr connect opencode` does.

OpenCode reads its global configuration from opencode.json in its config
directory ($XDG_CONFIG_HOME/opencode, by default ~/.config/opencode). The
command owns one provider there, vllm-sr, and the default model, and leaves
every other provider and setting as it was. The file names the variable that
holds the key, never the key. OpenCode 2 takes a provider under `providers`,
with a runtime package and its settings; OpenCode 1 takes one under `provider`,
with an npm package and its options, which OpenCode 2 still reads (2.6.6). A
provider written in one shape is never mixed with the other.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any

from cli import harness_connect as hc

PROVIDER = hc.PROVIDER
FILE = "opencode.json"
STORED_KEY = (
    f"OpenCode holds a credential of its own for {PROVIDER}, which it sends in"
    " place of the key opencode.json names"
)
# OpenCode's Chat Completions runtime for an OpenAI-compatible endpoint
PACKAGE = "@opencode/ai/providers/openai-compatible"
NPM = "@ai-sdk/openai-compatible"
# What `opencode run` needs for the check: no update or model-list fetch, and none
# of the plugins a user's install would load
QUIET = {
    "OPENCODE_DISABLE_AUTOUPDATE": "1",
    "OPENCODE_DISABLE_MODELS_FETCH": "1",
    "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
}
# The configuration OpenCode layers over its files for one run.
CONTENT_VARIABLE = "OPENCODE_CONFIG_CONTENT"
# The major version from which OpenCode takes `providers`, and names its shell
# tool shell
PROVIDERS_SINCE = 2


def config_dir(env: dict[str, str]) -> Path:
    base = env.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "opencode"


def data_dir(env: dict[str, str]) -> Path:
    base = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "opencode"


def database(env: dict[str, str]) -> Path:
    """The database a release of OpenCode reads: $OPENCODE_DB (relative to its
    data directory), else opencode.db there."""
    named = Path(env.get("OPENCODE_DB") or "opencode.db")
    return named if named.is_absolute() else data_dir(env) / named


def stored_key(env: dict[str, str]) -> bool:
    """Whether OpenCode holds a credential for PROVIDER, which it sends before
    the provider's key: a row of OpenCode 2's credential table, or, while no
    database has that table yet (OpenCode 1, or 2 before it imports the file),
    an entry of auth.json. Only whether one is there is read, never its value."""
    db = database(env)
    try:
        with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'credential'"
            ).fetchone():
                return bool(
                    conn.execute(
                        "SELECT 1 FROM credential WHERE integration_id = ? LIMIT 1",
                        [PROVIDER],
                    ).fetchone()
                )
    except sqlite3.Error:
        pass
    try:
        auth = json.loads(hc.read(data_dir(env) / "auth.json") or "{}")
    except (ValueError, TypeError):
        return False
    return isinstance(auth, dict) and PROVIDER in auth


def major(env: dict[str, str]) -> int:
    """OpenCode's major version as `opencode --version` says it, the current one
    when there is no opencode to ask."""
    found = shutil.which("opencode", path=env.get("PATH"))
    if found is None:
        return PROVIDERS_SINCE
    try:
        said = subprocess.run(
            [found, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return PROVIDERS_SINCE
    version = re.search(r"(\d+)\.\d+\.\d+", said)
    return int(version.group(1)) if version else PROVIDERS_SINCE


def model_key(model: str) -> str:
    """The key of the provider's model entry, the name OpenCode gives it after the
    provider's: auto for vllm-sr/auto."""
    return re.sub(r"[^\w.-]+", "-", model.removeprefix(f"{PROVIDER}/")) or "auto"


def provider(
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None,
    max_tokens: int,
    version: int = PROVIDERS_SINCE,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The provider entry: the gateway's Chat Completions API, the variable its key
    is in (a placeholder for a listener without keys, since OpenCode sends a key
    either way), and one model, the entrypoint, with the window OpenCode compacts
    at and the output limit it asks for."""
    limit: dict[str, int] = {"output": max_tokens}
    if context_window:
        limit = {"context": context_window, **limit}
    base_url = gateway.rstrip("/") + "/v1"
    if version < PROVIDERS_SINCE:
        options: dict[str, Any] = {
            "baseURL": base_url,
            "apiKey": f"{{env:{key_env}}}" if key_env else hc.NO_KEY,
        }
        if headers:
            options["headers"] = headers
        return {
            "npm": NPM,
            "name": "vLLM Semantic Router",
            "options": options,
            "models": {model_key(model): {"id": model, "name": model, "limit": limit}},
        }
    settings: dict[str, Any] = {"baseURL": base_url}
    if not key_env:
        settings["apiKey"] = hc.NO_KEY
    entry: dict[str, Any] = {
        "name": "vLLM Semantic Router",
        "package": PACKAGE,
        "settings": settings,
        "models": {model_key(model): {"modelID": model, "name": model, "limit": limit}},
    }
    if key_env:
        entry["env"] = [key_env]
    if headers:
        entry["headers"] = headers
    return entry


def owned(model: str, entry: dict[str, Any]) -> dict[str, Any]:
    """The keys connect owns in opencode.json: its provider, in the shape the entry
    is in, and the default model, the entrypoint's entry of that provider."""
    where = "provider" if "npm" in entry else "providers"
    return {f"{where}/{PROVIDER}": entry, "model": f"{PROVIDER}/{model_key(model)}"}


def change(directory: Path, model: str, entry: dict[str, Any]) -> hc.Change:
    return hc.Change(directory / FILE, "json", owned(model, entry))


def content(model: str, entry: dict[str, Any]) -> str:
    """OPENCODE_CONFIG_CONTENT for one run: the provider and the default model,
    over the user's own configuration."""
    held: dict[str, Any] = {}
    for key, value in owned(model, entry).items():
        hc._put(held, key.split("/"), value)
    return json.dumps(held)


def connections(manifest_dir: Path) -> list[dict[str, Any]]:
    """What the undo record in OpenCode's config directory says connect set up:
    the provider in opencode.json, and whether the file still holds it."""
    record = json.loads(hc.read(manifest_dir / hc.MANIFEST) or "{}")
    found = []
    for item in record.get("files") or []:
        if item["kind"] != "json" or not item["path"].endswith(FILE):
            continue
        keys = item["keys"]
        held = (
            keys.get(f"providers/{PROVIDER}") or keys.get(f"provider/{PROVIDER}") or {}
        )
        written = held.get("written")
        if not isinstance(written, dict):
            continue
        settings = written.get("settings") or written.get("options") or {}
        model = next(iter((written.get("models") or {}).values()), {})
        key_env = (written.get("env") or [None])[0]
        api_key = str(settings.get("apiKey") or "")
        if api_key.startswith("{env:"):
            key_env = api_key[5:-1]
        found.append(
            {
                "harness": "opencode",
                "gateway": str(settings.get("baseURL") or "").removesuffix("/v1")
                or None,
                "model": model.get("modelID") or model.get("id"),
                "context_window": (model.get("limit") or {}).get("context"),
                "login": "gateway key" if key_env else "no key",
                "key_env": key_env,
                "files": [hc.file_state(item)],
            }
        )
    return found
