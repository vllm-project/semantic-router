"""Point Antigravity's CLI (agy) at a Router gateway, as `vllm-sr connect antigravity`
does.

agy reads its enterprise gateway settings from ~/.gemini/config/config.json, the
user configuration Google documents for gateway mode, below an
administrator's admin_settings.json and the AGY_LLM_GATEWAY_* variables, which
both win over it. The command owns two of its sections: gateway, the gateway's
Chat Completions API (wireProtocol openai), which needs no Google sign-in, and
models, the entrypoint as the default model with its window and output limit,
and as each tier a subagent may ask for. agy reads the key as text from the file
or AGY_LLM_GATEWAY_API_KEY and runs no command for it, so with the listener's
key set, the file holds it and is readable by its owner only, as Claude Code's
settings are.

agy's search_web asks Google Search through the model call it makes, which a
gateway cannot serve, and no setting removes the tool
(google-antigravity/antigravity-cli#296), so the command also owns one hook in
hooks.json beside it, which denies the tool with that reason.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from cli import harness_connect as hc

FILE = "config.json"
HOOKS = "hooks.json"
HOOK = "vllm-sr"
GOOGLE_ONLY_TOOLS = ("search_web",)
DENIED = "search_web needs Google Search, which a vLLM-SR gateway does not serve."
# What agy takes from the environment over the file, for one session.
VARIABLES = "AGY_LLM_GATEWAY_"


def config_path(env: dict[str, str]) -> Path:
    home = env.get("HOME") or str(Path.home())
    return Path(home) / ".gemini" / "config" / FILE


def hooks_path(env: dict[str, str]) -> Path:
    return config_path(env).parent / HOOKS


def deny_hook() -> dict[str, Any]:
    """A PreToolUse hook that denies agy's Google-only tools before they run, with
    the reason the model then reads."""
    decision = json.dumps({"decision": "deny", "reason": DENIED})
    return {
        "PreToolUse": [
            {
                "matcher": f"^({'|'.join(GOOGLE_ONLY_TOOLS)})$",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"printf %s {shlex.quote(decision)}",
                        "timeout": 10,
                    }
                ],
            }
        ]
    }


def hooks_change(path: Path) -> hc.Change:
    return hc.Change(path, "json", {HOOK: deny_hook()})


def gateway_settings(
    gateway: str, key: str | None, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    """The gateway section. agy adds /v1/chat/completions to the URL itself, and
    takes plain http only to a loopback address. It sends a key either way, so a
    listener without keys gets a placeholder."""
    found: dict[str, Any] = {
        "enabled": True,
        "url": gateway.rstrip("/"),
        "apiKey": key or hc.NO_KEY,
        "wireProtocol": "openai",
    }
    if headers:
        found["customHeaders"] = headers
    return found


def model_settings(model: str, context_window: int | None, max_tokens: int) -> dict:
    """The models section: the entrypoint as the only model, the default and every
    tier, so a subagent that asks for agy's pro, flash or flash-lite tier stays
    on it. provider names the wire its requests take, which agy's orchestrator
    needs for a model it does not know; the gateway may route a request to any
    vendor's model, so agy replays earlier thinking without a signature.

    agy 1.6.1 sends nothing for a model whose maxTokens is 40,960, or whose
    maxInputTokens leaves under about 9,000 tokens beside its opening request:
    it fails each turn with "maxMessageTokens must be positive, got 0". So the
    window goes in as maxInputTokens beside the output, and output gets at most
    a quarter of it, which left Qwen3-32B's 40,960 a working agy."""
    if context_window:
        max_tokens = min(max_tokens, context_window // 4)
    entry: dict[str, Any] = {
        "modelId": model,
        "displayName": model,
        "provider": "openai",
        "maxOutputTokens": max_tokens,
        "supportsThoughtCirculation": True,
    }
    if context_window:
        entry["maxInputTokens"] = context_window - max_tokens
    tiers = {tier: [model] for tier in ("flashLite", "flash", "pro")}
    return {"defaultModelId": model, "list": [entry], "tiers": tiers}


def _window(model: dict[str, Any]) -> int | None:
    """The context window an entry connect wrote holds: its input and output."""
    if "maxInputTokens" not in model:
        return model.get("maxTokens")  # written by an earlier connect
    return model["maxInputTokens"] + model.get("maxOutputTokens", 0)


def owned(gateway: dict[str, Any], models: dict[str, Any]) -> dict[str, Any]:
    return {"gateway": gateway, "models": models}


def change(
    path: Path, gateway: dict[str, Any], models: dict[str, Any], key: str | None
) -> hc.Change:
    secrets = (key,) if key else ()
    return hc.Change(
        path, "json", owned(gateway, models), private=True, secrets=secrets
    )


def launch_env(gateway: str, model: str, key: str | None) -> dict[str, str]:
    """The variables that send one agy session to the gateway, over any file. agy
    then lists the gateway's models from /v1/models."""
    tiers = {
        f"{VARIABLES}TIER_{tier}": model for tier in ("PRO", "FLASH", "FLASH_LITE")
    }
    return {
        f"{VARIABLES}URL": gateway.rstrip("/"),
        f"{VARIABLES}API_KEY": key or hc.NO_KEY,
        f"{VARIABLES}WIRE_PROTOCOL": "openai",
        **tiers,
    }


def stored_key(path: Path) -> str | None:
    """The key the file's gateway section holds now, which agy sends."""
    try:
        held = json.loads(hc.read(path) or "{}")
    except ValueError:
        return None
    key = (held.get("gateway") or {}).get("apiKey")
    return key if isinstance(key, str) and key else None


def connections(manifest_dir: Path) -> list[dict[str, Any]]:
    """What the undo record beside config.json says connect set up: the gateway,
    and whether the file still holds it. The key is never read here."""
    record = json.loads(hc.read(manifest_dir / hc.MANIFEST) or "{}")
    hooks = [
        hc.file_state(item)
        for item in record.get("files") or []
        if item["kind"] == "json" and item["path"].endswith(HOOKS)
    ]
    found = []
    for item in record.get("files") or []:
        if item["kind"] != "json" or not item["path"].endswith(FILE):
            continue
        gateway = (item["keys"].get("gateway") or {}).get("written")
        models = (item["keys"].get("models") or {}).get("written") or {}
        if not isinstance(gateway, dict):
            continue
        model = (models.get("list") or [{}])[0]
        keyed = gateway.get("apiKey") not in (None, hc.NO_KEY)
        found.append(
            {
                "harness": "antigravity",
                "gateway": gateway.get("url"),
                "model": models.get("defaultModelId"),
                "context_window": _window(model),
                "login": "gateway key" if keyed else "no key",
                "key_env": None,
                "files": [hc.file_state(item), *hooks],
            }
        )
    return found
