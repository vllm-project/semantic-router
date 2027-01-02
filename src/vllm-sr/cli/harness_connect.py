"""Point Claude Code, Codex CLI or Pi at a Router gateway, and take it back.

The command owns the env keys it sets in Claude Code's settings, the whole of
one Codex profile file or, for the Codex app, a few keys of Codex's shared
config.toml, and one provider of Pi's models.json. It records what each held
before and what it wrote, so --undo puts back only what still holds what it
wrote and leaves every other edit in place. A file nothing changed since the
command wrote it gets back the very text it had.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cli import harness_toml

PROVIDER = "vllm-sr"
MANIFEST = ".vllm-sr-connect.json"
MAX_OUTPUT_TOKENS = "32000"
TOKEN_KEY = "ANTHROPIC_AUTH_TOKEN"
# Claude Code sends a shell's ANTHROPIC_API_KEY as x-api-key beside the gateway's
# token unless the settings set it empty, which they win over (2.1.323)
API_KEY = "ANTHROPIC_API_KEY"
NO_KEY = "vllm-sr-no-key"
# The command Claude Code runs for its key. Its documented order puts both
# variables above before it, so with one written both are set empty.
KEY_HELPER = "apiKeyHelper"
# Claude Code settings the command may own outside "env"
TOP_LEVEL_KEYS = ("statusLine", KEY_HELPER)
# Claude Code's permission rules, which a key with / reaches inside, and the
# tools connect denies there when the Router has no backend that serves them:
# WebSearch sends Anthropic's server tool web_search_20250305.
CLAUDE_DENY = "permissions/deny"
CLAUDE_DENIED_TOOLS = ("WebSearch",)
# What runs a key command: Claude Code runs apiKeyHelper in the system shell, and
# a Codex auth command is a program with its arguments (0.166).
KEY_SHELL = "/bin/sh"
STATUS_LINE_SCRIPT = "vllm-sr-status-line.py"


@dataclass
class Change:
    """One file and what the command sets in it.

    kind is json-env (keys of the "env" object of a JSON settings file,
    TOP_LEVEL_KEYS at its top level, and a key with / in it, such as
    permissions/deny, nested from the top), json (keys of a JSON file whose other
    keys are not the command's; a key with / in it names a nested one, such as
    providers/vllm-sr), toml (entries of a TOML file, as harness_toml reads
    them), yaml-entries (keys inside the entries of a YAML list of entries named
    by id, such as llm-pi-ai/config/providers/vllm-sr, as DeepSeek Harness's
    profile patch holds them) or file (the whole file, held as the one value
    under "file").
    """

    path: Path
    kind: str
    values: dict[str, str]
    # the file holds a key, so it is made readable by its owner only
    private: bool = False
    # values the file holds that the preview shows as the key's label, never as
    # they are, wherever they appear
    secrets: tuple[str, ...] = ()

    def old_text(self) -> str:
        return read(self.path) or ""

    def new_text(
        self, values: dict[str, Any] | None = None, old: str | None = None
    ) -> str:
        """old (default: the file now) with values (default: the command's) set;
        None removes one."""
        values = self.values if values is None else values
        old = self.old_text() if old is None else old
        if self.kind == "json-env":
            return set_json_env(old, values)
        if self.kind == "json":
            held = _settings(old)
            for key, value in values.items():
                _put(held, key.split("/"), value)
            return json.dumps(held, indent=2) + "\n" if held else ""
        if self.kind == "toml":
            return harness_toml.set_values(old, values)
        if self.kind == "yaml-entries":
            return set_yaml_entries(old, values)
        return values.get("file", old) or ""

    def raw(self, text: str) -> dict[str, Any]:
        """What each owned key holds in text, None when absent."""
        if self.kind == "json-env":
            settings = _settings(text)
            env = settings.get("env") or {}
            return {
                key: (
                    _at(settings, key.split("/"))
                    if "/" in key
                    else (settings if key in TOP_LEVEL_KEYS else env).get(key)
                )
                for key in self.values
            }
        if self.kind == "json":
            held = _settings(text)
            return {key: _at(held, key.split("/")) for key in self.values}
        if self.kind == "toml":
            return harness_toml.values(text, self.values)
        if self.kind == "yaml-entries":
            entries = {e.get("id"): e for e in _yaml_entries(text)[1]}
            return {
                key: _at(entries.get(key.split("/")[0]) or {}, key.split("/")[1:])
                for key in self.values
            }
        return {"file": text or None}

    def diff(self, old: str | None, new: str, key_label: str) -> str:
        """The change from old (None: no file) to new, for display, with no key in
        it. A TOML file is compared whole and with no context, so each line stands
        where it is written and patch applies the diff, and any line of it that is
        not in one of the command's entries is shown as NOT_SHOWN."""
        label = str(self.path)
        before, old = (label if old is not None else "/dev/null"), old or ""
        if self.kind != "toml":
            texts = (
                self._masked(self.shown(text, key_label), key_label)
                for text in (old, new)
            )
            a, b = (text.splitlines(keepends=True) for text in texts)
            return "".join(difflib.unified_diff(a, b, before, label))
        mine = {
            line
            for text in (old, new)
            for held in self.raw(text).values()
            for line in (held or "").splitlines()
        }
        a, b = (text.splitlines(keepends=True) for text in (old, new))
        diff = list(difflib.unified_diff(a, b, before, label, n=0))
        for index, line in enumerate(diff[2:], 2):
            body = line[1:].rstrip("\r\n")
            if line[0] in "+-":
                shown = body if body in mine or not body.strip() else NOT_SHOWN
                diff[index] = line[0] + hide_secrets(shown + "\n", cut=False)
        return "".join(diff)

    def _masked(self, text: str, key_label: str) -> str:
        for secret in self.secrets:
            if secret:
                text = text.replace(secret, key_label or "<hidden>")
        return text

    def shown(self, text: str, key_label: str) -> str:
        """The part of text the command owns, for display, with no key in it, for
        every kind but toml, whose lines diff shows."""
        if self.kind == "file":
            return hide_secrets(text)
        if self.kind in ("json", "yaml-entries"):
            shown: dict[str, Any] = {}
            for key, value in self.raw(text).items():
                path = key.split("/")
                if value is not None:
                    _put(shown, path, _hidden(value, self.values[key], path[-1]))
            if not shown:
                return ""
            if self.kind == "yaml-entries":
                entries = [{"id": name, **held} for name, held in shown.items()]
                return yaml.safe_dump(entries, sort_keys=False)
            return json.dumps(shown, indent=2) + "\n"
        held = {k: v for k, v in self.raw(text).items() if v is not None}
        if held.get(TOKEN_KEY):
            written = held[TOKEN_KEY] == self.values[TOKEN_KEY]
            held[TOKEN_KEY] = key_label if written else "<hidden>"
        if held.get(API_KEY):
            held[API_KEY] = "<hidden>"
        if held.get(KEY_HELPER) and held[KEY_HELPER] != self.values[KEY_HELPER]:
            held[KEY_HELPER] = "<hidden>"  # a helper of yours may name its secret
        shown = {k: held.pop(k) for k in TOP_LEVEL_KEYS if k in held}
        for key in [key for key in held if "/" in key]:
            _put(shown, key.split("/"), held.pop(key))
        if held:
            shown["env"] = held
        return json.dumps(shown, indent=2) + "\n" if shown else ""


# A setting whose name says it holds a credential, and an `env_key`, which only names
# the variable that does.
SECRET_NAME = re.compile(
    r"token|secret|password|passwd|api[_-]?key|authorization|credential", re.I
)
# The key line connect writes in a shell file, which names the variable the key
# is read from when the file is loaded and holds none
SHELL_REFERENCE = re.compile(r'"\$\{\w+\}"')
# A header table can carry its key inline, as Codex configs do:
# http_headers = { "X-Api-Key" = "<a long credential>" }. The setting's name
# gives nothing away, so mask the value whose header name does.
INLINE_PAIR = re.compile(r'("([^"]+)"\s*[=:]\s*")([^"]*)(")')
SETTING_LINE = re.compile(r'(\s*(?:export\s+)?"?([\w.-]+)"?\s*[=:]\s*)(.*?)(,?\s*)$')


# Characters of a line a preview shows; Codex's model catalog holds its base
# instructions as one line of tens of thousands.
SHOWN_LINE = 160
# What a TOML preview shows for a line of the file that is not the command's,
# which can hold a secret no setting name gives away
NOT_SHOWN = "(a line that is not connect's)"


def _at(held: dict, path: list[str]) -> Any:
    for part in path:
        held = held.get(part) if isinstance(held, dict) else None
    return held


def _put(held: dict, path: list[str], value: Any) -> None:
    """Set the value at path, creating the objects above it; None removes it,
    and the objects it leaves empty."""
    if value is None:
        harness_toml.pop_path(held, path)
        return
    for part in path[:-1]:
        held = held.setdefault(part, {})
        if not isinstance(held, dict):
            raise ValueError(f'"{part}" is not an object')
    held[path[-1]] = value


def _hidden(value: Any, ours: Any, name: str) -> Any:
    """value as shown: a string under a name that says it holds a credential is
    hidden, unless it is what the command writes there."""
    if isinstance(value, dict):
        mine = ours if isinstance(ours, dict) else {}
        return {k: _hidden(v, mine.get(k), k) for k, v in value.items()}
    if isinstance(value, list):
        mine = ours if isinstance(ours, list) else []
        return [
            _hidden(v, mine[i] if i < len(mine) else None, name)
            for i, v in enumerate(value)
        ]
    # a "$NAME" reference names the variable that holds the key, not the key
    reference = isinstance(value, str) and re.fullmatch(r"\$\{?\w+\}?", value)
    if isinstance(value, str) and SECRET_NAME.search(name) and value != ours:
        return value if reference else "<hidden>"
    return value


def hide_inline_pair(pair: re.Match[str]) -> str:
    """A quoted pair inside an inline table, its value hidden when its name is
    a credential's."""
    value = "<hidden>" if SECRET_NAME.search(pair.group(2)) else pair.group(3)
    return pair.group(1) + value + pair.group(4)


def hide_secrets(text: str, cut: bool = True) -> str:
    """A whole file as shown: a line that sets a credential, or a bearer header,
    keeps its name and loses its value, and a long line is cut short unless cut
    is False."""
    lines = []
    for line in text.splitlines(keepends=True):
        found = SETTING_LINE.match(line)
        shown = line
        if found and not found.group(2).lower().endswith("env_key"):
            name, value = found.group(2), found.group(3)
            # where the key comes from, or a token limit
            shown_as_is = SHELL_REFERENCE.fullmatch(value) or (
                name.lower().endswith("_tokens") and value.isdigit()
            )
            if (
                SECRET_NAME.search(name) or "bearer " in value.lower()
            ) and not shown_as_is:
                shown = f'{found.group(1)}"<hidden>"{found.group(4)}'
            elif "{" in value:
                shown = INLINE_PAIR.sub(hide_inline_pair, line)
        body = shown.rstrip("\n")
        if cut and len(body) > SHOWN_LINE:
            cut = len(body) - SHOWN_LINE
            shown = f"{body[:SHOWN_LINE]}... ({cut:,} more characters)\n"
        lines.append(shown)
    return "".join(lines)


# --- Claude Code -----------------------------------------------------------------


def claude_settings_path(scope: str, cwd: Path, env: dict[str, str]) -> Path:
    if scope == "project":
        # the local file: a project's settings.json is often committed, and this can hold a key
        return cwd / ".claude" / "settings.local.json"
    base = env.get("CLAUDE_CONFIG_DIR") or str(Path.home() / ".claude")
    return Path(base) / "settings.json"


def claude_env(
    gateway: str, model: str, token: str, key_command: str | None = None
) -> dict[str, str | None]:
    """The settings, and with key_command the helper that gives the key, which
    token must then leave empty. Without one any helper is removed: it would
    send its key in place of a caller's own login."""
    return {
        "ANTHROPIC_BASE_URL": gateway.rstrip("/"),
        TOKEN_KEY: token,
        API_KEY: "",
        KEY_HELPER: key_command,
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": MAX_OUTPUT_TOKENS,
        # sends x-claude-code-request-class and x-claude-code-agent-type, which
        # agent signal rules route on and Insights names a session's run by;
        # off for a custom base URL by default
        "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
    }


def claude_overrides(cwd: Path, keys, user: Path) -> list[tuple[Path, list[str]]]:
    """The project settings in cwd that set any of keys, in their env or for
    TOP_LEVEL_KEYS at the top: Claude Code reads them only where it starts, and
    they win over the user's settings. Started in the home directory,
    ./.claude/settings.json is the user's own file."""
    found = []
    for name in ("settings.json", "settings.local.json"):
        path = cwd / ".claude" / name
        if path.resolve() == user.resolve():
            continue
        try:
            settings = _settings(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        env = settings.get("env") or {}
        if held := [
            key for key in keys if key in (settings if key in TOP_LEVEL_KEYS else env)
        ]:
            found.append((path, held))
    return found


def _settings(text: str) -> dict:
    settings = json.loads(text) if text.strip() else {}
    if not isinstance(settings, dict):
        raise ValueError("the settings file does not hold a JSON object")
    if not isinstance(settings.get("env", {}), dict):
        raise ValueError('the settings file\'s "env" is not an object')
    return settings


def claude_deny_rules(text: str) -> list[str]:
    """The deny rules of the Claude Code settings text."""
    try:
        held = _at(_settings(text), CLAUDE_DENY.split("/"))
    except ValueError:
        held = None  # connect refuses such a file where it shows its change
    return [r for r in held if isinstance(r, str)] if isinstance(held, list) else []


def claude_denied(text: str, deny: bool = True) -> list[str] | None:
    """The deny rules of the Claude Code settings text with CLAUDE_DENIED_TOOLS
    after them, or, without deny, taken out of them: None when none are left."""
    rules = claude_deny_rules(text)
    if deny:
        return rules + [tool for tool in CLAUDE_DENIED_TOOLS if tool not in rules]
    return [rule for rule in rules if rule not in CLAUDE_DENIED_TOOLS] or None


def claude_denial_owned(path: Path) -> bool:
    """Whether connect added the CLAUDE_DENIED_TOOLS rules to the Claude Code
    settings at path, as its record beside them says: it wrote them, and the
    settings held none of them before connect first set their deny rules."""
    record = _record(path.parent / MANIFEST) or {}
    item = next((i for i in record.get("files", []) if i["path"] == str(path)), {})
    entry = item.get("keys", {}).get(CLAUDE_DENY) or {}
    before, written = entry.get("before") or [], entry.get("written") or []
    return all(tool in written and tool not in before for tool in CLAUDE_DENIED_TOOLS)


def _yaml_comment(line: str) -> bool:
    """Whether a YAML line holds a comment: a # at its start or after a blank,
    outside a quoted scalar. A # in a block scalar's text counts too, which
    refuses a file connect could have kept rather than lose a comment."""
    quote = None
    for index, char in enumerate(line):
        before = line[index - 1] if index else " "
        if quote:
            if char == quote:
                quote = None
        elif char in "'\"" and before in " \t:-[{,":
            quote = char
        elif char == "#" and before in " \t":
            return True
    return False


def _yaml_entries(text: str) -> tuple[str, list[dict]]:
    """A YAML list of entries: the comment lines it opens with, kept as they are,
    and its entries. A comment anywhere else would be lost on rewriting, and a
    tag such as !!js cannot be read back as written, so either is refused."""
    lines = text.splitlines(keepends=True)
    head = 0
    while head < len(lines) and (
        not lines[head].strip() or lines[head].lstrip().startswith("#")
    ):
        head += 1
    header, body = "".join(lines[:head]), "".join(lines[head:])
    if any(_yaml_comment(line) for line in lines[head:]):
        raise ValueError("it holds comments below its opening ones")
    try:
        entries = yaml.safe_load(body) if body.strip() else []
    except yaml.YAMLError as exc:
        raise ValueError(f"it is not plain YAML: {str(exc).splitlines()[0]}") from exc
    entries = [] if entries is None else entries
    if not isinstance(entries, list) or not all(
        isinstance(e, dict) and isinstance(e.get("id"), str) for e in entries
    ):
        raise ValueError("it is not a list of entries, each with an id")
    return header, entries


def set_yaml_entries(text: str, values: dict[str, Any]) -> str:
    """Set (or, for None, remove) keys inside the entries named by each key's
    first part, adding an entry that is missing and dropping one left with its
    id alone; every other entry and key stays as it was."""
    header, entries = _yaml_entries(text)
    for key, value in values.items():
        name, *path = key.split("/")
        entry = next((e for e in entries if e["id"] == name), None)
        if entry is None:
            if value is None:
                continue
            entry = {"id": name}
            entries.append(entry)
        _put(entry, path, value)
    entries = [e for e in entries if set(e) != {"id"}]
    body = yaml.safe_dump(entries, sort_keys=False) if entries else "[]\n"
    return header + body


def set_json_env(text: str, values: dict[str, Any]) -> str:
    """Set (or, for None, remove) env keys, TOP_LEVEL_KEYS and keys with / in
    them, which name a nested setting; every other key stays as it was."""
    settings = _settings(text)
    env = dict(settings.get("env") or {})
    for key, value in values.items():
        if "/" in key:
            _put(settings, key.split("/"), value)
            continue
        target = settings if key in TOP_LEVEL_KEYS else env
        if value is None:
            target.pop(key, None)
        else:
            target[key] = value
    if env:
        settings["env"] = env
    else:
        settings.pop("env", None)
    return json.dumps(settings, indent=2) + "\n" if settings else ""


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False
    )


def tracked_by_git(path: Path, cwd: Path) -> bool:
    """True when git already tracks path, which no exclude rule can keep out."""
    return _git(cwd, "ls-files", "--error-unmatch", "--", str(path)).returncode == 0


def keep_out_of_git(paths: list[Path], cwd: Path) -> list[Path]:
    """Add each path git would track to the repository's own exclude file, which is
    never committed, so a key in a project's settings stays out of its history."""
    # check-ignore exits 1 for a path git would track, 128 outside a repository
    tracked = [
        p
        for p in paths
        if _git(cwd, "check-ignore", "-q", str(p)).returncode == 1
        and not tracked_by_git(p, cwd)
    ]
    if tracked:
        top = Path(_git(cwd, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
        exclude = (
            cwd / _git(cwd, "rev-parse", "--git-path", "info/exclude").stdout.strip()
        )
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open("a", encoding="utf-8") as handle:
            for path in tracked:
                handle.write(f"/{path.resolve().relative_to(top)}\n")
    return tracked


STATUS_LINE_SOURCE = """\
#!/usr/bin/env python3
# Claude Code status line written by vllm-sr connect: the model that answered
# the last reply of this session through the gateway, and the others it used.

import json
import sys
from pathlib import Path


def main() -> str:
    session = json.load(sys.stdin)
    transcript = Path(session.get("transcript_path") or "")
    # each subagent keeps its own transcript in a folder beside the session's
    paths = [transcript, *sorted(transcript.with_suffix("").glob("subagents/*.jsonl"))]
    replies = {}
    for path in paths:
        if not path.is_file():  # a session's transcript starts with its first reply
            continue
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                if '"assistant"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                message = record.get("message") or {}
                model = message.get("model")
                if model and model != "<synthetic>":
                    key = message.get("id") or len(replies)
                    replies[key] = (record.get("timestamp") or "", model)
    if not replies:
        return "vllm-sr: no reply yet"
    models = [model for _, model in sorted(replies.values())]
    counts = {model: models.count(model) for model in dict.fromkeys(reversed(models))}
    return "vllm-sr ⇢ " + " · ".join(f"{model} ({n})" for model, n in counts.items())


try:
    print(main())
except (OSError, ValueError):
    print("vllm-sr")
"""


def status_line(settings_path: Path) -> tuple[Change, dict[str, str]]:
    """The script Claude Code's status line runs, written beside its settings, and
    the statusLine setting that runs it."""
    script = settings_path.parent / STATUS_LINE_SCRIPT
    command = {"type": "command", "command": f'python3 "{script}"'}
    return Change(script, "file", {"file": STATUS_LINE_SOURCE}), command


# --- Codex CLI ---------------------------------------------------------------------


def codex_home(env: dict[str, str]) -> Path:
    return Path(env.get("CODEX_HOME") or str(Path.home() / ".codex"))


# The bundled Codex model whose catalog entry describes a gateway model: one the
# Router accepts as Codex sends it, where the gpt-6 entries put tools in an input
# item the Router refuses (Codex CLI 0.166).
CODEX_CATALOG_BASE = "gpt-5.5"


def codex_catalog(
    bundled: Any,
    model: str,
    context_window: int | None,
    review_model: str | None = None,
    review_context_window: int | None = None,
    memory_model: str | None = None,
    memory_context_window: int | None = None,
) -> dict[str, Any] | None:
    """Describe only the gateway's selected entrypoint and its optional review
    and memory entrypoints, which are hidden from the model picker.

    Adapt the bundled base even when model already names a bundled slug. Never
    expose unrelated bundled models: Codex would select codex-auto-review even
    though the gateway does not serve that public model. Without an override,
    Codex reviews with the session model. The memory entry gives memory
    extraction the window it fits each session into.
    """
    models = bundled.get("models") if isinstance(bundled, dict) else None
    models = [entry for entry in models or [] if isinstance(entry, dict)]
    base = next((m for m in models if m.get("slug") == CODEX_CATALOG_BASE), None)
    if base is None:
        return None

    def adapted(name: str, window: int | None, *, hidden: bool = False) -> dict:
        entry = {
            **base,
            "slug": name,
            "display_name": name,
            "description": f"{name} through vLLM Semantic Router, which picks the model"
            " for each request.",
            "visibility": "hide" if hidden else "list",
            "supports_search_tool": False,
            "apply_patch_tool_type": None,
            "supported_reasoning_levels": (
                base.get("supported_reasoning_levels", []) if hidden else []
            ),
            "default_reasoning_level": "low" if hidden else None,
            "default_reasoning_summary": "auto",
            "support_verbosity": False,
            "default_verbosity": None,
            "upgrade": None,
            "service_tiers": [],
            "additional_speed_tiers": [],
        }
        entry.pop("auto_review_model_override", None)
        if window:
            entry |= {"context_window": window, "max_context_window": window}
        return entry

    main = adapted(model, context_window)
    entries = [main]
    if review_model:
        main["auto_review_model_override"] = review_model
    for name, window in (
        (review_model, review_context_window),
        (memory_model, memory_context_window),
    ):
        if name and all(entry["slug"] != name for entry in entries):
            entries.append(adapted(name, window, hidden=True))
    return {"models": entries}


def codex_settings(
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None,
    login: bool = False,
    catalog: Path | None = None,
    key_command: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The top-level settings, then the provider's. key_env is left out for a
    listener without keys: Codex refuses to start while the variable a provider
    names is unset. login has Codex send its own sign-in, for a gateway that
    presents it upstream. catalog is the model catalog file Codex reads.
    key_command becomes the provider's auth table, whose command output Codex
    sends as the bearer key; it takes neither key_env nor login (0.166)."""
    top = {
        "model": model,
        "model_context_window": context_window,
        "model_catalog_json": str(catalog) if catalog else None,
        "model_provider": PROVIDER,
        # the Router does not serve hosted web search
        "web_search": "disabled",
    }
    provider = {
        "name": "vLLM Semantic Router",
        "base_url": gateway.rstrip("/") + "/v1",
        "wire_api": "responses",
        "env_key": key_env,
        "requires_openai_auth": login,
        "auth": key_command and {"command": KEY_SHELL, "args": ["-c", key_command]},
    }
    return (
        {k: v for k, v in top.items() if v},
        {k: v for k, v in provider.items() if v},
    )


def codex_memories(model: str, memory_model: str | None = None) -> dict[str, str]:
    """The models Codex's memories feature asks for: the entrypoint's
    memory_model, else model. Unset, it asks the provider for gpt-5.6-luna to
    extract and gpt-5.6-terra to consolidate, which the gateway does not serve,
    so memories would never be written (0.166)."""
    memory = memory_model or model
    return {"extract_model": memory, "consolidation_model": memory}


def _table(name: str, settings: dict[str, Any]) -> str:
    """settings as the TOML table name, a table among them as one under it."""
    lines, under = [f"[{name}]"], []
    for key, value in settings.items():
        if isinstance(value, dict):
            under.append(_table(f"{name}.{key}", value))
        else:
            lines.append(f"{key} = {json.dumps(value)}")
    return "\n\n".join(["\n".join(lines), *under])


def codex_change(
    home: Path,
    profile: str,
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None = None,
    login: bool = False,
    catalog: Path | None = None,
    key_command: str | None = None,
    memory_model: str | None = None,
) -> Change:
    """The profile file. Codex layers it over config.toml with --profile, and it
    holds the provider too, so config.toml is not touched."""
    top, provider = codex_settings(
        gateway, model, key_env, context_window, login, catalog, key_command
    )
    lines = [f"{k} = {json.dumps(v)}" for k, v in top.items()]
    memories = _table("memories", codex_memories(model, memory_model))
    text = (
        "\n".join(lines) + "\n\n" + _provider_table(provider) + "\n\n" + memories + "\n"
    )
    return Change(home / f"{profile}.config.toml", "file", {"file": text})


def _provider_table(provider: dict[str, Any]) -> str:
    """The provider's table, and its auth table under it, as TOML."""
    auth = provider.pop("auth", None)
    lines = [f"[model_providers.{PROVIDER}]"]
    lines += [f"{k} = {json.dumps(v)}" for k, v in provider.items()]
    if auth:
        lines += ["", f"[model_providers.{PROVIDER}.auth]"]
        lines += [f"{k} = {json.dumps(v)}" for k, v in auth.items()]
    return "\n".join(lines)


# The top-level keys of config.toml that --app owns, set or removed: a model
# context window or catalog of yours would describe another model.
CODEX_APP_KEYS = (
    "model",
    "model_context_window",
    "model_catalog_json",
    "model_provider",
    "web_search",
)


def codex_app_change(
    home: Path,
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None = None,
    login: bool = False,
    catalog: Path | None = None,
    key_command: str | None = None,
    memory_model: str | None = None,
) -> Change:
    """The same settings as the profile, as the defaults of the shared
    config.toml, which the Codex app reads with no profile (0.166). Only
    CODEX_APP_KEYS and the provider's table are the command's."""
    top, provider = codex_settings(
        gateway, model, key_env, context_window, login, catalog, key_command
    )
    values: dict[str, str | None] = {
        key: f"{key} = {json.dumps(top[key])}" if key in top else None
        for key in CODEX_APP_KEYS
    }
    values[f"model_providers.{PROVIDER}"] = _provider_table(provider)
    # the memory models join whatever [memories] already sets, which undo puts back
    path = home / "config.toml"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    held = harness_toml.values(text, ["[memories]"])["[memories]"]
    settings = harness_toml.loads(held).get("memories", {}) if held else {}
    memories = codex_memories(model, memory_model)
    values["[memories]"] = _table("memories", {**settings, **memories})
    return Change(path, "toml", values)


def codex_launch_args(
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None,
    login: bool = False,
    key_command: str | None = None,
    memory_model: str | None = None,
) -> list[str]:
    """The same settings as command-line overrides, which win over every
    configuration file, a trusted project's included (0.166)."""
    top, provider = codex_settings(
        gateway, model, key_env, context_window, login, key_command=key_command
    )
    auth = provider.pop("auth", None) or {}
    pairs = [*top.items()]
    pairs += [(f"model_providers.{PROVIDER}.{k}", v) for k, v in provider.items()]
    pairs += [(f"model_providers.{PROVIDER}.auth.{k}", v) for k, v in auth.items()]
    memories = codex_memories(model, memory_model)
    pairs += [(f"memories.{k}", v) for k, v in memories.items()]
    return [arg for k, v in pairs for arg in ("-c", f"{k}={json.dumps(v)}")]


def codex_model_overrides(cwd: Path) -> list[Path]:
    """The project configurations from the repository's top down to cwd that set
    model: once Codex trusts the project, it asks for that model instead of the
    profile's (0.166). Outside a repository Codex reads only cwd's."""
    top = _git(cwd, "rev-parse", "--show-toplevel").stdout.strip()
    here = cwd.resolve()
    dirs = [here, *here.parents] if top else [here]
    stop = Path(top).resolve() if top else here
    found = []
    for directory in dirs:
        path = directory / ".codex" / "config.toml"
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        # a top-level key comes before the first table header
        if re.search(r"^\s*model\s*=", ("\n" + text).split("\n[", 1)[0], re.M):
            found.append(path)
        if directory == stop:
            break
    return found


# --- handing work between Claude Code and Codex ------------------------------------

# OpenAI's Claude Code plugin that hands a task to Codex (openai/codex-plugin-cc
# 1.0.6). It runs `codex app-server` with Codex's default config and no profile.
CODEX_PLUGIN = "codex@openai-codex"
CODEX_MARKETPLACE = "openai-codex"
CODEX_PLUGIN_SOURCE = "openai/codex-plugin-cc"
# Claude Code's settings env reaches every program it starts, the plugin's Codex
# among them, and Codex passes its whole environment to its shell (0.166)
SHELL_POLICY = "[shell_environment_policy]"
CLAUDE_VARIABLES = "ANTHROPIC_*"
# The MCP server Codex asks Claude Code through: Claude Code's own `claude mcp
# serve`, with only its Agent tool, which reads and answers but cannot edit
# (2.1.325). Codex 0.166 asks before an MCP tool call unless the tool is approved.
CLAUDE_MCP = "mcp_servers.claude"
CLAUDE_MCP_TABLE = f"""\
[{CLAUDE_MCP}]
command = "claude"
args = ["mcp", "serve"]
env_vars = ["CLAUDE_CONFIG_DIR"]
enabled_tools = ["Agent"]
tool_timeout_sec = 300

[{CLAUDE_MCP}.tools.Agent]
approval_mode = "approve\""""
# The skill, in a folder Codex 0.166 loads skills from, that hands Claude Code
# a task that may edit files
CLAUDE_SKILL = "vllm-sr-claude-code"
CLAUDE_SKILL_TEXT = f"""\
---
name: {CLAUDE_SKILL}
description: Hand one task to Claude Code with `claude -p` when the user asks Claude Code (or Claude) to answer, review or change something. Never use it on your own initiative, or for a task Claude Code handed to you.
---

# Hand a task to Claude Code

Claude Code works in its own official client, on its own login or key from its
own settings (`$CLAUDE_CONFIG_DIR`, else `~/.claude`). Never pass it a key,
token or login, and never set an `ANTHROPIC_` variable for it.

Run one command for the task, in the directory it is about. By default Claude
Code may only read:

    claude -p --output-format json --max-turns 10 --tools Read,Grep,Glob -- "<the task>"

Only when the user asked for Claude Code to change files, give it the edit
tools too:

    claude -p --output-format json --max-turns 10 --tools Read,Grep,Glob,Edit,Write --permission-mode acceptEdits -- "<the task>"

Claude Code reaches its model over the network and keeps its session in its
own home, so the command cannot run in the sandbox. Run it with
`sandbox_permissions: "require_escalated"` and a `justification` that asks,
such as "Let Claude Code work on this task outside the sandbox?". Suggest no
`prefix_rule`. When the user declines, stop and say so.

It prints one JSON object. Give the user its `result`, say it came from Claude
Code, and after edits list the files that changed. When `is_error` is true or
`subtype` is `error_max_turns`, say so rather than doing the task yourself, and
do not run it again.
"""


def codex_shell_change(home: Path) -> Change:
    """Codex's config.toml with Claude Code's variables left out of every command
    Codex runs, beside the shell settings it holds already."""
    path = home / "config.toml"
    held = harness_toml.values(read(path) or "", [SHELL_POLICY])[SHELL_POLICY]
    name = SHELL_POLICY[1:-1]
    policy = harness_toml.loads(held).get(name, {}) if held else {}
    exclude = policy.get("exclude") or []
    if CLAUDE_VARIABLES not in exclude:
        exclude = [*exclude, CLAUDE_VARIABLES]
    return Change(
        path, "toml", {SHELL_POLICY: _table(name, {**policy, "exclude": exclude})}
    )


def codex_default_gateway(home: Path) -> str | None:
    """The gateway Codex's config.toml sends to by default, the one a Codex
    started without a profile uses; None when it sends elsewhere."""
    try:
        doc = harness_toml.loads(read(home / "config.toml") or "")
    except ValueError:
        return None
    provider = (doc.get("model_providers") or {}).get(PROVIDER) or {}
    if doc.get("model_provider") != PROVIDER or not provider.get("base_url"):
        return None
    return str(provider["base_url"]).removesuffix("/v1")


def with_claude_mcp(change: Change) -> Change:
    """The Codex change with the MCP server it asks Claude Code through: at the
    end of the profile connect writes whole, or as a table of config.toml."""
    if change.kind == "file":
        change.values["file"] += f"\n{CLAUDE_MCP_TABLE}\n"
    else:
        change.values[CLAUDE_MCP] = CLAUDE_MCP_TABLE
    return change


def claude_skill(home: Path) -> Change:
    return Change(
        home / "skills" / CLAUDE_SKILL / "SKILL.md", "file", {"file": CLAUDE_SKILL_TEXT}
    )


def record_install(manifest_dir: Path, kind: str, name: str) -> None:
    """Record a plugin or marketplace (kind) connect added, so --undo removes
    it, and only what connect added."""
    manifest_path = manifest_dir / MANIFEST
    record = _record(manifest_path) or {"files": []}
    added = record.setdefault("installed", {}).setdefault(kind, [])
    if name not in added:
        added.append(name)
    write_private(manifest_path, json.dumps(record, indent=2) + "\n", always=True)


def installed(manifest_dir: Path) -> dict[str, list[str]]:
    """The plugins and marketplaces connect added, by kind."""
    return (_record(manifest_dir / MANIFEST) or {}).get("installed") or {}


# --- writing and undo --------------------------------------------------------------


def read(path: Path) -> str | None:
    """A file's text, None when it does not exist."""
    return path.read_text(encoding="utf-8") if path.exists() else None


def write_private(
    path: Path, text: str, *, always: bool = False, mode: int | None = None
) -> None:
    """Write text with mode, by default the file's own; a file created here, and
    every file with always, is readable by its owner only.

    The text goes to a file beside it that then replaces it, so a crash never
    leaves the settings half written.
    """
    path = path.resolve()  # a settings file linked from elsewhere stays a link
    # a folder made here is its owner's only: OpenClaw drops its logs when its
    # state folder is writable by the group, as umask 002 makes it
    for folder in reversed([p for p in path.parents if not p.exists()]):
        folder.mkdir(mode=0o700, exist_ok=True)
    if mode is None:
        keep = path.exists() and not always
        mode = stat.S_IMODE(path.stat().st_mode) if keep else 0o600
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class StaleWriteError(ValueError):
    """A file changed after the changes to it were worked out and shown."""


def apply_changes(
    changes: list[Change],
    manifest_dir: Path,
    seen: dict[Path, str | None] | None = None,
) -> Path:
    """Write each file and record what it owns for --undo, all or nothing.

    seen holds each file as the preview read it, None when absent. A file that
    no longer holds that is refused before anything is written, since the
    changes shown were worked out from it. A second run keeps each key's first
    "before", so --undo still returns to what was there before vllm-sr connect
    first touched it, and to the whole file as it was then while nothing else
    changed the file between the runs.
    """
    now = {change.path: read(change.path) for change in changes}
    moved = [p for p, text in now.items() if seen is not None and text != seen.get(p)]
    if moved:
        raise StaleWriteError(
            f"{', '.join(map(str, moved))} changed after the changes above were"
            " worked out from it, so nothing was written. Run the command again to"
            " see the changes against what it holds now."
        )
    manifest_path = manifest_dir / MANIFEST
    held = read(manifest_path)
    record = (json.loads(held) if held is not None else None) or {"files": []}
    by_path = {item["path"]: item for item in record["files"]}
    writes = []
    for change in changes:
        old = now[change.path]
        new = change.new_text(old=old or "")
        item = by_path.get(str(change.path))
        if item is None:
            item = {
                "path": str(change.path),
                "kind": change.kind,
                "created": old is None,
                "keys": {},
                "file_before": old,
            }
            record["files"].append(item)
        elif item.get("file_written") != _digest(old or ""):
            # changed since connect wrote it, so only the keys go back
            item.pop("file_before", None)
        item["file_written"] = _digest(new)
        before, written = change.raw(old or ""), change.raw(new)
        for key in change.values:
            entry = item["keys"].setdefault(key, {"before": before[key]})
            entry["written"] = written[key]
        # Claude Code's settings now hold the key, so they are made private too
        private = change.kind == "json-env" or change.private
        writes.append((change.path, new, private, old))
    record_text = json.dumps(record, indent=2) + "\n"
    writes.append((manifest_path, record_text, True, held))
    _write_all(writes)
    return manifest_path


def _write_all(writes: list[tuple[Path, str, bool, str | None]]) -> None:
    """Write each (path, text, always private, expected) in turn, where expected
    is the file the text was worked out from, None when absent: a file that holds
    anything else by then was edited meanwhile, and is refused. When one fails,
    the ones already written get back their text and mode, and one created is
    removed, except a file edited again after it was written."""
    done = []
    try:
        for path, text, always, expected in writes:
            before = read(path)
            if before != expected:
                raise StaleWriteError(f"{path} changed while the changes were written")
            mode = stat.S_IMODE(path.stat().st_mode) if before is not None else None
            write_private(path, text, always=always)
            done.append((path, text, before, mode))
    except BaseException as exc:
        lost = []
        for path, text, before, mode in reversed(done):
            try:
                if read(path) != text:
                    lost.append(f"{path} (changed since it was written)")
                elif before is None:
                    path.resolve().unlink(missing_ok=True)
                else:
                    write_private(path, before, mode=mode)
            except OSError:
                lost.append(str(path))
        if not isinstance(exc, (OSError, StaleWriteError)):
            raise
        kept = (
            f"; {', '.join(lost)} could not be put back"
            if lost
            else ", so every file was left as it was"
        )
        error = StaleWriteError if isinstance(exc, StaleWriteError) else OSError
        raise error(f"{exc}{kept}") from exc


def _record(manifest_path: Path) -> dict | None:
    text = read(manifest_path)
    return json.loads(text) if text is not None else None


def record_plugin(
    manifest_dir: Path, plugin_id: str, before: dict, written: dict
) -> None:
    """Record a plugin's options as set through its harness's command: a second run
    keeps each option's first "before", as files do."""
    manifest_path = manifest_dir / MANIFEST
    record = _record(manifest_path) or {"files": []}
    keys = record.setdefault("plugins", {}).setdefault(plugin_id, {})
    for key, value in written.items():
        keys.setdefault(key, {"before": before.get(key)})["written"] = value
    write_private(manifest_path, json.dumps(record, indent=2) + "\n", always=True)


def plugin_undo(manifest_dir: Path, inputs) -> list[tuple[str, dict]]:
    """For each recorded plugin, the options to set back: those still as written,
    each to its value before. `inputs(plugin_id)` reads what a plugin holds now."""
    plugins = (_record(manifest_dir / MANIFEST) or {}).get("plugins", {})
    undo = []
    for plugin_id, keys in plugins.items():
        now = inputs(plugin_id)
        back = {
            key: entry["before"]
            for key, entry in keys.items()
            if now.get(key) == entry["written"] and entry["before"] is not None
        }
        undo.append((plugin_id, back))
    return undo


def undo_changes(manifest_dir: Path, write: bool = True) -> list[str]:
    """Return each owned key to what it held before, unless it was changed since.
    Without write, only say what that would do."""
    manifest_path = manifest_dir / MANIFEST
    record = _record(manifest_path)
    if record is None:
        raise FileNotFoundError(f"nothing to undo: {manifest_path} does not exist")
    report = []
    for item in record["files"]:
        path = Path(item["path"])
        if not path.exists():
            report.append(f"skipped {path}: it no longer exists")
            continue
        probe = Change(path, item["kind"], dict.fromkeys(item["keys"], ""))
        text = probe.old_text()
        if "file_before" in item and _digest(text) == item.get("file_written"):
            # as connect wrote it: back to the text it had, byte for byte
            text = item["file_before"] or ""
        else:
            text = _restored(item, probe, text, report)
            if text is None:
                continue
        if not write:
            removing = item["created"] and not text.strip()
            report.append(f"would {'remove' if removing else 'restore'} {path}")
        elif item["created"] and not text.strip():
            path.unlink()
            if path.parent.name == CLAUDE_SKILL and not any(path.parent.iterdir()):
                path.parent.rmdir()  # the skill's own folder
            report.append(f"removed {path}")
        else:
            write_private(path, text)
            report.append(f"restored {path}")
    if write:
        manifest_path.unlink()
    return report


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _restored(item: dict, probe: Change, text: str, report: list[str]) -> str | None:
    """text with each owned key that still holds what connect wrote set back to
    its value before, None when no key does."""
    path, current = probe.path, probe.raw(text)
    restore = {}
    for key, entry in item["keys"].items():
        now, written = current[key], entry["written"]
        if key == CLAUDE_DENY:
            # connect owns the deny rules it added, not the list they are in
            before = entry["before"] or []
            ours = [
                tool
                for tool in CLAUDE_DENIED_TOOLS
                if tool in (written or []) and tool not in before
            ]
            if any(rule in ours for rule in now or []):
                restore[key] = [rule for rule in now if rule not in ours] or None
            continue
        if not still_written(key, now, written, item["kind"]):
            what = path if key == "file" else f"{key} in {path}"
            report.append(f"kept {what}: it was changed after vllm-sr connect")
            continue
        restore[key] = entry["before"]
        if key == "file" and now != written and now.startswith(written):
            # the tables the harness appended after the file connect wrote
            tail = now[len(written) :].lstrip("\n")
            before = entry["before"] or ""
            if before and not before.endswith("\n"):
                before += "\n"
            restore[key] = before + tail
    return probe.new_text(restore, text) if restore else None


def still_written(key: str, now: Any, written: Any, kind: str = "") -> bool:
    """Whether an owned key, or a whole file, still holds what connect wrote. The
    Codex TUI appends tables of its own, such as [tui], to the profile, which
    leaves the profile connect's. A TOML value Codex wrote back in its own form,
    as codex mcp add does with 300.0 for 300 and keys in another order, still
    holds the same values."""
    return (
        now == written
        or (
            key == "file"
            and isinstance(written, str)
            and bool(now)
            and now.startswith(written)
        )
        or (kind == "toml" and _same_toml(now, written))
    )


def _same_toml(now: Any, written: Any) -> bool:
    if not isinstance(now, str) or not isinstance(written, str):
        return False
    try:
        return harness_toml.loads(now) == harness_toml.loads(written)
    except ValueError:
        return False


# --- status ------------------------------------------------------------------------


def connections(manifest_dir: Path, cwd: Path) -> list[dict[str, Any]]:
    """What the undo record in manifest_dir says connect set up, one entry for each
    Claude Code settings file, Codex profile and Codex config.toml: the gateway,
    model and window written there, whether each file written still holds them,
    and the project settings in cwd that win over them, as connect warns. No
    entry holds a secret."""
    record = _record(manifest_dir / MANIFEST) or {}
    items = record.get("files") or []
    # Codex's shell settings that --delegate codex wrote, beside Claude Code's
    shell = [item for item in items if SHELL_POLICY in item["keys"]]
    skill = [item for item in items if Path(item["path"]).parent.name == CLAUDE_SKILL]
    found = []
    for item in items:
        path = Path(item["path"])
        written = {key: entry.get("written") for key, entry in item["keys"].items()}
        if item["kind"] == "json-env":
            token, helper = written.get(TOKEN_KEY), written.get(KEY_HELPER)
            window = str(written.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS") or "")
            scope = "project" if path.name == "settings.local.json" else "user"
            owned = [key for key, value in written.items() if value is not None]
            overrides = claude_overrides(cwd, owned, path) if scope == "user" else []
            found.append(
                {
                    "harness": "claude-code",
                    "scope": scope,
                    "gateway": written.get("ANTHROPIC_BASE_URL"),
                    "model": written.get("ANTHROPIC_MODEL"),
                    "context_window": int(window) if window.isdigit() else None,
                    "login": _login(token == "", token not in (None, NO_KEY), helper),
                    "key_command": helper,
                    "settings": str(path),
                    "files": [
                        file_state(other)
                        for other in items
                        if other is item
                        or Path(other["path"]).name == STATUS_LINE_SCRIPT
                        or other in shell
                    ],
                    "plugins": sorted(record.get("plugins") or {}),
                    "delegate": (
                        {
                            "to": "codex",
                            "plugin": CODEX_PLUGIN,
                            "installed_by_connect": CODEX_PLUGIN
                            in installed(manifest_dir).get("plugins", []),
                        }
                        if shell
                        else None
                    ),
                    "overrides": [
                        {"path": str(other), "keys": keys} for other, keys in overrides
                    ],
                }
            )
        elif (item["kind"] == "toml" and "model_provider" in item["keys"]) or (
            item["kind"] == "file" and path.name.endswith(".config.toml")
        ):
            # the profile, or the entries --app wrote into config.toml, up to the
            # MCP server --delegate claude-code puts last, whose keys are not the
            # provider's
            text = "\n".join(str(value) for value in written.values() if value)
            text, mcp, _ = text.partition(f"[{CLAUDE_MCP}]")
            profile = profile_values(text)
            catalog = profile.get("model_catalog_json")
            # the auth table connect writes: the shell, then -c and the command
            helper = (
                (profile.get("args") or [None])[-1] if "command" in profile else None
            )
            paired = [
                other
                for other in items
                if other is item
                or other["path"] == catalog
                or Path(other["path"]).name == "vsr.json"
                or other in skill
            ]
            found.append(
                {
                    "harness": "codex",
                    "profile": (
                        path.name[: -len(".config.toml")]
                        if item["kind"] == "file"
                        else None
                    ),
                    "gateway": str(profile.get("base_url") or "").removesuffix("/v1")
                    or None,
                    "model": profile.get("model"),
                    "review_model": _review_model(items, catalog),
                    "memory_model": profile.get("extract_model"),
                    "context_window": profile.get("model_context_window"),
                    "login": _login(
                        bool(profile.get("requires_openai_auth")),
                        bool(profile.get("env_key")),
                        helper,
                    ),
                    "key_env": profile.get("env_key"),
                    "key_command": helper,
                    "files": [file_state(other) for other in paired],
                    "delegate": (
                        {"to": "claude-code", "edits": bool(skill)} if mcp else None
                    ),
                    "overrides": [
                        {"path": str(other), "keys": ["model"]}
                        for other in codex_model_overrides(cwd)
                    ],
                }
            )
    return found


def _login(own: bool, keyed: bool, helper: str | None = None) -> str:
    if helper:
        return "key command"
    return "own login" if own else "gateway key" if keyed else "no key"


def _review_model(items: list[dict], catalog: str | None) -> str | None:
    """The reviewer the catalog connect wrote names for its main model."""
    item = next((i for i in items if catalog and i["path"] == catalog), None)
    try:
        text = item["keys"]["file"]["written"] if item else None
        models = json.loads(text or "{}").get("models") or [{}]
    except (KeyError, ValueError, AttributeError):
        return None
    return models[0].get("auto_review_model_override")


def file_state(item: dict) -> dict[str, Any]:
    """A recorded file now: as written, changed (naming the owned keys that no
    longer hold what connect wrote) or missing."""
    path = Path(item["path"])
    text = read(path)
    if text is None:
        return {"path": str(path), "state": "missing"}
    probe = Change(path, item["kind"], dict.fromkeys(item["keys"], ""))
    try:
        now = probe.raw(text)
        changed = [
            key
            for key, entry in item["keys"].items()
            if not still_written(key, now[key], entry["written"], item["kind"])
        ]
    except ValueError:  # no longer the JSON object connect wrote into
        changed = list(item["keys"])
    if not changed:
        return {"path": str(path), "state": "as written"}
    keys = {} if item["kind"] == "file" else {"changed": changed}
    return {"path": str(path), "state": "changed", **keys}


def profile_values(text: str) -> dict[str, Any]:
    """The settings of a profile connect wrote, one `key = <JSON>` a line. Its
    provider and auth tables repeat no key of another, so all share one dict."""
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition(" = ")
        if sep:
            try:
                values[key.strip()] = json.loads(value)
            except ValueError:
                continue
    return values


def token_from(env: dict[str, str], key_env: str) -> tuple[str, bool]:
    """The key from key_env, or a placeholder for a listener without keys."""
    value = env.get(key_env, "")
    return (value, True) if value else (NO_KEY, False)
