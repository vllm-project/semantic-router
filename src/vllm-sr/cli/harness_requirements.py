"""What each agent harness needs from the Router, read from the harness layer.

recipes/harnesses/<harness>.yaml is the one source: connect's Router
configuration check reads it here, and the recipes' composer satisfies the same
fields. A built CLI carries the files' requirements as harness_assets/
harnesses.json, which tools/release/stage_harness_requirements.py writes from
them at build time; a source checkout reads the YAML itself. Either way the
same build() turns a file into a Harness, so the two cannot differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

PACKAGED = "harnesses.json"
# how far src/vllm-sr/cli/ sits below the repository root; a CLI installed where
# no repository is above it has REPO_HARNESSES None and reads its packaged copy
REPOSITORY_DEPTH = 3
_PARENTS = Path(__file__).resolve().parents
REPO_HARNESSES = (
    _PARENTS[REPOSITORY_DEPTH] / "recipes" / "harnesses"
    if len(_PARENTS) > REPOSITORY_DEPTH
    else None
)
PROTOCOLS = ("chat", "responses", "messages")
# A backend's canonical api_format, as the Router names it
BACKENDS = ("chat_completions", "responses", "messages")
IDENTITY_KEYS = ("session", "agent")
# An identity the Router works out itself, from the harness's User-Agent or system
# prompt, which it does only while identity.headers names nothing for that key
BUILTIN = "builtin"
ROUTER_KEYS = (
    "logins",
    "identity",
    "lossy",
    "defaults",
    "services",
    "tools",
    "limits",
)


@dataclass(frozen=True)
class Lossy:
    """Fields the Router has to be allowed to drop or approximate for this harness,
    toward the backends named (every backend when none is)."""

    fields: tuple[str, ...]
    why: str
    backends: tuple[str, ...] = ()


@dataclass(frozen=True)
class Default:
    """A request parameter the harness leaves out, which a decision whose models
    use one of these backends has to set."""

    name: str
    value: int
    why: str
    backends: tuple[str, ...] = ()


@dataclass(frozen=True)
class Service:
    name: str
    why: str


@dataclass(frozen=True)
class Tool:
    """A tool the harness declares that only a backend able to run it answers."""

    name: str
    needs: str


@dataclass(frozen=True)
class Harness:
    id: str
    title: str
    router_id: str | None
    protocol: str
    identity: dict[str, str] = field(default_factory=dict)
    lossy: tuple[Lossy, ...] = ()
    defaults: tuple[Default, ...] = ()
    services: tuple[Service, ...] = ()
    tools: tuple[Tool, ...] = ()
    max_output_tokens: int | None = None
    # the harness's name in a sentence, by default its title
    name: str = ""
    # the providers whose own login the harness can send upstream, each with
    # what it sends differently then (protocol, identity, lossy)
    logins: dict[str, dict[str, Any]] = field(default_factory=dict)
    connect: bool = False

    @property
    def login(self) -> str | None:
        """The one provider whose login the harness sends, when it has one."""
        return next(iter(self.logins)) if len(self.logins) == 1 else None

    def on_login(self, provider: str | None) -> Harness:
        """The harness as it talks to a gateway that presents provider's login."""
        changed = self.logins.get(provider or "") or {}
        if not changed:
            return self
        return Harness(
            **{
                **self.__dict__,
                "protocol": changed.get("protocol", self.protocol),
                "identity": changed.get("identity", self.identity),
                "lossy": (
                    tuple(_lossy(changed["lossy"], self.id))
                    if "lossy" in changed
                    else self.lossy
                ),
            }
        )


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{where} must be a list of strings")
    return tuple(value)


def _backends(value: Any, where: str) -> tuple[str, ...]:
    found = _strings(value, where)
    unknown = sorted(set(found) - set(BACKENDS))
    if unknown:
        raise ValueError(f"{where} names unknown backends {unknown}; use {BACKENDS}")
    return found


def _lossy(items: Any, harness: str) -> list[Lossy]:
    where = f"harness {harness}: router.lossy"
    if not isinstance(items, list):
        raise ValueError(f"{where} must be a list")
    found = []
    for item in items:
        if not isinstance(item, dict) or not item.get("why"):
            raise ValueError(f"{where}: each entry needs fields and why")
        found.append(
            Lossy(
                fields=_strings(item.get("fields"), f"{where}.fields"),
                why=str(item["why"]),
                backends=_backends(item.get("backends"), f"{where}.backends"),
            )
        )
    return found


def _identity(value: Any, harness: str) -> dict[str, str]:
    where = f"harness {harness}: router.identity"
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - set(IDENTITY_KEYS):
        raise ValueError(f"{where} takes only {IDENTITY_KEYS}")
    if not all(isinstance(v, str) and v for v in value.values()):
        raise ValueError(f"{where}: each value is a header name or {BUILTIN}")
    return {key: value[key].lower() for key in IDENTITY_KEYS if key in value}


def build(document: dict[str, Any]) -> Harness:
    """One harness file as connect reads it; a field it does not know fails, so a
    typo cannot quietly drop a requirement."""
    harness = str(document.get("id") or "")
    if not harness:
        raise ValueError("a harness file needs an id")
    protocol = document.get("protocol")
    if protocol not in PROTOCOLS:
        raise ValueError(f"harness {harness}: protocol must be one of {PROTOCOLS}")
    router = document.get("router") or {}
    if not isinstance(router, dict) or set(router) - set(ROUTER_KEYS):
        raise ValueError(
            f"harness {harness}: router takes only {', '.join(ROUTER_KEYS)}"
        )
    logins = router.get("logins") or {}
    for provider, changed in logins.items():
        if not isinstance(changed, dict) or set(changed) - {
            "protocol",
            "identity",
            "lossy",
        }:
            raise ValueError(
                f"harness {harness}: router.logins.{provider} takes only protocol,"
                " identity and lossy"
            )
        if "identity" in changed:
            changed["identity"] = _identity(changed["identity"], harness)
        if "lossy" in changed:
            _lossy(changed["lossy"], harness)
    defaults = []
    for item in router.get("defaults") or []:
        defaults.append(
            Default(
                name=str(item["name"]),
                value=int(item["value"]),
                why=str(item["why"]),
                backends=_backends(
                    item.get("backends"), f"harness {harness}: router.defaults"
                ),
            )
        )
    limits = router.get("limits") or {}
    return Harness(
        id=harness,
        title=str(document.get("title") or harness),
        name=str(document.get("name") or document.get("title") or harness),
        router_id=document.get("router_id"),
        protocol=protocol,
        identity=_identity(router.get("identity"), harness),
        lossy=tuple(_lossy(router.get("lossy") or [], harness)),
        defaults=tuple(defaults),
        services=tuple(
            Service(name=str(s["name"]), why=str(s["why"]))
            for s in router.get("services") or []
        ),
        tools=tuple(
            Tool(name=str(t["name"]), needs=str(t["needs"]))
            for t in router.get("tools") or []
        ),
        max_output_tokens=limits.get("max_output_tokens"),
        logins={str(p): dict(c) for p, c in logins.items()},
        connect=bool(document.get("connect")),
    )


def documents(directory: Path) -> dict[str, dict[str, Any]]:
    """Each harness file in directory, by id, as written."""
    found = {}
    for path in sorted(directory.glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("id") != path.stem:
            raise ValueError(f"{path.name}: its id must be its file name")
        found[path.stem] = document
    return found


def snapshot(directory: Path) -> dict[str, Any]:
    """What a built CLI carries: each file's requirements, checked by build()."""
    found = documents(directory)
    for document in found.values():
        build(document)
    return {"harnesses": found}


def _packaged() -> dict[str, Any] | None:
    try:
        text = (
            resources.files("cli.harness_assets")
            .joinpath(PACKAGED)
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError):
        return None
    return json.loads(text)


@cache
def harnesses() -> dict[str, Harness]:
    """Every harness the harness layer names, by id."""
    packaged = _packaged()
    if packaged is None:
        if REPO_HARNESSES is None or not REPO_HARNESSES.is_dir():
            raise ValueError(
                "this vllm-sr carries no harness requirements: it was built without"
                " recipes/harnesses"
            )
        packaged = snapshot(REPO_HARNESSES)
    return {key: build(document) for key, document in packaged["harnesses"].items()}


def get(harness: str) -> Harness:
    try:
        return harnesses()[harness]
    except KeyError:
        known = ", ".join(sorted(harnesses()))
        raise ValueError(
            f"no harness {harness!r} in the harness layer ({known})"
        ) from None
