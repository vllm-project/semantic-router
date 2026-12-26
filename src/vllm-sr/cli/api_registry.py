"""The APIs the Router speaks, as its API registry (src/semantic-router/pkg/apiregistry) names them.

An API is named by the API, not its vendor; ``openai`` and ``anthropic`` are accepted as aliases of
``chat_completions`` and ``messages`` wherever an API is named (``providers.models[].api_format`` values and
``listeners[].apis`` keys) and read as those names. A schema ID names whose specification and which version.
The generated config schema lists the same names (tests check the two agree).
"""

from __future__ import annotations

API_NAMES = (
    "chat_completions",
    "responses",
    "messages",
    "images",
    "image_edits",
    "speech",
    "embeddings",
    "systemone",
)
ALIASES = {"openai": "chat_completions", "anthropic": "messages"}
# The APIs a listener without apis serves.
DEFAULT_LISTENER_APIS = (
    "chat_completions",
    "responses",
    "messages",
    "images",
    "image_edits",
    "speech",
)
# The APIs no listener serves yet: provider models may name them as api_format, listeners[].apis may not.
UPSTREAM_ONLY = frozenset({"embeddings"})
# Each API's schema IDs; the first is an upstream's default, except systemone's.
SCHEMAS = {
    "chat_completions": ("openai/v1",),
    "responses": ("openai/v1",),
    "messages": ("anthropic/2023-06-01",),
    "images": ("openai/v1",),
    "image_edits": ("openai/v1",),
    "speech": ("openai/v1",),
    "embeddings": ("openai/v1",),
    "systemone": ("vllm-sr/5.0", "vllm-sr/4.0", "systemone/0.2"),
}
# The schemas a listener may serve a versioned API in; the first is the default.
LISTENER_SCHEMAS = {"systemone": ("vllm-sr/5.0", "vllm-sr/4.0")}
UPSTREAM_DEFAULTS = {"systemone": "systemone/0.2"}
# The settings an API takes on a listener besides schema and models.
SETTINGS = {
    "chat_completions": ("unserved_models",),
    "responses": ("unserved_models",),
    "messages": ("unserved_models",),
    "systemone": ("max_deadline_ms", "vsr"),
}


def accepted_names() -> tuple[str, ...]:
    return (*API_NAMES, *ALIASES)


def listener_names() -> tuple[str, ...]:
    """The names listeners[].apis accepts: accepted_names without the upstream-only APIs."""
    return tuple(name for name in accepted_names() if name not in UPSTREAM_ONLY)


def listener_api_names() -> tuple[str, ...]:
    """The APIs a listener can serve, by name (no aliases), as the Go validator lists them."""
    return tuple(name for name in API_NAMES if name not in UPSTREAM_ONLY)


def canonical_api(name: str) -> str:
    """The API a name or alias names; ValueError for neither."""
    if name in API_NAMES:
        return name
    if name in ALIASES:
        return ALIASES[name]
    raise ValueError(
        f"api {name!r} is not supported; the apis are {', '.join(API_NAMES)} "
        f"(openai and anthropic are aliases of chat_completions and messages)"
    )


def canonical_listener_api(name: str) -> str:
    """The API a listeners[].apis key names; ValueError, listing only the APIs a listener serves, for a name
    that is no API (as the Go validator does), and a dedicated one for an upstream-only API.
    """
    if name not in listener_names() and name not in UPSTREAM_ONLY:
        raise ValueError(
            f"api {name!r} is not supported; the apis are {', '.join(listener_api_names())} "
            f"(openai and anthropic are aliases of chat_completions and messages)"
        )
    api = ALIASES.get(name, name)
    if api in UPSTREAM_ONLY:
        raise ValueError(
            f"the {api} API is upstream-only: name it in providers.models[].api_format, not in listeners[].apis"
        )
    return api


def upstream_schema(api: str, schema: str | None) -> str:
    """The schema an upstream speaks an API in: its own, else the API's upstream default; ValueError for one
    the API does not have."""
    name = canonical_api(api)
    if schema is None:
        return UPSTREAM_DEFAULTS.get(name, SCHEMAS[name][0])
    if schema not in SCHEMAS[name]:
        raise ValueError(
            f"schema {schema!r} is not a schema of api {name}; its schemas are {', '.join(SCHEMAS[name])}"
        )
    return schema
