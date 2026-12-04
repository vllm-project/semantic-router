"""Router-managed response cache inspection and lifecycle commands."""

from __future__ import annotations

import json
import sys
from typing import Any

import click

from cli.commands.common import exit_with_logged_error
from cli.router_management_client import (
    RESPONSE_CACHE_PATH,
    RouterManagementClient,
)
from cli.terminal import echo, fields, heading, success
from cli.utils import get_logger

log = get_logger(__name__)

_REQUIRED_PARTITION_FIELDS: tuple[tuple[str, str], ...] = (
    ("recipe", "--recipe"),
    ("request_model", "--request-model"),
    ("selected_model", "--selected-model"),
    ("protocol", "--protocol"),
)
_ALL_PARTITION_FIELDS: tuple[tuple[str, str], ...] = (
    ("recipe", "--recipe"),
    ("decision", "--decision"),
    ("request_model", "--request-model"),
    ("selected_model", "--selected-model"),
    ("protocol", "--protocol"),
    ("namespace", "--namespace"),
    ("epoch", "--epoch"),
)


def _build_selector(
    *,
    recipe: str | None = None,
    decision: str | None = None,
    request_model: str | None = None,
    selected_model: str | None = None,
    protocol: str | None = None,
    namespace: str | None = None,
    epoch: str | None = None,
    require_partition: bool = False,
) -> dict[str, Any] | None:
    raw_values: dict[str, str | None] = {
        "recipe": recipe,
        "decision": decision,
        "request_model": request_model,
        "selected_model": selected_model,
        "protocol": protocol,
        "namespace": namespace,
        "epoch": epoch,
    }

    for key, flag in _ALL_PARTITION_FIELDS:
        value = raw_values[key]
        if value is not None and not value.strip():
            raise click.UsageError(f"{flag} must not be empty.")

    if not require_partition and not any(
        value is not None for value in raw_values.values()
    ):
        return None

    missing = [
        flag for key, flag in _REQUIRED_PARTITION_FIELDS if raw_values[key] is None
    ]
    if missing:
        raise click.UsageError(
            "Exact partition key required (the Router does not match partial filters). "
            f"Missing: {', '.join(missing)}. "
            "Pass --recipe, --request-model, --selected-model, and --protocol "
            "(plus --decision, --namespace, and --epoch when set on that partition), "
            "or run `flush` without partition flags to advance the global epoch."
        )

    partition = {
        key: value.strip() for key, value in raw_values.items() if value is not None
    }
    return {"partition": partition}


def _format_invalidation_counts(payload: dict[str, Any]) -> tuple[str, str]:
    if payload.get("count_unknown") is True:
        return "unknown", "unknown"
    return (
        str(payload.get("matched_estimate", 0)),
        str(payload.get("deleted", 0)),
    )


def _is_interactive() -> bool:
    return hasattr(sys.stdin, "isatty") and sys.stdin.isatty()


def _connection_options(command=None, *, timeout: float = 15.0):
    def decorate(command):
        command = click.option(
            "--json",
            "output_json",
            is_flag=True,
            help="Print the raw JSON response payload.",
        )(command)
        command = click.option(
            "--token-env", default="VSR_MGMT_TOKEN", show_default=True
        )(command)
        command = click.option(
            "--timeout", type=float, default=timeout, show_default=True
        )(command)
        return click.option(
            "--endpoint",
            default=None,
            help="Router management origin or /api/v1 root.",
        )(command)

    return decorate(command) if command is not None else decorate


def _selector_options(func):
    options = [
        click.option("--recipe", default=None, help="Exact partition recipe name."),
        click.option(
            "--decision",
            default=None,
            help="Exact partition decision name when matched (optional).",
        ),
        click.option(
            "--request-model",
            default=None,
            help="Exact partition incoming requested model.",
        ),
        click.option(
            "--selected-model",
            default=None,
            help="Exact partition routed target model.",
        ),
        click.option(
            "--protocol",
            default=None,
            help="Exact partition wire protocol and mode (e.g. openai.chat.v1:body).",
        ),
        click.option(
            "--namespace",
            default=None,
            help="Exact partition namespace hash when scoped (optional).",
        ),
        click.option(
            "--epoch",
            default=None,
            help="Exact partition revision/guard epoch when set (optional).",
        ),
    ]
    for opt in reversed(options):
        func = opt(func)
    return func


@click.group("response-cache")
def response_cache_group() -> None:
    """Inspect or manage the Router response cache."""


@response_cache_group.command("capabilities")
@_connection_options
@exit_with_logged_error(log)
def response_cache_capabilities(
    endpoint: str | None,
    timeout: float,
    token_env: str,
    output_json: bool,
) -> None:
    """Get response cache backend capabilities."""

    client = RouterManagementClient(endpoint, timeout=timeout, token_env=token_env)
    data = client.get_response_cache_capabilities().payload
    if output_json:
        click.echo(json.dumps(data, indent=2, sort_keys=True))
        return

    payload = data if isinstance(data, dict) else {}
    heading("Response cache capabilities")
    fields((("Endpoint", client.base_url + RESPONSE_CACHE_PATH + "/capabilities"),))
    echo()
    fields(
        [
            ("Backend", str(payload.get("backend", "-"))),
            ("Exact", str(payload.get("exact", False)).lower()),
            ("Semantic", str(payload.get("semantic", False)).lower()),
            ("Per-entry TTL", str(payload.get("per_entry_ttl", False)).lower()),
            ("Stats", str(payload.get("stats", False)).lower()),
            ("Invalidate", str(payload.get("invalidate", False)).lower()),
            ("Flush", str(payload.get("flush", False)).lower()),
            ("Shared", str(payload.get("shared", False)).lower()),
            ("Consistency model", str(payload.get("consistency_model") or "-")),
        ]
    )


@response_cache_group.command("stats")
@_connection_options
@exit_with_logged_error(log)
def response_cache_stats(
    endpoint: str | None,
    timeout: float,
    token_env: str,
    output_json: bool,
) -> None:
    """Get response cache performance and usage statistics."""

    client = RouterManagementClient(endpoint, timeout=timeout, token_env=token_env)
    data = client.get_response_cache_stats().payload
    if output_json:
        click.echo(json.dumps(data, indent=2, sort_keys=True))
        return

    payload = data if isinstance(data, dict) else {}
    heading("Response cache statistics")
    fields((("Endpoint", client.base_url + RESPONSE_CACHE_PATH + "/stats"),))
    echo()
    fields(
        [
            ("Total entries", str(payload.get("total_entries", 0))),
            ("Hit count", str(payload.get("hit_count", 0))),
            ("Miss count", str(payload.get("miss_count", 0))),
            ("Hit ratio", str(payload.get("hit_ratio", 0.0))),
            ("Exact hit count", str(payload.get("exact_hit_count", 0))),
            ("Semantic hit count", str(payload.get("semantic_hit_count", 0))),
            ("L1 hit count", str(payload.get("l1_hit_count", 0))),
            ("L2 hit count", str(payload.get("l2_hit_count", 0))),
            ("L1 entries", str(payload.get("l1_entries", 0))),
            ("Singleflight waiters", str(payload.get("singleflight_waiters", 0))),
            ("Invalidation count", str(payload.get("invalidation_count", 0))),
            ("Stale miss count", str(payload.get("stale_miss_count", 0))),
            ("Fail-open count", str(payload.get("fail_open_count", 0))),
        ]
    )


@response_cache_group.command("health")
@_connection_options
@exit_with_logged_error(log)
def response_cache_health(
    endpoint: str | None,
    timeout: float,
    token_env: str,
    output_json: bool,
) -> None:
    """Check response cache backend health."""

    client = RouterManagementClient(endpoint, timeout=timeout, token_env=token_env)
    data = client.get_response_cache_health().payload
    if output_json:
        click.echo(json.dumps(data, indent=2, sort_keys=True))
        return

    payload = data if isinstance(data, dict) else {}
    status = payload.get("status", "unknown")
    caps = payload.get("capabilities") or {}
    backend = caps.get("backend", "-")

    heading("Response cache health")
    fields((("Endpoint", client.base_url + RESPONSE_CACHE_PATH + "/health"),))
    echo()
    fields(
        [
            ("Status", str(status)),
            ("Backend", str(backend)),
        ]
    )


@response_cache_group.command("flush")
@click.option(
    "--yes",
    "-y",
    "confirmed",
    is_flag=True,
    help="Confirm flush without interactive prompt.",
)
@_selector_options
@_connection_options(timeout=30.0)
@exit_with_logged_error(log)
def response_cache_flush(
    confirmed: bool,
    recipe: str | None,
    decision: str | None,
    request_model: str | None,
    selected_model: str | None,
    protocol: str | None,
    namespace: str | None,
    epoch: str | None,
    endpoint: str | None,
    timeout: float,
    token_env: str,
    output_json: bool,
) -> None:
    """Advance the global response-cache epoch or one exact partition epoch.

    Omit all partition flags to advance the global epoch. To target one
    partition, pass the exact partition key (--recipe, --request-model,
    --selected-model, and --protocol, plus --decision, --namespace, and
    --epoch when set on that partition); the Router does not match partial
    filters.
    """

    selector = _build_selector(
        recipe=recipe,
        decision=decision,
        request_model=request_model,
        selected_model=selected_model,
        protocol=protocol,
        namespace=namespace,
        epoch=epoch,
        require_partition=False,
    )

    if not confirmed:
        if not _is_interactive():
            raise click.ClickException(
                "Confirmation required. Run with --yes in non-interactive environments."
            )
        prompt = (
            "Are you sure you want to advance the global response-cache epoch "
            "(flushing all partitions)?"
            if selector is None
            else "Are you sure you want to flush this exact response-cache partition?"
        )
        click.confirm(prompt, abort=True, err=True)

    client = RouterManagementClient(endpoint, timeout=timeout, token_env=token_env)
    data = client.flush_response_cache(selector=selector).payload
    if output_json:
        click.echo(json.dumps(data, indent=2, sort_keys=True))
        return

    payload = data if isinstance(data, dict) else {}
    matched, deleted = _format_invalidation_counts(payload)
    success("Response cache flushed")
    fields(
        [
            ("Deleted", deleted),
            ("Matched estimate", matched),
        ]
    )


@response_cache_group.command("invalidate")
@click.option(
    "--execute/--dry-run",
    default=False,
    show_default=True,
    help="Execute invalidation (default is dry-run mode for safety).",
)
@_selector_options
@_connection_options(timeout=30.0)
@exit_with_logged_error(log)
def response_cache_invalidate(
    execute: bool,
    recipe: str | None,
    decision: str | None,
    request_model: str | None,
    selected_model: str | None,
    protocol: str | None,
    namespace: str | None,
    epoch: str | None,
    endpoint: str | None,
    timeout: float,
    token_env: str,
    output_json: bool,
) -> None:
    """Dry-run or invalidate one exact response-cache partition.

    The Router advances the epoch for an exact partition key, not a partial
    filter. Pass --recipe, --request-model, --selected-model, and --protocol
    (plus --decision, --namespace, and --epoch when set on that partition).
    """

    selector = _build_selector(
        recipe=recipe,
        decision=decision,
        request_model=request_model,
        selected_model=selected_model,
        protocol=protocol,
        namespace=namespace,
        epoch=epoch,
        require_partition=True,
    )
    client = RouterManagementClient(endpoint, timeout=timeout, token_env=token_env)
    dry_run = not execute
    data = client.invalidate_response_cache(selector=selector, dry_run=dry_run).payload
    if output_json:
        click.echo(json.dumps(data, indent=2, sort_keys=True))
        return

    payload = data if isinstance(data, dict) else {}
    matched, deleted = _format_invalidation_counts(payload)
    if dry_run:
        heading("Response cache invalidation (dry-run)")
        fields(
            [
                ("Matched estimate", matched),
                ("Deleted", deleted),
            ]
        )
        echo("Pass --execute to perform actual invalidation.")
    else:
        success("Response cache invalidation completed")
        fields(
            [
                ("Deleted", deleted),
                ("Matched estimate", matched),
            ]
        )
