"""`vllm-sr serve --recipe <id|link>`: start a routing recipe before its models
are connected, and wait while the Dashboard sets them up."""

from __future__ import annotations

import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

from cli.instance_paths import recipe_workspace_directory
from cli.pending_activation import read_pending_activation
from cli.recipe_setup import (
    RecipeSetup,
    RecipeSource,
    clear_marker,
    has_bound_model,
    load_config,
    marker_file,
    published_names,
    read_marker,
    write_marker,
    write_workspace,
)
from cli.runtime_stack import RuntimeStackLayout
from cli.terminal import echo, fields, heading, hint, success, warning

POLL_SECONDS = 2.0

KUBERNETES_MESSAGE = (
    "--recipe sets models up in the Dashboard, which runs on the local Docker "
    "stack only. For Kubernetes, write the recipe's config and fill in its "
    "providers: vllm-sr recipe export '<link>' --output config.yaml, then "
    "vllm-sr serve --target kubernetes --config config.yaml"
)


class _TerminatedError(Exception):
    """SIGTERM while waiting for the setup."""


def prepare_recipe(
    reference: str,
    *,
    platform: str | None,
    decision_model: str | None,
    source: RecipeSource | None = None,
) -> tuple[RecipeSetup, Path]:
    """Resolve the reference offline and write the recipe's placeholder config
    into its workspace; return the selection and the config's path."""
    source = source or RecipeSource()
    setup = source.resolve(reference, platform=platform, decision_model=decision_model)
    for note in setup.notes:
        echo(note, err=True)
    config = source.placeholders(setup)
    config_path = write_workspace(
        recipe_workspace_directory(setup.recipe),
        config,
        source.render,
        source.assets(setup.recipe),
    )
    return setup, config_path


def recipe_marker_hook(setup: RecipeSetup) -> Callable[[Path], None]:
    """What serve does once the runtime config is in place: a config with no
    bound model awaits the Dashboard's setup; an activated one serves."""

    def mark(runtime_config: Path) -> None:
        if has_bound_model(load_config(runtime_config)):
            clear_marker(runtime_config)
        else:
            write_marker(runtime_config, setup)

    return mark


def log_recipe_setup(setup: RecipeSetup, stack_layout: RuntimeStackLayout) -> None:
    """Say that the Router is up, what it waits for, and where to set it up."""
    success("The Router is up and waiting for models")
    echo()
    heading("Recipe setup")
    needs = f"none connected: {setup.decisions} decisions need a model"
    if setup.exempt:
        needs += f"; {setup.exempt} block requests and need none"
    fields(
        (
            ("Recipe", f"{setup.title} {setup.version} ({setup.recipe})"),
            (
                "Style",
                f"{setup.style}: the Dashboard preselects its recommended models",
            ),
            (
                "Decision model",
                f"{setup.decision_model} on {setup.platform or 'the auto-detected platform'}",
            ),
            ("Models", needs),
            ("Dashboard", stack_layout.dashboard_url),
            (
                "Routing",
                "works now: the Dashboard's Try routing shows each prompt's decision; no model is called",
            ),
        )
    )


def wait_for_recipe_activation(
    runtime_config: Path,
    *,
    dashboard_running: Callable[[], bool],
    interval: float = POLL_SECONDS,
) -> bool:
    """Wait until the Dashboard activates the recipe, which ends its setup.

    Returns False when Ctrl-C or SIGTERM ends the wait; the stack keeps running.
    Raises if the Dashboard exits.
    """

    def stop(_signum, _frame):
        raise _TerminatedError

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        message = "Waiting for the recipe's setup in the Dashboard"
        if sys.stdin.isatty():
            message += " (Ctrl-C stops waiting; the stack keeps running)"
        hint(message)
        while marker_file(runtime_config).exists():
            if not dashboard_running():
                raise RuntimeError(
                    "The Dashboard exited during the recipe's setup; see `vllm-sr logs dashboard`"
                )
            time.sleep(interval)
        return True
    except (KeyboardInterrupt, _TerminatedError):
        return False
    finally:
        signal.signal(signal.SIGTERM, previous)


def log_recipe_activated(
    setup: RecipeSetup,
    stack_layout: RuntimeStackLayout,
    listener_port: int | None,
    source: RecipeSource | None = None,
    published: list[str] | None = None,
) -> None:
    """Say how clients reach the active recipe, under the names the active
    config publishes it under."""
    source = source or RecipeSource()
    document = source.document(setup)
    names = published or document["recipe"]["model_names"]
    port = (listener_port or 8899) + stack_layout.port_offset
    success(f"Activated: {setup.title} routes every decision to a live model")
    echo()
    heading("Connect your agent")
    model = names[0] if len(names) == 1 else f"{names[0]} (or {', '.join(names[1:])})"
    rows = [
        ("Endpoint", f"http://localhost:{port}/v1"),
        ("Model", model),
    ]
    for index, harness in enumerate(document["harnesses"]):
        rows.append(("Connect" if index == 0 else "", harness["command"]))
    rows.append(("Dashboard", stack_layout.dashboard_url))
    fields(rows)


def finish_recipe_serve(
    setup: RecipeSetup,
    runtime_config: Path,
    stack_layout: RuntimeStackLayout,
    dashboard_running,
) -> None:
    """After the stack is up: wait for the setup when it is pending, then say how
    to connect; an activated recipe needs no wait."""
    if read_marker(runtime_config) is None:
        return
    if not wait_for_recipe_activation(
        runtime_config, dashboard_running=dashboard_running
    ):
        hint(
            "Stopped waiting. The stack and the Dashboard keep running; activate the "
            "recipe there, then connect your agent with `vllm-sr connect <harness> --check`."
        )
        return
    if read_pending_activation(runtime_config) is not None:
        warning(
            "The recipe is activated, and the Router needs a restart to serve it: "
            "run `vllm-sr serve` again."
        )
        return
    config = load_config(runtime_config)
    listeners = config.get("listeners") or [{}]
    port = listeners[0].get("port") if isinstance(listeners[0], dict) else None
    log_recipe_activated(
        setup,
        stack_layout,
        port if isinstance(port, int) else None,
        published=published_names(config, setup.recipe),
    )
