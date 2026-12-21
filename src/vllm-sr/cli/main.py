"""vLLM Semantic Router CLI main entry point."""

from __future__ import annotations

import click

from cli import __version__
from cli.commands.benchmark import benchmark
from cli.commands.completion import completion
from cli.commands.connect import connect
from cli.commands.connect_agy import antigravity as connect_antigravity
from cli.commands.connect_dsh import deepseek_harness as connect_dsh
from cli.commands.connect_envfile import copilot_cli as connect_copilot_cli
from cli.commands.connect_envfile import cursor as connect_cursor
from cli.commands.connect_openclaw import openclaw as connect_openclaw
from cli.commands.connect_opencode import opencode as connect_opencode
from cli.commands.connect_pi import pi as connect_pi
from cli.commands.general import config
from cli.commands.instance import instance
from cli.commands.optimize import optimize
from cli.commands.recipe import recipe
from cli.commands.request import request
from cli.commands.route import route
from cli.commands.rsi import rsi
from cli.commands.runtime import dashboard, logs, serve, status, stop
from cli.commands.storage import storage
from cli.commands.usage import usage
from cli.terminal import brand

logo = r"""
       _ _     __  __       ____  ____
__   _| | |_ _|  \/  |     / ___||  _ \
\ \ / / | | | | |\/| |_____\___ \| |_) |
 \ V /| | | |_| | |  |_____|___) |  _ <
  \_/ |_|_|\__,_|_|  |     |____/|_| \_\

vLLM Semantic Router - Intelligent routing for vLLM
"""

# each harness after Claude Code and Codex lives in a module of its own, beside
# the commands it shares
connect.add_command(connect_pi)
connect.add_command(connect_opencode)
connect.add_command(connect_openclaw)
connect.add_command(connect_dsh)
connect.add_command(connect_antigravity)
connect.add_command(connect_copilot_cli)
connect.add_command(connect_cursor)

REGISTERED_COMMANDS = (
    serve,
    config,
    route,
    request,
    connect,
    benchmark,
    optimize,
    rsi,
    status,
    logs,
    stop,
    dashboard,
    completion,
    recipe,
    storage,
    instance,
    usage,
)


@click.group(invoke_without_command=True)
@click.option("--version", is_flag=True, help="Show version and exit.")
@click.pass_context
def main(ctx: click.Context, version: bool) -> None:
    """vLLM Semantic Router CLI - Signal-driven routing across LLM providers, with a built-in model runtime."""
    if version:
        click.echo(f"vllm-sr version: {__version__}")
        ctx.exit()

    if ctx.invoked_subcommand is None:
        brand(logo)
        click.echo(ctx.get_help())


for command in REGISTERED_COMMANDS:
    main.add_command(command)


if __name__ == "__main__":
    main()
