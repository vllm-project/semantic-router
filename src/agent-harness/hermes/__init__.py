"""Public Hermes SDK entry point for vSR delegation."""

from hermes_sdk import Plugin, model, skill, subagent, tool, turn
from hermes_sdk.providers import DelegationProvider, DelegationRouteError

from .vsr_activity import Activity, read_receipt
from .vsr_commands import run_command
from .vsr_routing import route

plugin = Plugin()


class VsrDelegation(DelegationProvider):
    name = "vsr"
    display_name = "vLLM Semantic Router"
    summary = "Choose the light or strong route from each subagent's goal."

    def description(self, config):
        return (
            "vSR routes each child using only its goal. State the operation and "
            "expected result there, for example reading a setting or tracing how "
            "it changes. Put supporting material in context."
        )

    def route_task(self, task, config):
        try:
            return route(task, self.settings(config))
        except ValueError as exc:
            raise DelegationRouteError(str(exc)) from exc


plugin.provider(VsrDelegation())
activity = Activity()


@plugin.on(subagent.started)
def child_started(ctx, event):
    if ctx.services.backends.selected("delegation") == "vsr":
        activity.start(
            event.parent_session_id, event.child_session_id, event.child_subagent_id
        )


@plugin.on(skill.lifecycle)
def skill_changed(ctx, event):
    if event.action == "loaded":
        activity.load(
            event.session_id, event.task_id, event.reused, event.reuse_after_patch
        )


@plugin.on(subagent.stopped)
def child_stopped(ctx, event):
    activity.stop(event.parent_session_id, event.child_session_id, event.child_status)


@plugin.on(turn.end)
def turn_ended(ctx, event):
    activity.turn_ended(
        event.session_id,
        event.task_id,
        event.turn_id,
        completed=event.completed,
        failed=event.failed,
        interrupted=event.interrupted,
    )


@plugin.on(model.request.finished)
def model_seen(ctx, event):
    activity.attempt(event.session_id, event.started_at, "response observed")
    activity.model(
        event.session_id,
        event.task_id,
        event.response_model or event.model,
        event.turn_id,
        started_at=event.started_at,
    )


@plugin.on(model.request.failed)
def model_failed(ctx, event):
    # Never read error text or request previews. Either can contain user data.
    code = event.status_code
    outcome = (
        f"HTTP {code}"
        if type(code) is int and code in range(100, 600)
        else "request failed"
    )
    activity.attempt(event.session_id, event.started_at, outcome)


@plugin.on(tool.finished)
def delegation_finished(ctx, event):
    if event.tool_name != "delegate_task":
        return
    if (event.args.get("action") or "").strip().lower() not in ("", "spawn"):
        return
    data = read_receipt(event.result)
    # A background handle lacks the backend field provided on completed routes.
    if (
        data.get("status") == "dispatched"
        and ctx.services.backends.selected("delegation") != "vsr"
    ):
        data = {}
    activity.finish(event.session_id, data)


@plugin.command(
    "vsr",
    description="Show the latest delegation, check settings or preview a goal",
    args_hint="[status | doctor | preview <goal> | details]",
    argument_mode="mixed",
)
def show_routes(ctx, raw_args):
    return run_command(ctx, raw_args, activity)
