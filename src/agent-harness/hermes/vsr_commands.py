"""Read-only slash commands. Preview never enters the Hermes delegation path."""

from collections.abc import Mapping

from .vsr_routing import DEFAULT_CONFIDENCE, DEFAULT_TIER, decide, validate

_PROBE = "Read the HTTP port from config.yaml"
# Advisory only. Hermes v1.1.2 checks the selected route, and newer versions
# can add levels without requiring the plugin to change its routing policy.
_KNOWN_EFFORTS = {
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
    "persistent",
    "none",
    "false",
    "disabled",
}
_FIRST_RUN = (
    "No vSR delegation to show for this session.\n"
    "/vsr status   Check saved settings locally.\n"
    "/vsr doctor   Check the decision runtime with a fixed example.\n"
    f"/vsr preview {_PROBE}\n"
    "Preview sends just the goal. Ask Hermes to delegate, then run /vsr."
)
_USAGE = (
    "Use /vsr for the latest delegation, /vsr details for skill counts,\n"
    "/vsr status, /vsr doctor or /vsr preview <goal>."
)


def _has_variables(settings):
    # The SDK exposes the saved block, before Hermes expands environment variables.
    for value in settings.values():
        fields = value.values() if isinstance(value, Mapping) else (value,)
        if any(isinstance(item, str) and "${" in item for item in fields):
            return True
    return False


def _route(tier, settings):
    spec = settings[tier]
    parts = [f"{tier} -> {spec['model']}"]
    if provider := spec.get("provider"):
        parts.append(f"provider: {provider}")
    effort = spec.get("reasoning_effort")
    if effort and effort.lower() in _KNOWN_EFFORTS:
        parts.append(f"effort: {effort}")
    return " | ".join(parts)


def _effort_warnings(settings):
    for tier in ("light", "strong"):
        effort = settings[tier].get("reasoning_effort")
        if effort and effort.lower() not in _KNOWN_EFFORTS:
            yield (
                f"Check {tier}.reasoning_effort. Hermes may reject this route. "
                "Omit it to use the inherited setting."
            )


def _status(settings):
    validate(settings)
    threshold = settings.get("min_confidence", DEFAULT_CONFIDENCE)
    return [
        f"Decision model: {settings.get('decision_model') or 'runtime default'}",
        _route("light", settings),
        _route("strong", settings),
        f"Route default: {settings.get('default', DEFAULT_TIER)} | min confidence: {threshold}",
        "Runtime not contacted. Try /vsr preview <goal> to check a decision.",
    ]


def _confidence(value, threshold):
    # Rounding must not make a fallback appear to meet the threshold.
    short = f"{value:.4g}"
    if (float(short) < threshold) != (value < threshold):
        return str(value)
    return short


def _preview(goal, settings):
    decision = decide(goal, settings)
    threshold = settings.get("min_confidence", DEFAULT_CONFIDENCE)
    lines = []
    if decision.choice is not None:
        confidence = _confidence(decision.confidence, threshold)
        lines.append(f"Decision: {decision.choice} | confidence: {confidence}")
    if decision.reason:
        reason = decision.reason
        if reason == "low confidence":
            reason += f" (below {threshold})"
        lines.append(f"Fallback to default: {reason}")
    lines.append(f"Route: {_route(decision.tier, settings)}")
    if decision.choice is None:
        lines.append("Check the decision runtime and delegation.backends.vsr.endpoint.")
    return lines


def _diagnose(settings, active):
    if not active:
        validate(settings)
        return ["Decision: skipped while vSR is inactive."], False
    decision = decide(_PROBE, settings)
    if decision.choice is None:
        return [
            f"Decision: failed ({decision.reason}) | default: {decision.tier}",
            "Check the runtime's /health and delegation.backends.vsr.endpoint.",
        ], False
    note = " (low confidence, using default)" if decision.reason else ""
    return [f"Decision: OK{note} | probe route: {decision.tier}"], True


def _generation(outcome):
    if not outcome:
        return ["Generation: not observed in this chat yet."]
    lines = [f"Generation: {outcome} (last observed request in this chat)"]
    if outcome in ("HTTP 401", "HTTP 403"):
        lines.append(
            "Check this profile's credentials and model access: hermes -p <profile> model"
        )
    return lines


def run_command(ctx, raw_args, activity):
    args = raw_args.split(maxsplit=1)
    if not args or args == ["details"]:
        return activity.report(ctx.session_id, details=bool(args)) or _FIRST_RUN
    status = args == ["status"]
    doctor = args == ["doctor"]
    if not status and not doctor and not (args[0] == "preview" and args[1:]):
        return _USAGE

    try:
        backends = ctx.services.backends
        settings = backends.config("vsr")
        backend = backends.selected("delegation")
    except Exception:
        # Hermes may raise a parser-specific error containing a config excerpt.
        return "Cannot read this profile's config.yaml. Run hermes config check."

    probe_ok = False
    warnings = []
    if doctor:
        lines = ["vSR doctor | fixed decision probe, no generation request"]
    else:
        lines = ["vSR status" if status else "vSR preview | no subagent started"]
    if status or doctor or backend != "vsr":
        lines.append(f"Saved backend: {backend}")
    if status:
        observed = activity.report(ctx.session_id)
        lines.append(
            "This session: vSR delegation recorded (see /vsr)"
            if observed
            else "This session: no vSR delegation recorded"
        )
    if not settings:
        lines.append(
            "Set light.model and strong.model under delegation.backends.vsr in config.yaml."
        )
    elif _has_variables(settings):
        lines.append(
            "The SDK returned unexpanded variables. Use literal values in "
            "delegation.backends.vsr for status, doctor and preview."
        )
    else:
        try:
            if doctor:
                diagnosis, probe_ok = _diagnose(settings, backend == "vsr")
                lines.extend(diagnosis)
                lines.extend(_route(tier, settings) for tier in ("light", "strong"))
            else:
                lines.extend(
                    _status(settings) if status else _preview(args[1], settings)
                )
            warnings = list(_effort_warnings(settings))
            lines.extend(warnings)
        except ValueError as exc:
            lines.append(f"Check delegation.backends.vsr in config.yaml: {exc}")
    if doctor:
        generation = activity.generation(ctx.session_id)
        lines.extend(_generation(generation))
        lines.append("Child model access is not tested by doctor.")
        if probe_ok and not warnings and generation in (None, "response observed"):
            lines.append(f"Next: /vsr preview {_PROBE}")
    if backend != "vsr":
        lines.append(
            "To route new children, set delegation.backend to vsr and start a new chat."
        )
    elif status:
        lines.append(
            "After a backend change, start a new chat. Existing chats can keep the previous backend."
        )
    return "\n".join(lines)
