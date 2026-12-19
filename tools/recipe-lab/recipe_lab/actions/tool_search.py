"""Bounded search options for native tool replay, outside the served recipe."""

from recipe_lab.core.loop_evidence import check

REPEATS = ("repeated_tool_result", "resumed_tool_repeat", "repeated_assistant_reply")
TRIGGERS = (
    *REPEATS,
    "tool_timeout",
    "tool_repair_failure",
    "tool_failure_recurred",
    "failed_tool_result",
    "failed_test_result",
    "tool_failure_event",
    "recent_tool_error",
    "unresolved_test_failure",
)
MAX_EXTRA = 32


def normalize(options):
    if options is None:
        return None
    check(
        isinstance(options, dict) and set(options) <= {"standby", "max_extra"},
        "unexpected tool search option",
    )
    sources = options.get("standby", [])
    check(
        isinstance(sources, list)
        and sources
        and all(isinstance(s, str) and s in TRIGGERS for s in sources)
        and len(sources) == len(set(sources)),
        "standby must list distinct supported tool sources",
    )
    limit = options.get("max_extra", 16)
    check(
        type(limit) is int and 1 <= limit <= MAX_EXTRA,
        f"max_extra must be between 1 and {MAX_EXTRA}",
    )
    return {"standby": sources, "max_extra": limit}


def additions(recipe, lanes, options):
    """Use the existing trigger editor for sources declared by the parent."""
    signals = recipe["signals"]["conversation"]
    present = {s["feature"]["source"]["type"] for s in signals}
    names = {s["name"] for s in signals}
    for source in options["standby"]:
        if source in present:
            continue
        check(f"lab_{source}" not in names, "standby signal name collision")
        for lane in lanes:
            yield lane["name"], "activate", source, "off", "on"


def declare(recipe, source):
    """Materialize a single allowlisted source only in the selected child."""
    key = f"lab_{source}"
    recipe["signals"]["conversation"].append(
        {"name": key, "feature": {"type": "exists", "source": {"type": source}}}
    )
    return key
