"""Conservative capability checks shared by the planner and evidence readers."""


def strategy(recipe, doc=None):
    router = ((doc or {}).get("global") or {}).get("router") or {}
    return recipe.get("strategy") or router.get("strategy") or "priority"


def algorithm(lane):
    configured = lane.get("algorithm")
    if configured is not None:
        return configured.get("type") if isinstance(configured, dict) else None
    if (
        lane.get("action")
        or lane.get("retention")
        or len(lane.get("modelRefs") or []) != 1
    ):
        return None
    return "static"


def single_static(lane):
    refs = lane.get("modelRefs") or []
    return (
        algorithm(lane) == "static"
        and len(refs) == 1
        and isinstance(refs[0], dict)
        and bool(refs[0].get("model"))
        and not any(
            lane.get(key) for key in ("retention", "action", "fallback", "handoff")
        )
    )


def requires_router(recipe, doc=None):
    if strategy(recipe, doc) != "priority":
        return "non_priority_strategy"
    router = ((doc or {}).get("global") or {}).get("router") or {}
    if (router.get("learning") or {}).get("enabled"):
        return "router_learning"
    if any(d.get("handoff") for d in recipe.get("decisions", [])):
        return "native_session_policy"
    if any(d.get("retention") for d in recipe.get("decisions", [])):
        return "session_retention"
    if any(d.get("session_policy") for d in recipe.get("decisions", [])):
        return "native_session_policy"
    return None
