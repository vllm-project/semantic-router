"""Edit one v0.5 model reference for tools with no visible assistant history."""

if __package__:
    from .loop_evidence import check, require_isolated, sha
    from .window_action import guard_leaves, named, space_mapping
else:
    from loop_evidence import check, require_isolated, sha
    from window_action import guard_leaves, named, space_mapping


def first_tool_edit(doc, raw, *, public_model, config_sha256, model):
    space = space_mapping(raw)
    identity = ("public_model", "recipe", "decision")
    required = ("tools_signal", "disabled_signal")
    optional = ("assistant_signal",)
    declared = {k for k in optional if space.get(k) is not None}
    check(
        set(space)
        == {
            "schema",
            "action",
            "base_config_sha256",
            "allowed_models",
            *identity,
            *required,
            *declared,
        }
        and space["schema"] == "recipe-lab-first-tool-space-v1"
        and space["action"] == "first_tool_model",
        "expected a first-tool model action declaration",
    )
    check(
        sha(space["base_config_sha256"]) == config_sha256
        and space["public_model"] == public_model,
        "first-tool space differs from the parent",
    )
    check(
        all(
            isinstance(space[k], str) and space[k].strip()
            for k in (*identity, *required, *declared)
        )
        and len({space[k] for k in (*required, *declared)})
        == len(required) + len(declared),
        "expected named targets and distinct conversation signals",
    )
    allowed = space["allowed_models"]
    check(
        isinstance(allowed, list)
        and all(isinstance(v, str) and v.strip() for v in allowed)
        and len(allowed) >= 2
        and len(set(allowed)) == len(allowed)
        and model in allowed,
        "choose a model from the declared first-tool space",
    )
    check(isinstance(doc, dict), "expected a v0.5 configuration mapping")
    recipe = require_isolated(doc, public_model)
    check(
        recipe["name"] == space["recipe"], "first-tool space points to another recipe"
    )
    requirements = recipe.get("candidate_requirements")
    check(
        isinstance(requirements, dict)
        and requirements.get("capabilities") == "declared"
        and requirements.get("context") == "known_limits",
        "the recipe must enforce declared capabilities and known context limits",
    )
    providers = doc.get("providers")
    check(isinstance(providers, dict), "expected a provider registry")
    for backend in allowed:
        entry = named(providers.get("models"), backend, "provider model")
        capabilities = entry.get("capabilities")
        check(
            isinstance(capabilities, list)
            and all(isinstance(tag, str) for tag in capabilities),
            f"{backend}: expected model capability names",
        )
        # Match the Router's ModelCapabilities aliases for these two demands.
        tags = {tag.strip().lower() for tag in capabilities}
        check(
            tags.intersection(("chat", "text"))
            and tags.intersection(("tool_use", "tools")),
            f"{backend}: text and tools capabilities required",
        )
        check(
            all(
                type(entry.get(k)) is int and entry[k] > 0
                for k in ("context_window_size", "max_output_tokens")
            ),
            f"{backend}: positive integer context and output limits required",
        )
    decision = named(recipe["decisions"], space["decision"], "decision")
    refs = decision.get("modelRefs")
    check(
        (decision.get("algorithm") or {}).get("type") == "static"
        and isinstance(refs, list)
        and len(refs) == 1
        and isinstance(refs[0], dict)
        and set(refs[0]) == {"model"},
        "first-tool action requires one plain static model reference",
    )
    minimum = (decision.get("algorithm") or {}).get("minimum_candidates", 1)
    check(
        type(minimum) is int and 1 <= minimum <= len(refs),
        f"the decision declares {minimum!r} candidates for {len(refs)} model reference(s)",
    )
    before = refs[0]["model"]
    check(
        before in allowed and before != model,
        "first-tool action must change a declared model",
    )
    verify_guards(recipe, decision, space)
    changed = {**decision, "modelRefs": [{"model": model}]}
    replacement = {
        **recipe,
        "decisions": [changed if d is decision else d for d in recipe["decisions"]],
    }
    scope = (
        "all requests matching this decision; the guard requires tools offered "
        "and tool choice enabled"
    )
    if space.get("assistant_signal") is not None:
        scope += ", with no assistant messages visible to the Router"
    return {
        **doc,
        "recipes": [replacement if r is recipe else r for r in doc["recipes"]],
    }, {
        "action": space["action"],
        "decision": space["decision"],
        "before_model": before,
        "after_model": model,
        "request_scope": scope,
    }


def _counted(signal, source, *, at_least_one=False):
    """An existence guard or a positive count over one declared source."""
    feature = signal.get("feature") or {}
    if feature.get("source") != source:
        return False
    if feature.get("type") == "exists":
        return True
    return (
        feature.get("type") == "count"
        and set(signal.get("predicate") or {}) == {"gte"}
        and type(signal["predicate"]["gte"]) in (int, float)
        and (not at_least_one or signal["predicate"]["gte"] == 1)
    )


def verify_guards(recipe, decision, space):
    """A conjunction must require an offered tool and an enabled tool choice."""
    rules = decision.get("rules")
    check(isinstance(rules, dict), "expected a first-tool decision rule mapping")
    check(
        rules.get("on_unknown") == "no_match",
        "expected the first-tool decision to decline unknown inputs",
    )
    signals = recipe.get("signals")
    check(isinstance(signals, dict), "first-tool recipe requires conversation signals")
    conversation = signals.get("conversation")
    tools_name = space["tools_signal"]
    disabled_name = space["disabled_signal"]
    assistant_name = space.get("assistant_signal")
    tools = named(conversation, tools_name, "conversation signal")
    check(
        _counted(tools, {"type": "tool_definition"}, at_least_one=True),
        f"{tools_name}: incompatible first-tool signal",
    )
    disabled = named(conversation, disabled_name, "conversation signal")
    check(
        {k: v for k, v in disabled.items() if k != "description"}
        == {
            "name": disabled_name,
            "feature": {"type": "exists", "source": {"type": "tool_choice_none"}},
        },
        f"{disabled_name}: incompatible tool-choice guard",
    )
    if assistant_name is not None:
        assistant = named(conversation, assistant_name, "conversation signal")
        check(
            _counted(
                assistant,
                {"type": "message", "role": "assistant"},
                at_least_one=True,
            ),
            f"{assistant_name}: incompatible assistant-message guard",
        )
    for positives, negatives in guard_leaves(rules):
        if (
            positives.count(tools_name) == 1
            and negatives.count(disabled_name) == 1
            and (assistant_name is None or negatives.count(assistant_name) == 1)
        ):
            return
    raise ValueError(
        "expected one conjunction that requires tools offered and tool choice enabled"
        + ("" if assistant_name is None else " with no visible assistant message")
    )
