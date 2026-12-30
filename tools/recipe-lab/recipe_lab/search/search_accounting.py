"""Prospectively enroll the trial slots of a bounded search and bind proposer usage."""

import secrets
from contextlib import ExitStack
from pathlib import Path

from recipe_lab.core import durable
from recipe_lab.core.loop_evidence import check, component, digest
from recipe_lab.evidence import recovery, transport_review
from recipe_lab.evidence.schedule import canonical, parse
from recipe_lab.search import baselines, objectives, portfolio, search_protocol


def io():
    from recipe_lab import loop  # noqa: PLC0415

    return loop


def add_arguments(subs):
    parser = subs.add_parser(
        "search-enroll", help="reserve ordered trial slots before starting the search"
    )
    search_protocol.add_arguments(parser)
    parser.add_argument("--allocation", type=Path, required=True)


def enrollment_root(ledger):
    return ledger.path.parent / "search-enrollments"


def _initial_assessment(ledger, enrollment, report):
    refs = report["target_development"]["tasks_by_instruction"].values()
    measurements = {r["task"]: r["measurement"] for r in refs}
    check(len(measurements) == len(refs), "ambiguous initial development task names")
    return baselines.initial_assessment(
        ledger, enrollment, measurements, enrollment["development_controls"]
    )


def _cohort_assessment(ledger, enrollment, stage):
    initial = enrollment.get("initial_assessment")
    if not initial or (
        stage["repeats"] == initial["repeats"]
        and stage["controls_sha256"] == initial["controls_sha256"]
    ):
        return {}
    return {
        "initial_assessment": baselines.initial_assessment(
            ledger,
            enrollment,
            initial["task_measurements"],
            stage["controls_sha256"],
            stage["repeats"],
        )
    }


def _preflight_hash(report, pinned=None):
    """A short-lived v1 writer included the absent tree as an explicit null."""
    value = digest(canonical(report).encode())
    if pinned and pinned != value and "tree_sha256" not in report["comparison"]:
        previous = dict(report, comparison=dict(report["comparison"], tree_sha256=None))
        if digest(canonical(previous).encode()) == pinned:
            return pinned
    return value


def enroll(ledger, args):
    from recipe_lab.search import stages  # noqa: PLC0415

    exploration = []
    report = search_protocol.preflight(ledger, args, exploration=exploration)
    meta = report["comparison"]
    check(
        report["status"] == "target_actions_distinguished"
        and (
            report.get("stage_transitions")
            or meta["target_selection_headroom"] == "non_exhaustive"
        )
        and meta["candidate_trials_per_method"],
        "a ready, non-exhaustive development preflight is required",
    )
    spec = parse(args.allocation.read_bytes())
    check(
        isinstance(spec, dict)
        and set(spec) == {"schema", "study", "protocol_sha256", "methods"}
        and spec["schema"] == "recipe-lab-search-allocation-v1"
        and spec["study"] == report["study"]
        and spec["protocol_sha256"] == report["protocol_sha256"],
        "allocation differs from search protocol",
    )
    methods = spec["methods"]
    declared = meta.get("methods", search_protocol.METHODS)
    check(
        isinstance(methods, dict) and set(methods) == set(declared),
        "allocate every declared search method",
    )
    slots = []
    for ids in methods.values():
        check(
            isinstance(ids, list)
            and len(ids) == meta["candidate_trials_per_method"]
            and all(component(i) for i in ids),
            "allocate an ordered name for every trial slot",
        )
        slots.extend(ids)
    check(len(set(slots)) == len(slots), "trial slot names must be unique")
    configs = {
        a.get("class_id", a.get("upper")): a["config_sha256"]
        for a in report["target_development"]["actions"]
    }
    identity = {
        "schema": "recipe-lab-search-enrollment-v1",
        **(
            {
                "baselines": report["baselines"],
                **({"ranking": report["ranking"]} if "ranking" in report else {}),
                **({"recovery": report["recovery"]} if "recovery" in report else {}),
                **({"promotion": report["promotion"]} if "promotion" in report else {}),
                **({"stability": report["stability"]} if "stability" in report else {}),
                **(
                    {"parent_selection": report["parent_selection"]}
                    if "parent_selection" in report
                    else {}
                ),
                **(
                    {"max_concurrency": report["max_concurrency"]}
                    if "max_concurrency" in report
                    else {}
                ),
                **(
                    {"protected_tasks": report["protected_tasks"]}
                    if "protected_tasks" in report
                    else {}
                ),
                "initial_parent_sha256": ledger.measure(report["based_on"])[
                    "config_sha256"
                ],
            }
            if "baselines" in report
            else {}
        ),
        "study": component(spec["study"]),
        "protocol_sha256": spec["protocol_sha256"],
        "preflight_sha256": digest(canonical(report).encode()),
        "split_plans": meta["split_plans"],
        "space_sha256": report["space_sha256"],
        "budget": meta["shared_budget_per_method"],
        "methods": methods,
        "eligible_candidates": [
            configs[u] for u in meta["shared_class_representatives"]
        ],
        "random_candidates": [configs[u] for u in meta["random_class_order"]],
    }
    aliases = report["target_development"].get("priority_aliases")
    if aliases and not report.get("stage_transitions"):
        identity["priority_aliases"] = aliases
    if "baselines" in report or "tree_guided" in methods:
        identity["development_controls"] = {
            ref["task"]: digest(
                canonical(
                    ledger.measure(ref["measurement"])["cases"][ref["task"]]["controls"]
                ).encode()
            )
            for ref in report["target_development"]["tasks_by_instruction"].values()
        }
    if report.get("stage_transitions"):
        identity["stage_transitions"] = stages.enrollment_fields(ledger, report)
    elif "tree_guided" in methods:
        from recipe_lab.search import fixed_root  # noqa: PLC0415

        identity["fixed_tree"] = fixed_root.pin(ledger, report, args.protocol)
    root = enrollment_root(ledger)
    root.mkdir(parents=True, exist_ok=True)
    api = io()
    # A native schedule takes its own writer lock before checking the registry.
    # Acquire in the same order so an ordinary schedule that saw no enrollment
    # either finishes creating its state first, or observes the reserved slot.
    with ExitStack() as locks:
        for trial in sorted(slots):
            schedule_folder = ledger.path.parent / "schedules" / trial
            schedule_folder.mkdir(parents=True, exist_ok=True)
            locks.enter_context(api.writer_lock(schedule_folder / "writer.lock"))
        locks.enter_context(api.writer_lock(root / "registry.lock"))
        folder = root / identity["study"]
        path = folder / "enrollment.json"
        if path.exists():
            existing = parse(path.read_bytes())
            identity["preflight_sha256"] = _preflight_hash(
                report, existing["preflight_sha256"]
            )
            check(
                {
                    k: v
                    for k, v in existing.items()
                    if k
                    not in {
                        "enrollment",
                        "stage_selection",
                        "initial_assessment",
                        "exploration_history",
                        "portfolio_revision",
                        "cohort_evaluation",
                        "parent_evaluation",
                    }
                }
                == identity,
                "search already enrolled",
            )
            return existing
        for other in root.glob("*/enrollment.json"):
            allocated = parse(other.read_bytes())["methods"]
            check(
                not any(set(slots).intersection(v) for v in allocated.values()),
                "trial slot already belongs to another study",
            )
        check(
            not any(
                (ledger.path.parent / "schedules" / i / "state.json").exists()
                for i in slots
            ),
            "trial already started before search enrollment",
        )
        folder.mkdir(exist_ok=True)
        result = dict(identity, enrollment=secrets.token_hex(32))
        if portfolio.enabled(result):
            # Existing schedules must reproduce their original advancement rules.
            result["portfolio_revision"] = portfolio.REVISION
        if exploration:
            # Paths are pinned at registration. Keep the existing preflight
            # digest and score-only enrollments reproducible.
            result["exploration_history"] = exploration
        # Pin selection semantics at first enrollment so old closed trials can replay.
        if "baselines" in identity:
            result["cohort_evaluation"] = True
            result["parent_evaluation"] = report.get(
                "parent_evaluation", "reuse_verified"
            )
        if "stage_transitions" in identity and "baselines" in identity:
            result["stage_selection"] = "declared_baselines"
        if "stage_selection" in result or "ranking" in result:
            result["initial_assessment"] = _initial_assessment(ledger, result, report)
        api.publish_config(path, canonical(result) + "\n")
        return result


def load_enrollment(ledger, report):
    path = enrollment_root(ledger) / component(report["study"]) / "enrollment.json"
    check(path.is_file(), "search must be enrolled before its trials")
    enrollment = parse(path.read_bytes())
    check(
        enrollment["preflight_sha256"]
        == _preflight_hash(report, enrollment["preflight_sha256"]),
        "enrolled search preflight changed",
    )
    if enrollment.get("cohort_evaluation"):
        check(
            enrollment["baselines"] == report["baselines"]
            and enrollment.get("ranking") == report.get("ranking")
            and enrollment.get("promotion") == report.get("promotion")
            and enrollment.get("recovery") == report.get("recovery")
            and enrollment.get("stability") == report.get("stability")
            and enrollment.get("parent_selection") == report.get("parent_selection")
            and enrollment.get("max_concurrency") == report.get("max_concurrency")
            and enrollment.get("parent_evaluation")
            in (None, report.get("parent_evaluation", "reuse_verified"))
            and enrollment.get("protected_tasks", [])
            == report.get("protected_tasks", []),
            "enrolled baseline objective or protected tasks changed",
        )
    if "initial_assessment" in enrollment:
        check(
            enrollment["initial_assessment"]
            == _initial_assessment(ledger, enrollment, report),
            "starting policy assessment changed",
        )
        cohort = path.with_name("stage.json")
        if cohort.exists():
            stage = parse(cohort.read_bytes())
            check(
                stage.get("initial_assessment")
                == _cohort_assessment(ledger, enrollment, stage).get(
                    "initial_assessment"
                ),
                "starting policy trial-cohort assessment changed",
            )
    return enrollment


def lookup_trial(root, study):
    for path in root.glob("*/enrollment.json"):
        enrollment = parse(path.read_bytes())
        for method, slots in enrollment["methods"].items():
            if study in slots:
                return path.parent, enrollment, method, slots
    return None


def bind_cohort(ledger, card):
    """Only a registered trial may change the legacy two-task scheduling contract."""
    check("_cohort" not in card, "cohort is derived from enrollment")
    match = lookup_trial(enrollment_root(ledger), card["study"])
    if not match or not match[1].get("cohort_evaluation"):
        return card
    enrollment = match[1]
    anchors = (card["guard_task"], card["target_task"])
    tasks = set(enrollment["development_controls"])
    check(
        anchors[0] != anchors[1] and set(anchors) <= tasks,
        "invalid development anchors",
    )
    reference = None
    width = enrollment.get("max_concurrency", 1)
    check(
        type(width) is int
        and width > 0
        and (width == 1 or enrollment.get("parent_evaluation") == "reuse_verified"),
        "invalid enrolled max_concurrency or parent evaluation",
    )
    if enrollment.get("parent_evaluation") == "reuse_verified":
        check(
            type(card["repeats"]) is int and card["repeats"] == 1,
            "multiple repeats require parent_evaluation=fresh_paired",
        )
        parent = ledger.measure(card["based_on"])
        check(
            enrollment.get("stage_transitions")
            or parent["config_sha256"] == enrollment["initial_parent_sha256"],
            "fixed-root trial uses a different parent",
        )
        reference = baselines.parent_reference(
            parent, enrollment["development_controls"]
        )
        if "max_concurrency" in enrollment:
            search_protocol.check_concurrency(parent, width)
    return dict(
        card,
        _cohort={
            "tasks": [*anchors, *sorted(tasks.difference(anchors))],
            "reference": reference,
            "max_concurrency": width,
            "protected": enrollment.get("protected_tasks", []),
            "staged": "stage_transitions" in enrollment,
            "strict_parents": [
                item["policy_sha256"]
                for item in enrollment["baselines"].values()
                if "promotion" not in enrollment
                and item["source"]["kind"] not in ("direct_model", "provider_endpoint")
                and any(
                    rule["metric"] == "lost_passes" and not rule["tolerance"]
                    for rule in item["objective"]["guards"]
                )
            ],
        },
    )


def scoped_budget(card, registration):
    if registration is None:
        return card
    return dict(
        card,
        **(
            {"_recovery": registration["recovery"]}
            if "recovery" in registration
            else {}
        ),
        budget_episodes=min(
            card["budget_episodes"], registration["remaining_method_episodes"]
        ),
    )


def historical_card(ledger, card, card_hash):
    """Reconstruct the same trial budget for replay, summaries and subsequent polls."""
    match = lookup_trial(enrollment_root(ledger), card["study"])
    if match:
        folder, enrollment, _, _ = match
        path = folder / (card["study"] + ".started.json")
        if path.is_file():
            registration = parse(path.read_bytes())
            check(
                registration["card_sha256"] == card_hash
                and registration["enrollment"] == enrollment["enrollment"],
                "registered trial card changed",
            )
            return scoped_budget(card, registration)
    return card


def before_trial(
    ledger,
    study,
    card_hash,
    candidate_hash,
    *,
    stage=None,
    binding=None,
    signature=None,
    card=None,
    card_path=None,
):
    from recipe_lab.search import stages  # noqa: PLC0415

    root = enrollment_root(ledger)
    if not root.is_dir():
        check(binding is None, "stage trial requires a reserved search slot")
        return None
    api = io()
    with api.writer_lock(root / "registry.lock"):
        match = lookup_trial(root, study)
        if not match:
            check(binding is None, "stage trial requires a reserved search slot")
            return None
        folder, enrollment, method, slots = match
        registered = folder / (study + ".started.json")
        prior = parse(registered.read_bytes()) if registered.exists() else None
        adaptive = "stage_transitions" in enrollment
        events = []
        if adaptive:
            selected, events, class_id, mode = stages.validate_trial(
                folder, enrollment, stage, binding, prior
            )
            if prior is None and signature is not None:
                stages.check_signature_scope(selected, signature)
            check(
                selected["candidates"].get(class_id) == candidate_hash,
                "candidate outside frozen stage or different edit",
            )
            check(
                prior
                or (
                    mode == "MEASURE"
                    and (binding[3].get("measurement") or {}).get("confirmation_of")
                )
                or not any(
                    e["parent"]["config_sha256"] == candidate_hash for e in events
                ),
                "candidate revisits a stage parent",
            )
            stage = stages.trial_cohort(stage)
        else:
            check(binding is None, "stage binding not allowed in fixed-root enrollment")
            if "fixed_tree" in enrollment:
                fixed = enrollment["fixed_tree"]
                check(
                    stage
                    and stage["parent_measurement"] == fixed["parent"]
                    and stage["controls_sha256"] == enrollment["development_controls"],
                    "fixed-root trial must use the enrolled parent and full task allocation with matching controls",
                )
            if method == "tree_guided":
                from recipe_lab.search import fixed_root  # noqa: PLC0415

                fixed_root.verify(
                    ledger, folder, enrollment, card, candidate_hash, study
                )
        if stage is not None:
            stage_path = folder / "stage.json"
            if stage_path.exists():
                locked = parse(stage_path.read_bytes())
                check(
                    {k: v for k, v in locked.items() if k != "initial_assessment"}
                    == stage,
                    "trial stage differs from the enrolled study",
                )
        identity = {
            "card_sha256": card_hash,
            "enrollment": enrollment["enrollment"],
            "candidate_sha256": candidate_hash,
        }
        if adaptive:
            identity["stage_sha256"] = selected["stage_sha256"]
            if enrollment.get("promotion", {}).get("require_stable"):
                source = (binding[3].get("measurement") or {}).get("confirmation_of")
                if source:
                    identity["confirmation_of"] = source
        position = slots.index(study)
        usage_path = folder / (method + "-usage.json")
        if position:
            check(
                usage_path.is_file(),
                "proposer usage manifest required before a later trial",
            )
        if usage_path.is_file():
            tokens, _ = proposal_usage_by_trial(
                folder,
                {"file": usage_path.name, "sha256": digest(usage_path.read_bytes())},
                set(),
                enrollment,
                method,
                registry=folder,
                record=True,
            )
            check(
                tokens <= enrollment["budget"]["proposal_model_tokens"],
                "proposer budget already exceeded before this trial",
            )
        if prior is not None:
            check(
                all(prior.get(key) == value for key, value in identity.items()),
                "registered trial card changed",
            )
            return prior
        check(
            not (
                ledger.path.parent
                / "search-studies"
                / enrollment["study"]
                / "freeze.json"
            ).exists(),
            "search selections are already frozen",
        )
        remaining = enrollment["budget"]["episodes"] - stages.prefix_cost(events)
        reserve = enrollment.get("recovery", {}).get("extra_episodes", 0)
        aliases = enrollment.get("priority_aliases", {})
        behavior = aliases.get(candidate_hash, candidate_hash)
        for earlier in slots[:position]:
            closed = folder / (earlier + ".closed.json")
            check(
                closed.is_file(),
                "previous trial slot is still open",
            )
            past = parse(closed.read_bytes())
            check(
                aliases.get(past["candidate_sha256"], past["candidate_sha256"])
                != behavior
                or (
                    not adaptive
                    and method == "tree_guided"
                    and card["mode"] == "MEASURE"
                )
                or (
                    adaptive
                    and (
                        past["stage_sha256"] != selected["stage_sha256"]
                        or mode == "MEASURE"
                    )
                ),
                "candidate already used by this method",
            )
            remaining -= past["spent_episodes"] - past.get("recovery_episodes", 0)
            reserve -= past.get("recovery_episodes", 0)
        check(remaining >= 0, "previous trials exceeded the enrolled episode budget")
        if adaptive or enrollment.get("cohort_evaluation"):
            controls = stage["controls_sha256"]
            required = stages.minimum_trial_episodes(
                stage["repeats"], len(controls), enrollment=enrollment
            )
            check(
                min(remaining, stage["episode_cap"]) >= required,
                f"trial needs at least {required} episodes for its paired repeats",
            )
        if enrollment.get("cohort_evaluation"):
            parent_sha = (
                selected["parent"]["config_sha256"]
                if adaptive
                else stage["parent_config_sha256"]
            )
            check(
                controls == enrollment["development_controls"],
                "trial must cover all enrolled development tasks and controls",
            )
            for ref in enrollment["baselines"].values():
                if baselines.uses_trial_parent(ref, parent_sha):
                    continue
                check(
                    stage["repeats"] == 1,
                    "fixed development measurements cover only one repeat",
                )
                check(
                    controls.items()
                    <= transport_review.comparison_controls(ref).items(),
                    "fixed baseline lacks comparable development tasks",
                )
        if adaptive:
            decision = stages.decide(ledger, folder, enrollment, events)
            check(
                decision.get("receipt") == binding[3]
                and decision.get("search_stage_sha256") == binding[0],
                "card must dispatch the active stage allocator receipt",
            )
        check(
            adaptive or behavior in enrollment["eligible_candidates"],
            "candidate outside enrolled search space",
        )
        if method == "random":
            check(
                candidate_hash == enrollment["random_candidates"][position],
                "trial differs from frozen random order",
            )
        receipt = dict(identity, remaining_method_episodes=remaining)
        if "recovery" in enrollment:
            check(reserve >= 0, "recovery budget exceeded")
            receipt["recovery"] = dict(enrollment["recovery"], extra_episodes=reserve)
        if adaptive:
            receipt["card_path"] = str(binding[4].resolve())
        elif method == "tree_guided":
            receipt["card_path"] = str(card_path.resolve())
        if stage is not None and not stage_path.exists():
            stage = {**stage, **_cohort_assessment(ledger, enrollment, stage)}
            api.publish_config(stage_path, canonical(stage) + "\n")
        api.publish_config(registered, canonical(receipt) + "\n")
        return receipt


def protected_losses(enrollment, paired):
    """A drained parallel window can have multiple losses and no full sample."""
    return sorted(
        task
        for task in enrollment.get("protected_tasks", ())
        if paired.get(task, {}).get("paired_regressions")
    )


def after_trial(
    ledger,
    study,
    card_hash,
    status,
    spent,
    *,
    history=(),
    baseline_acceptance=None,
    feedback=None,
    sample=None,
    promotion=None,
    recovery_cost=None,
    paired=None,
):
    root = enrollment_root(ledger)
    if status == "run" or not root.is_dir():
        return
    check(status in ("advance", "drop", "revise", "defer"), "unknown trial outcome")
    api = io()
    with api.writer_lock(root / "registry.lock"):
        match = lookup_trial(root, study)
        if match:
            folder, enrollment, _, _ = match
            start = parse((folder / (study + ".started.json")).read_bytes())
            check(
                start["card_sha256"] == card_hash
                and start["enrollment"] == enrollment["enrollment"]
                and 0
                <= spent - (recovery_cost or {}).get("recovery_episodes", 0)
                <= start["remaining_method_episodes"],
                "trial started outside search enrollment",
            )
            closed = folder / (study + ".closed.json")
            receipt = dict(start, status=status, spent_episodes=spent)
            if "recovery" in enrollment:
                check(
                    recovery_cost
                    and recovery_cost["physical_episodes"] == spent
                    and recovery_cost["recovery_episodes"]
                    <= start["recovery"]["extra_episodes"],
                    "recovery cost exceeds enrollment",
                )
                receipt.update(
                    recovery_cost=recovery_cost,
                    recovery_episodes=recovery_cost["recovery_episodes"],
                )
            losses = protected_losses(enrollment, paired or {})
            if losses:
                receipt["protected_loss"] = losses[0]
                if len(losses) > 1:
                    receipt["protected_losses"] = losses
            if sample is not None:
                receipt["sample"] = sample
            if "promotion" in enrollment and promotion is not None:
                receipt["promotion_acceptance"] = promotion["status"]
                if "intervention" in promotion:
                    receipt["intervention"] = promotion["intervention"]
            ranked = True
            if (
                enrollment.get("cohort_evaluation")
                or enrollment.get("stage_selection") == "declared_baselines"
            ):
                check(
                    baseline_acceptance in ("met", "not_met", "insufficient_evidence"),
                    "missing development baseline assessment",
                )
                receipt["baseline_acceptance"] = baseline_acceptance
                ranked = baseline_acceptance == "met"
            if (
                ("stage_sha256" in start or "ranking" in enrollment)
                and status == "advance"
                and ranked
                and not (recovery_cost or {}).get("segmented")
            ):
                cases = [a for a in history if a["valid"] and a["role"] == "candidate"]
                check(cases, "advancing stage trial lacks paired candidate evidence")
                timed = (
                    [
                        a
                        for a in history
                        if a["role"] == "candidate"
                        and "interruption" not in a.get("evidence", {})
                    ]
                    if "baseline_acceptance" in receipt
                    else cases
                )
                receipt["rank"] = objectives.rank(
                    timed,
                    feedback if enrollment.get("cohort_evaluation") else None,
                    enrollment.get("ranking"),
                )
            if closed.exists():
                check(parse(closed.read_bytes()) == receipt, "closed trial changed")
            else:
                api.publish_config(closed, canonical(receipt) + "\n")


def check_trial_slots(ledger, enrollment, method, listed_study_ids):
    """Also check native schedule nonces. The search journal alone cannot bind older episodes."""
    slots = enrollment["methods"][method]
    check(
        listed_study_ids == slots[: len(listed_study_ids)],
        "trial list differs from allocated method order",
    )
    folder = enrollment_root(ledger) / enrollment["study"]
    states = []
    for i, study in enumerate(slots):
        state_path = ledger.path.parent / "schedules" / study / "state.json"
        started = folder / (study + ".started.json")
        closed = folder / (study + ".closed.json")
        if i >= len(listed_study_ids):
            check(
                not (started.exists() or state_path.exists() or closed.exists()),
                "started search trial omitted",
            )
            states.append({"study": study, "status": "unused_slot"})
            continue
        check(closed.is_file() and state_path.is_file(), "listed trial is not closed")
        receipt, state = parse(closed.read_bytes()), parse(state_path.read_bytes())
        recovery.verify_grades(ledger, receipt["candidate_sha256"], state)
        check(
            receipt["enrollment"]
            == state.get("search_enrollment")
            == enrollment["enrollment"]
            and receipt["card_sha256"] == state["card_sha256"],
            "trial state is not bound to search enrollment",
        )
        check(
            receipt["spent_episodes"]
            == len(state["attempts"])
            + sum(len(old["attempts"]) for old in state.get("abandoned", [])),
            "closed trial episode count changed",
        )
        states.append(
            {
                "study": study,
                "status": receipt["status"],
                "episodes": receipt["spent_episodes"],
                "card_sha256": state["card_sha256"],
            }
        )
    return states


def proposal_usage_by_trial(
    folder, usage_ref, used, enrollment, method, *, registry=None, record=False
):
    def read(ref):
        check(
            isinstance(ref, dict) and set(ref) == {"file", "sha256"},
            "pin the proposal usage file",
        )
        return parse(search_protocol.pinned_file(folder, ref["file"], ref["sha256"]))

    usage = read(usage_ref)
    check(
        isinstance(usage, dict)
        and set(usage) == {"schema", "enrollment", "method", "calls"}
        and usage["schema"] == "recipe-lab-search-usage-v1"
        and usage["enrollment"] == enrollment["enrollment"]
        and usage["method"] == method
        and isinstance(usage["calls"], list),
        "wrong method usage manifest",
    )
    tokens = 0
    by_trial = {}
    calls = {}
    for ref in usage["calls"]:
        call = read(ref)
        check(
            call["schema"] == "recipe-lab-proposal-call-v1"
            and call["enrollment"] == enrollment["enrollment"]
            and call["method"] == method
            and call["trial_study"] in enrollment["methods"][method],
            "proposal call belongs to another enrollment or trial slot",
        )
        response = call["response"]
        key = response["id"]
        check(
            isinstance(key, str) and key.strip() and ("provider-call", key) not in used,
            "missing or reused provider response ID",
        )
        counts = response["usage"]
        check(
            all(
                type(counts[k]) is int and counts[k] >= 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            and counts["prompt_tokens"] + counts["completion_tokens"]
            == counts["total_tokens"],
            "provider token counts missing or inconsistent",
        )
        calls[key] = ref["sha256"]
        used.add(("provider-call", key))
        tokens += counts["total_tokens"]
        study = call["trial_study"]
        by_trial[study] = by_trial.get(study, 0) + counts["total_tokens"]
    if registry is not None:
        journal = registry / (method + "-observed-calls.json")
        previous = parse(journal.read_bytes()) if journal.exists() else {}
        check(
            previous.items() <= calls.items(),
            "missing or changed observed proposal call",
        )
        if record and calls != previous:
            durable.publish(journal, canonical(calls).encode(), replace=True)
        live = registry / (method + "-usage.json")
        if not record and live.is_file():
            live_ref = {"file": live.name, "sha256": digest(live.read_bytes())}
            proposal_usage_by_trial(registry, live_ref, set(), enrollment, method)
            observed = parse(
                search_protocol.pinned_file(registry, live.name, live_ref["sha256"])
            )
            check(
                {c["sha256"] for c in observed["calls"]} <= set(calls.values()),
                "missing or changed enrolled proposal call",
            )
    return tokens, by_trial


def proposal_usage(folder, usage_ref, used, enrollment, method):
    return proposal_usage_by_trial(folder, usage_ref, used, enrollment, method)[0]
