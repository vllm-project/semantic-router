"""Freeze three development selections and evaluate one independent, audited matrix."""

import math
import secrets
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

from recipe_lab.core.loop_evidence import (
    check,
    component,
    digest,
    require_isolated,
    sha,
    submission_receipt,
)
from recipe_lab.evidence import decision_summary, execution_usage, recovery
from recipe_lab.evidence.schedule import canonical, episode_ids, parse
from recipe_lab.planning.headroom import paired, read_matrix, summarize
from recipe_lab.search import (
    allocator,
    baselines,
    objectives,
    search_accounting,
    search_protocol,
)
from recipe_lab.search import stages as search_stages

METHODS = search_protocol.METHODS
CONTROLS = ["baseline", "direct_strong"]


def add_arguments(subs):
    freeze = subs.add_parser(
        "search-freeze",
        help="freeze three development selections before independent grading",
    )
    search_protocol.add_arguments(freeze)
    freeze.add_argument("--selections", required=True, type=Path)
    evaluate = subs.add_parser(
        "improver-eval",
        help="score a frozen three-method study from audited holdout receipts",
    )
    evaluate.add_argument("--study", required=True)
    evaluate.add_argument("--manifest", required=True, type=Path)


def pinned_path(folder, ref):
    check(
        isinstance(ref, dict) and set(ref) == {"file", "sha256"},
        "expected pinned sibling file",
    )
    raw = search_protocol.pinned_file(folder, ref["file"], ref["sha256"])
    return folder / ref["file"], raw


def read_method(ledger, folder, method, spec, preflight, parent, used, enrollment):
    check(
        set(spec) == {"policy_sha256", "trial_cards", "usage"},
        "invalid method selection",
    )
    policy = sha(spec["policy_sha256"])
    cards = spec["trial_cards"]
    meta = preflight["comparison"]
    check(
        isinstance(cards, list) and len(cards) <= meta["candidate_trials_per_method"],
        "trial ceiling exceeded",
    )
    target = preflight["target_development"]
    eligible = {
        a.get("class_id", a.get("upper")): a["config_sha256"] for a in target["actions"]
    }
    aliases = target.get("priority_aliases", {})
    common = meta["shared_class_representatives"]
    configs = {eligible[u] for u in common}
    allocation = {
        r["task"]: ledger.measure(r["measurement"])["cases"][r["task"]]["controls"]
        for r in target["tasks_by_instruction"].values()
    }
    check(
        len(allocation) == len(target["tasks_by_instruction"]),
        "ambiguous development task names",
    )
    allowed_selection = {parent["config_sha256"]}
    trials, evidence = [], []
    spend, invalid, valid_seconds, invalid_seconds = 0, 0, 0.0, 0.0
    recovery_spend = 0
    slots = enrollment["methods"][method]
    stage_folder = search_accounting.enrollment_root(ledger) / enrollment["study"]
    adaptive = "stage_transitions" in enrollment
    stage_history = (
        {e["stage_sha256"]: e for e in search_stages.history(stage_folder, enrollment)}
        if adaptive
        else {}
    )
    budget = meta["shared_budget_per_method"]
    tokens, usage_by_trial = search_accounting.proposal_usage_by_trial(
        folder, spec["usage"], used, enrollment, method, registry=stage_folder
    )
    for slot, ref in enumerate(cards):
        check(
            sum(usage_by_trial.get(study, 0) for study in slots[: slot + 1])
            <= budget["proposal_model_tokens"],
            "proposal budget already exceeded before this trial",
        )
        path, card_bytes = pinned_path(folder, ref)
        outcome = decision_summary.summarize(ledger, path)
        parent_sha = parent["config_sha256"]
        if adaptive or "ranking" in enrollment or "protected_tasks" in enrollment:
            registered = parse(
                (
                    stage_folder / (component(outcome["study"]) + ".closed.json")
                ).read_bytes()
            )
        if "ranking" in enrollment:
            attempts = [
                attempt
                for item in outcome["by_task"].values()
                for attempt in item["attempts"]
                if attempt["role"] == "candidate"
                and not attempt.get("infrastructure_interruption")
            ]
            expected = (
                objectives.rank(
                    attempts, outcome["baseline_feedback"], enrollment["ranking"]
                )
                if outcome["decision"] == "advance"
                and outcome["baseline_acceptance"] == "met"
                and not outcome.get("recovery", {}).get("segmented")
                else None
            )
            check(
                outcome["ranking"] == enrollment["ranking"]
                and outcome["card_sha256"] == registered["card_sha256"]
                and registered["candidate_sha256"] == outcome["candidate_sha256"]
                and registered.get("sample") == outcome.get("sample")
                and registered.get("rank") == expected,
                "closed ranking differs from replayed development evidence",
            )
        if "recovery" in enrollment:
            detail = outcome["recovery"]
            check(
                registered["recovery_cost"] == detail
                and registered["recovery_episodes"] == detail["recovery_episodes"]
                and registered["spent_episodes"] == detail["physical_episodes"],
                "closed recovery differs from replayed evidence",
            )
            for value in detail["superseded_ids"]:
                check(sha(value) not in used, "superseded execution reused")
                used.add(value)
        if adaptive:
            stage = stage_history[registered["stage_sha256"]]
            parent_sha = stage["parent"]["config_sha256"]
            check(
                registered["card_sha256"] == outcome["card_sha256"]
                and outcome["parent"] == stage["parent"]["measurement"]
                and stage["candidates"].get(outcome["tree_node"]["class_id"])
                == outcome["candidate_sha256"],
                "trial differs from its frozen stage",
            )
        check(
            outcome["complete"]
            and outcome["card_sha256"] == digest(card_bytes)
            and outcome["parent_config_sha256"] == parent_sha,
            "unclosed or different-parent development trial",
        )
        check(
            outcome["task_controls_sha256"].keys() == allocation.keys(),
            "trial must cover the full development allocation",
        )
        if "protected_tasks" in enrollment:
            losses = search_accounting.protected_losses(
                enrollment,
                {
                    task: row.get("paired", {})
                    for task, row in outcome["by_task"].items()
                },
            )
            check(
                registered.get("protected_loss") == (losses[0] if losses else None)
                and registered.get("protected_losses")
                == (losses if len(losses) > 1 else None),
                "protected regression differs from replay",
            )
        for task, control_sha in outcome["task_controls_sha256"].items():
            check(
                task in allocation
                and control_sha == digest(canonical(allocation[task]).encode()),
                "trial differs from frozen target task or development controls",
            )
        candidate = outcome["candidate_sha256"]
        card = parse(card_bytes)
        if method == "tree_guided" and not adaptive:
            from recipe_lab.search import fixed_root  # noqa: PLC0415

            fixed_root.verify(
                ledger, stage_folder, enrollment, card, candidate, slots[slot]
            )
            check(
                enrollment["fixed_tree"]["sha256"] == meta["tree_sha256"]
                and card["based_on"] == preflight["based_on"],
                "enrolled tree or parent changed",
            )
        behavior = aliases.get(candidate, candidate)
        check(
            adaptive
            or (
                behavior in configs
                and (
                    all(aliases.get(t, t) != behavior for t in trials)
                    or (method == "tree_guided" and card.get("mode") == "MEASURE")
                )
            ),
            "trial outside shared representatives or repeated",
        )
        check(outcome["state_sha256"] not in used, "trial state reused across methods")
        used.add(sha(outcome["state_sha256"]))
        if method == "random":
            check(
                candidate == eligible[meta["random_class_order"][slot]],
                "trial differs from frozen random order",
            )
        for task, group in outcome["by_task"].items():
            for attempt in group["attempts"]:
                key = sha(attempt["episode_sha256"])
                check(
                    key not in used, "development episode reused across search trials"
                )
                used.add(key)
                if attempt["valid"]:
                    row = ledger.measure(attempt["measurement"])
                    check(
                        row["cases"][task]["controls"] == allocation.get(task),
                        "development trial controls differ",
                    )
            # Also bind planned tasks when all their attempts were invalid or a trial stopped early.
            check(task in allocation, "unallocated trial task")
        costs = outcome["cost"]
        spend += costs["spent_episodes"]
        recovery_spend += outcome.get("recovery", {}).get("recovery_episodes", 0)
        invalid += costs["invalid_attempts"]
        valid_seconds += costs["valid_agent_seconds"]
        invalid_seconds += costs["invalid_attempt_wall_seconds"]
        if enrollment.get("cohort_evaluation"):
            check(
                outcome["task_controls_sha256"] == enrollment["development_controls"],
                "trial task cohort differs from enrollment",
            )
        if outcome["decision"] == "advance" and (
            adaptive
            or not enrollment.get("cohort_evaluation")
            or outcome["baseline_acceptance"] == "met"
        ):
            allowed_selection.add(candidate)
        trials.append(candidate)
        evidence.append(
            {
                "study": outcome["study"],
                "decision": outcome["decision"],
                **({"within_noise": True} if outcome.get("within_noise") else {}),
                "card_sha256": outcome["card_sha256"],
                "state_sha256": sha(outcome["state_sha256"]),
                "guard": outcome["guard_task"],
                "target": outcome["target_task"],
                "repeats": card["repeats"],
                "episode_ceiling": card["budget_episodes"],
                "parent_config_sha256": parent_sha,
                **({"stage_sha256": registered["stage_sha256"]} if adaptive else {}),
                "controls_sha256": outcome["task_controls_sha256"],
            }
        )
    check(policy in allowed_selection, "selection lacks an advancing development trial")
    if not adaptive and "ranking" in enrollment:
        best = search_stages.fixed_best(stage_folder, enrollment, method)
        check(policy == best["config_sha256"], "freeze the highest-ranked policy")
    slots = search_accounting.check_trial_slots(
        ledger, enrollment, method, [t["study"] for t in evidence]
    )
    stage_summary = (
        search_stages.freeze_method(stage_folder, enrollment, policy)
        if adaptive
        else {}
    )
    spend += stage_summary.get("prefix_episodes", 0)
    check(
        spend - recovery_spend <= budget["episodes"]
        and recovery_spend <= enrollment.get("recovery", {}).get("extra_episodes", 0)
        and tokens <= budget["proposal_model_tokens"],
        "method exceeds its budget",
    )
    return {
        "policy_sha256": policy,
        "tried": trials,
        "trial_evidence": evidence,
        "slots": slots,
        "dev_episodes": spend,
        **({"recovery_episodes": recovery_spend} if "recovery" in enrollment else {}),
        "invalid_dev_episodes": invalid,
        "valid_agent_seconds": valid_seconds,
        "invalid_attempt_wall_seconds": invalid_seconds,
        "reported_proposal_tokens": tokens,
        **({"stage_history": stage_summary} if adaptive else {}),
    }


def direct_strong_evidence(ledger, fingerprint, parent):
    from recipe_lab.loop import baseline_config, verify  # noqa: PLC0415

    check(
        fingerprint != parent["config_sha256"],
        "direct control differs from the routed baseline",
    )
    rows = [
        row
        for row in ledger.rows()
        if row.get("kind") == "measurement"
        and row.get("split") == "dev"
        and row.get("config_sha256") == fingerprint
    ]
    check(rows, "direct control requires a verified development measurement")
    row = rows[0]
    check(
        row["public_model"] == parent["public_model"]
        and row["strong_model"] == parent["strong_model"],
        "direct control differs from the study entrypoint or strong model",
    )
    verify(row)
    recipe = require_isolated(baseline_config(row), row["public_model"])
    lanes = recipe.get("decisions", [])
    check(
        recipe.get("strategy") in (None, "priority")
        and len(lanes) == 1
        and lanes[0].get("algorithm", {"type": "static"}) == {"type": "static"}
        and lanes[0].get("modelRefs") == [{"model": row["strong_model"]}]
        and not lanes[0].get("rules")
        and not recipe.get("signals"),
        "direct control must route the public entry directly to the strong model",
    )
    return {
        "measurement": row["record_id"],
        "policy_sha256": fingerprint,
        "public_model": row["public_model"],
        "strong_model": row["strong_model"],
    }


def prompt_aliases(args, report, allocated):
    manifest = getattr(args, "target_dev_manifest", None)
    fingerprint = getattr(args, "target_dev_manifest_sha256", None)
    if manifest is None:
        return {}
    from recipe_lab.planning.target_dev import prompt_identities  # noqa: PLC0415

    mapping, _ = prompt_identities(
        manifest, fingerprint, report["study"], allocated["dev"]
    )
    aliases = {}
    for rendered, item in mapping.items():
        raw = item["raw"]
        aliases.setdefault(raw, set()).add(rendered)
        aliases.setdefault(rendered, set()).add(raw)
    return aliases


def recorded_task_ids(ledger, aliases):
    seen = set()
    for row in ledger.rows():
        if row.get("kind") not in ("measurement", "endpoint"):
            continue
        for identity in search_protocol.instruction_ids(row).values():
            seen.add(identity)
            seen.update(aliases.get(identity, ()))
    return seen


def _search_evidence(report):
    pilots = {
        r["qualification_sha256"]: r["pilot_episodes"]
        for r in report["qualified_action_spaces"]
    }
    return {
        "allocator_version": allocator.VERSION,
        "pilot_episodes": (
            sum(pilots.values())
            if all(x is not None for x in pilots.values())
            else None
        ),
        "wiring_only": report.get("wiring_only", False),
    }


def freeze(ledger, args):
    report = search_protocol.preflight(ledger, args)
    check(
        report["status"] == "target_actions_distinguished"
        and (
            report.get("stage_transitions")
            or report["comparison"]["target_selection_headroom"] == "non_exhaustive"
        ),
        "a ready, non-exhaustive target development preflight is required",
    )
    raw = args.selections.read_bytes()
    spec = parse(raw)
    methods = list(report["comparison"]["methods"])
    configured = "baselines" in report
    selection_fields = {"schema", "protocol_sha256", "methods", "holdout_repeats"}
    if not configured:
        selection_fields.add("direct_strong_sha256")
    check(
        isinstance(spec, dict)
        and set(spec) == selection_fields
        and spec["schema"]
        == (
            "recipe-lab-search-selections-v2"
            if configured
            else "recipe-lab-search-selections-v1"
        )
        and spec["protocol_sha256"] == report["protocol_sha256"],
        "selections differ from protocol",
    )
    check(set(spec["methods"]) == set(methods), "declare every frozen method")
    n = spec["holdout_repeats"]
    check(type(n) is int and n > 0, "positive holdout repeat count required")
    protocol_bytes = args.protocol.read_bytes()
    check(
        digest(protocol_bytes) == report["protocol_sha256"], "search protocol changed"
    )
    _, allocated, blockers = search_protocol.split_checks(
        parse(protocol_bytes), args.protocol.parent, methods=methods
    )
    check(not blockers, "incomplete split allocations")
    parent = ledger.measure(report["based_on"])
    enrollment = search_accounting.load_enrollment(ledger, report)
    if "stage_transitions" not in enrollment:
        check(
            enrollment.get("priority_aliases", {})
            == report["target_development"].get("priority_aliases", {}),
            "enrolled priority order equivalence changed",
        )
    if configured:
        check(
            report["baselines"] == enrollment.get("baselines"),
            "baseline declarations differ from enrollment",
        )
        controls = {
            key: item["policy_sha256"] for key, item in report["baselines"].items()
        }
        frozen_controls = {
            "baselines": report["baselines"],
            "strong_model": parent["strong_model"],
            **({"ranking": report["ranking"]} if "ranking" in report else {}),
        }
    else:
        direct = direct_strong_evidence(
            ledger, sha(spec["direct_strong_sha256"]), parent
        )
        controls = {
            "baseline": parent["config_sha256"],
            "direct_strong": direct["policy_sha256"],
        }
        frozen_controls = {"direct_strong_evidence": direct}
    aliases = prompt_aliases(args, report, allocated)
    used = set()
    selected = {
        m: read_method(
            ledger,
            args.selections.parent,
            m,
            spec["methods"][m],
            report,
            parent,
            used,
            enrollment,
        )
        for m in methods
    }
    stages = {
        (
            t["guard"],
            t["target"],
            t["repeats"],
            t["episode_ceiling"],
            (
                t["parent_config_sha256"]
                if "stage_transitions" not in enrollment
                else None
            ),
            tuple(sorted(t["controls_sha256"].items())),
        )
        for method in selected.values()
        for t in method["trial_evidence"]
    }
    check(len(stages) <= 1, "methods must use the same paired development stage")
    identity = {
        "schema": (
            "recipe-lab-search-freeze-v2"
            if configured
            else "recipe-lab-search-freeze-v1"
        ),
        "study": report["study"],
        "protocol_sha256": report["protocol_sha256"],
        "selections_sha256": digest(raw),
        "search_enrollment": enrollment["enrollment"],
        "preflight_sha256": enrollment["preflight_sha256"],
        "budget": report["comparison"]["shared_budget_per_method"],
        "methods": selected,
        **(
            {"priority_aliases": enrollment["priority_aliases"]}
            if "priority_aliases" in enrollment
            else {}
        ),
        "controls": controls,
        **frozen_controls,
        **(
            {"fast_model": parent["fast_model"]}
            if configured and parent.get("fast_model")
            else {}
        ),
        **(_search_evidence(report) if "tree_guided" in methods else {}),
        "holdout_instructions": sorted(allocated["holdout"]),
        "holdout_repeats": n,
    }
    from_loop = loop_io()
    folder = ledger.path.parent / "search-studies" / component(report["study"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "freeze.json"
    # Slot closure, the ledger scan and the one-time holdout claim share locks.
    with ExitStack() as locks:
        locks.enter_context(
            from_loop.writer_lock(
                search_accounting.enrollment_root(ledger) / "registry.lock"
            )
        )
        locks.enter_context(from_loop.writer_lock(ledger.path.with_suffix(".lock")))
        for method, result in selected.items():
            search_accounting.proposal_usage_by_trial(
                args.selections.parent,
                spec["methods"][method]["usage"],
                set(),
                enrollment,
                method,
                registry=search_accounting.enrollment_root(ledger)
                / enrollment["study"],
            )
            if "stage_transitions" in enrollment:
                check(
                    result["stage_history"]
                    == search_stages.freeze_method(
                        search_accounting.enrollment_root(ledger) / enrollment["study"],
                        enrollment,
                        result["policy_sha256"],
                    ),
                    "stage changed while freezing selection",
                )
            listed = [trial["study"] for trial in result["trial_evidence"]]
            check(
                result["slots"]
                == search_accounting.check_trial_slots(
                    ledger, enrollment, method, listed
                ),
                "trial slots changed while freezing the selection",
            )
        exclusions = _ungraded_exclusions(ledger, selected)
        if exclusions:
            identity["development_exclusions"] = exclusions
        if path.exists():
            stored = parse(path.read_bytes())
            check(
                {k: v for k, v in stored.items() if k != "enrollment"} == identity,
                "study is already frozen",
            )
        else:
            # Any recorded measurement, not only declared prefixes, may have
            # exercised a holdout task under its raw or rendered prompt identity.
            seen = recorded_task_ids(ledger, aliases)
            for previous in folder.parent.glob("*/freeze.json"):
                seen.update(parse(previous.read_bytes())["holdout_instructions"])
            claimed = set(allocated["holdout"])
            for identity_ in allocated["holdout"]:
                claimed.update(aliases.get(identity_, ()))
            check(
                not seen.intersection(claimed),
                "allocated holdout already recorded",
            )
            stored = {**identity, "enrollment": secrets.token_hex(32)}
            from_loop.publish_config(path, canonical(stored) + "\n")
        fingerprint = digest(path.read_bytes())
        return {
            "study": report["study"],
            "freeze_sha256": fingerprint,
            "freeze": str(path),
            "methods": selected,
            "controls": identity["controls"],
            **frozen_controls,
            "budget": identity["budget"],
            "holdout_assignments": holdout_assignments(
                fingerprint,
                identity["holdout_instructions"],
                n,
                methods,
                list(controls),
            ),
        }


def loop_io():
    from recipe_lab import loop  # noqa: PLC0415

    return loop


def assignment_id(fingerprint, arm, instruction, repeat):
    return digest(canonical([fingerprint, arm, instruction, repeat]).encode())


def holdout_assignments(
    fingerprint, instructions, repeats, methods=None, controls=None
):
    arms = list(CONTROLS if controls is None else controls) + list(methods or METHODS)
    assignments = []
    for rep in range(1, repeats + 1):
        for i, instruction in enumerate(instructions):
            start = (rep - 1 + i) % len(arms)
            for arm in arms[start:] + arms[:start]:
                assignments.append(
                    {
                        "arm": arm,
                        "instruction_sha256": instruction,
                        "repeat": rep,
                        "assignment_id": assignment_id(
                            fingerprint, arm, instruction, rep
                        ),
                    }
                )
    return assignments


def development_episodes(ledger):
    seen = set()
    for row in ledger.rows():
        if row.get("kind") in ("measurement", "endpoint") and row.get("split") == "dev":
            seen.update(episode_ids(row))
    return seen


def verify_holdout_sources(
    folder,
    row,
    fingerprint,
    valid,
    dev_episodes,
    roles,
    direct_policy=None,
    *,
    timed=False,
    legacy=False,
):
    expected = assignment_id(
        fingerprint, row["arm"], row["instruction_sha256"], row["repeat"]
    )
    _, binding = pinned_path(folder, row["binding"])
    _, result = pinned_path(folder, row["outcome"])
    binding, result = parse(binding), parse(result)
    check(
        binding["assignment_id"] == result["assignment_id"] == expected
        and all(
            binding[k] == row[k]
            for k in ("instruction_sha256", "policy_sha256", "controls_sha256")
        ),
        "holdout assignment does not match adapter binding",
    )
    check(
        result["episode_sha256"] == row["episode_sha256"]
        and type(result["seconds"]) in (int, float)
        and result["seconds"] == row["seconds"],
        "holdout source time or episode differs",
    )
    check(
        row["episode_sha256"] not in dev_episodes,
        "holdout episode reuses development evidence",
    )
    check(
        "native_run" in result and (not valid or "grade" in result),
        "holdout outcome must pin native run and grade receipts",
    )
    _, native = pinned_path(folder, result["native_run"])
    native = parse(native)
    check(
        native["assignment_id"] == expected
        and native["episode_sha256"] == row["episode_sha256"]
        and all(
            native.get(k) == row[k]
            for k in ("instruction_sha256", "policy_sha256", "controls_sha256")
        ),
        "native run does not match the frozen assignment",
    )
    check(
        (
            legacy
            and set(native)
            == {
                "assignment_id",
                "episode_sha256",
                "instruction_sha256",
                "policy_sha256",
                "controls_sha256",
            }
        )
        or (
            native.get("assessment") == result["assessment"]
            and native.get("seconds") == result["seconds"]
        ),
        "native run assessment or duration differs from the exported outcome",
    )
    if valid:
        check(
            result["assessment"] == "valid" and result["strict"] is row["strict"],
            "adapter strict grade differs",
        )
        _, grade = pinned_path(folder, result["grade"])
        grade = parse(grade)
        check(
            grade["episode_sha256"] == row["episode_sha256"]
            and grade["correct"] is row["strict"],
            "independent grade differs from the exported outcome",
        )
    else:
        check(
            result["assessment"] == "invalid" and result["reason"] == row["reason"],
            "adapter invalid outcome differs",
        )
    refs = native.get("usage_receipts", {})
    check(
        isinstance(refs, dict)
        and set(refs) <= {"dsh", "native", "replay", "provider", "events", "counters"},
        "unknown native usage receipt",
    )
    sources = {name: pinned_path(folder, ref)[1] for name, ref in refs.items()}
    receipt = execution_usage.receipt(
        **sources, roles=roles, config=row["policy_sha256"]
    )
    if "events" in refs and valid:
        check(receipt["requests_complete"], "unverified routed holdout receipts")
    policy_error = (
        baselines.direct_receipt(receipt, sources.get("replay"), direct_policy)
        if direct_policy
        else None
    )
    budget = {}
    if valid and timed and "controls" in native:
        controls = native["controls"]
        check(
            isinstance(controls, dict)
            and digest(canonical(controls).encode()) == row["controls_sha256"],
            "holdout controls differ from the bound execution controls",
        )
        budget = objectives.time_budget(controls)
    return {
        "task": row["task"],
        **budget,
        **({"wiring_only": True} if _wiring_only(native) else {}),
        "repeat": row["repeat"],
        "policy_sha256": row["policy_sha256"],
        "episode_sha256": row["episode_sha256"],
        "seconds": row["seconds"],
        "termination": native.get("termination") if valid else row["reason"],
        "strict": row["strict"] if valid else None,
        **(submission_receipt(native, grade, row["strict"]) if valid else {}),
        "usage": receipt,
        **({"direct_policy_issue": policy_error} if direct_policy else {}),
    }


def method_comparison(fixed, policies, baseline, candidate):
    if policies[baseline] == policies[candidate]:
        return {
            "same_policy": True,
            "scope": "Both methods delivered the same policy. Compare search costs.",
        }
    return {"same_policy": False, **paired(fixed[baseline], fixed[candidate])}


def _request_ids(usage):
    for call in usage.get("calls") or []:
        if call.get("replay_id"):
            yield ("replay", call["replay_id"])
        if call.get("request_id") and call.get("run_id"):
            yield ("native", call["run_id"], call["request_id"])
    for name, fingerprint in usage.get("source_sha256", {}).items():
        if name in ("native", "dsh", "events", "replay") and fingerprint != digest(b""):
            yield ("log", fingerprint)


def _ungraded_exclusions(ledger, methods):
    """Seal identities missing from the grade ledger without exporting raw request IDs."""
    episodes, requests = set(), set()
    for method in methods.values():
        if not (method["invalid_dev_episodes"] or method.get("recovery_episodes")):
            continue
        for trial in method["trial_evidence"]:
            folder = ledger.path.parent / "schedules" / component(trial["study"])
            raw = (folder / "state.json").read_bytes()
            check(digest(raw) == trial["state_sha256"], "development schedule changed")
            state = parse(raw)
            invalid = (row for row in state["attempts"] if not row["valid"])
            for row in (*recovery.superseded(state), *invalid):
                episodes.add(row["episode_sha256"])
                requests.update(
                    digest(canonical(identity).encode())
                    for identity in _request_ids(row.get("usage") or {})
                )
    if not episodes:
        return {}
    return {"episodes": sorted(episodes), "request_sha256": sorted(requests)}


def _development_requests(ledger):
    seen = set()
    for row in ledger.rows():
        if (
            row.get("kind") not in ("measurement", "endpoint")
            or row.get("split") != "dev"
        ):
            continue
        for case in row["cases"].values():
            seen.update(_request_ids(case.get("usage") or {}))
        for path, fingerprint in row["evidence"].items():
            if Path(path).name in (
                "requests.jsonl",
                "router-replay.jsonl",
                "events.jsonl",
            ):
                seen.add(("log", fingerprint))
    return seen


def check_distinct_request_usage(by_arm, development=(), excluded=()):
    seen = set(development)
    for attempts in by_arm.values():
        for attempt in attempts:
            ids = set(_request_ids(attempt["usage"]))
            check(
                seen.isdisjoint(ids)
                and not (
                    excluded
                    and any(digest(canonical(key).encode()) in excluded for key in ids)
                ),
                "holdout requests reused across assignments or retries or from development",
            )
            seen.update(ids)


def _wiring_only(record):
    flag = record.get("wiring_only", False)
    check(type(flag) is bool, "wiring_only must be boolean")
    return flag or record.get("backend_mode") in (
        "loopback",
        "mock",
        "stub",
        "synthetic",
    )


def arm_divergence(methods, aliases=None):
    """Pairwise evidence independent of the number of trials each arm spent."""
    result = []
    for left, right in combinations(methods, 2):
        a, b = (
            [aliases.get(t, t) if aliases else t for t in methods[k]["tried"]]
            for k in (left, right)
        )
        result.append(
            {
                "methods": [left, right],
                "same_sequence": a == b,
                "shared": len(set(a) & set(b)),
                "only_left": len(set(a) - set(b)),
                "only_right": len(set(b) - set(a)),
            }
        )
    return result


def score(ledger, study, fingerprint, manifest_path):
    manifest, manifest_sha, fixed = read_matrix(
        manifest_path, "holdout", sealed_search=True
    )
    methods = list(study["methods"])
    dev_episodes = development_episodes(ledger)
    exclusions = study.get("development_exclusions")
    if exclusions is None:
        # Earlier freezes pin the original schedule by content digest.
        exclusions = _ungraded_exclusions(ledger, study["methods"])
    dev_episodes.update(exclusions.get("episodes", ()))
    legacy = study["schema"] == "recipe-lab-search-freeze-v1" and set(methods) == set(
        METHODS
    )
    policies = {
        **study["controls"],
        **{m: study["methods"][m]["policy_sha256"] for m in methods},
    }
    check(
        manifest["study"] == study["study"]
        and manifest["freeze_sha256"] == fingerprint
        and set(fixed) == set(policies),
        "matrix differs from frozen study or arms",
    )
    check(
        set(manifest["repeats"]) == set(range(1, study["holdout_repeats"] + 1)),
        "holdout repeats changed",
    )
    tasks, used, controls = {}, set(), {}
    usage = {arm: [] for arm in policies}
    fixed_baselines = study.get("baselines", {})
    timed = any(
        rule["metric"] == objectives.PENALIZED_TIME
        for baseline in fixed_baselines.values()
        for rule in objectives.rules(baseline["objective"])
    )
    strong = (
        study["strong_model"]
        if fixed_baselines
        else study["direct_strong_evidence"]["strong_model"]
    )
    roles = {strong: "strong"}
    if study.get("fast_model"):
        roles[study["fast_model"]] = "fast"
    for arm, cells in fixed.items():
        for (task, _), row in cells.items():
            identity = sha(row["instruction_sha256"])
            check(
                tasks.setdefault(task, identity) == identity,
                "holdout instruction changed",
            )
            check(
                row["freeze_sha256"] == fingerprint
                and row["policy_sha256"] == policies[arm],
                "episode lacks the frozen assignment or uses a different policy",
            )
            usage[arm].append(
                verify_holdout_sources(
                    manifest_path.parent,
                    row,
                    fingerprint,
                    True,
                    dev_episodes,
                    roles,
                    fixed_baselines.get(arm, {}).get("effective_settings"),
                    timed=timed,
                    legacy=legacy,
                )
            )
            used.add(row["episode_sha256"])
            controls[task] = row["controls_sha256"]
    check(
        sorted(tasks.values()) == study["holdout_instructions"],
        "holdout allocation differs from freeze",
    )
    invalid = manifest["invalid_attempts"]
    check(
        isinstance(invalid, list),
        "declare invalid holdout attempts, including an empty list",
    )
    invalid_cost = {arm: {"attempts": 0, "wall_seconds": 0.0} for arm in policies}
    for row in invalid:
        arm, task, elapsed = row["arm"], row["task"], row["seconds"]
        check(
            arm in fixed
            and task in tasks
            and type(row["repeat"]) is int
            and row["repeat"] in manifest["repeats"]
            and row["freeze_sha256"] == fingerprint
            and row["policy_sha256"] == policies[arm]
            and row["controls_sha256"] == controls[task]
            and row["instruction_sha256"] == tasks[task]
            and isinstance(row["reason"], str)
            and row["reason"].strip(),
            "unbound invalid holdout attempt",
        )
        key = sha(row["episode_sha256"])
        check(
            key not in used
            and type(elapsed) in (int, float)
            and math.isfinite(elapsed)
            and elapsed >= 0,
            "invalid or reused holdout attempt",
        )
        usage[arm].append(
            verify_holdout_sources(
                manifest_path.parent,
                row,
                fingerprint,
                False,
                dev_episodes,
                roles,
                fixed_baselines.get(arm, {}).get("effective_settings"),
                legacy=legacy,
            )
        )
        used.add(key)
        invalid_cost[arm]["attempts"] += 1
        invalid_cost[arm]["wall_seconds"] += elapsed
    check_distinct_request_usage(
        usage, _development_requests(ledger), set(exclusions.get("request_sha256", ()))
    )
    wiring = (
        _wiring_only(study)
        or _wiring_only(manifest)
        or any(a.get("wiring_only") for arm in usage.values() for a in arm)
    )
    # Keep raw hashes for bindings and grades. Only proven aliases share a comparison.
    aliases = study.get("priority_aliases", {})
    behaviors = {arm: aliases.get(key, key) for arm, key in policies.items()}
    acceptance = {}
    for method in methods:
        comparisons = {}
        for name, ref in fixed_baselines.items():
            issues = sorted(
                {
                    a["direct_policy_issue"]
                    for a in usage[name]
                    if a.get("direct_policy_issue")
                }
            )
            if issues:
                comparisons[name] = {
                    "status": "insufficient_evidence",
                    "reasons": issues,
                }
            else:
                comparisons[name] = objectives.assess(
                    ref["objective"],
                    usage[name],
                    usage[method],
                    strong,
                    same_policy=behaviors[method] == behaviors[name],
                )
        if comparisons:
            acceptance[method] = {
                "status": (
                    "insufficient_evidence"
                    if wiring
                    else objectives.acceptance(comparisons)
                ),
                "by_baseline": comparisons,
            }
    by_task = {
        task: {
            arm: [
                {
                    "repeat": rep,
                    "strict": fixed[arm][task, rep]["strict"],
                    "seconds": fixed[arm][task, rep]["seconds"],
                    "episode_sha256": fixed[arm][task, rep]["episode_sha256"],
                }
                for rep in manifest["repeats"]
            ]
            for arm in policies
        }
        for task in tasks
    }
    unique_candidates = len({behaviors[m] for m in methods})
    conclusion = "comparison_available" if unique_candidates > 1 else "INCONCLUSIVE"
    conclusion_scope = {"conclusion_scope": "between_methods"} if acceptance else {}
    if len(methods) == 1 and acceptance:
        conclusion = acceptance[methods[0]]["status"]
        conclusion_scope = {"conclusion_scope": "declared_baselines"}
    return {
        "schema": "recipe-lab-improver-eval-v1",
        "study": study["study"],
        "freeze_sha256": fingerprint,
        "manifest_sha256": manifest_sha,
        "scores_sha256": manifest["scores_sha256"],
        "methods": study["methods"],
        "shared_budget": study["budget"],
        "holdout": {arm: summarize(cells.values()) for arm, cells in fixed.items()},
        "by_task": by_task,
        "invalid_holdout": invalid_cost,
        "execution_usage": {
            arm: {"summary": execution_usage.summarize(attempts), "attempts": attempts}
            for arm, attempts in usage.items()
        },
        "versus_controls": {
            m: {c: method_comparison(fixed, behaviors, c, m) for c in study["controls"]}
            for m in methods
        },
        **(
            {"acceptance": acceptance, "baselines": fixed_baselines}
            if fixed_baselines
            else {}
        ),
        "guided_versus_other_methods": (
            {
                m: method_comparison(fixed, behaviors, m, "guided")
                for m in methods
                if m != "guided"
            }
            if "guided" in methods
            else {}
        ),
        "arm_divergence": arm_divergence(study["methods"], aliases),
        "wiring_only": wiring,
        "allocator_version": study.get("allocator_version"),
        "pilot_episodes": study.get("pilot_episodes"),
        "unused_episodes": {
            m: study["budget"]["episodes"]
            - r["dev_episodes"]
            + r.get("recovery_episodes", 0)
            for m, r in study["methods"].items()
        },
        "within_noise": {
            m: [t["study"] for t in r["trial_evidence"] if t.get("within_noise")]
            for m, r in study["methods"].items()
        },
        "tried_candidates_per_method": {
            m: len(set(study["methods"][m]["tried"])) for m in methods
        },
        "unique_final_candidates": unique_candidates,
        "conclusion": "INCONCLUSIVE" if wiring else conclusion,
        **conclusion_scope,
        "scope": "Descriptive paired outcomes for one study. Adapter-audited costs and strict grades. Generalization requires a new project.",
    }


# The original v1 result was sealed before request accounting and search diagnostics.
# Project only that complete schema after revalidating the frozen input and every grade.
LEGACY_FIELDS = frozenset(
    {
        "schema",
        "study",
        "freeze_sha256",
        "manifest_sha256",
        "scores_sha256",
        "methods",
        "shared_budget",
        "holdout",
        "by_task",
        "invalid_holdout",
        "versus_controls",
        "guided_versus_other_methods",
        "scope",
    }
)


def _sealed_format(study, existing, report):
    """Reproduce only known older v1 layouts, after rechecking all evidence."""
    if study["schema"] == "recipe-lab-search-freeze-v1" and set(
        study["methods"]
    ) == set(METHODS):
        if existing.keys() == LEGACY_FIELDS:
            return {k: report[k] for k in LEGACY_FIELDS}
        previous = LEGACY_FIELDS | {
            "execution_usage",
            "arm_divergence",
            "tried_candidates_per_method",
            "unique_final_candidates",
            "conclusion",
        }
        if existing.keys() == previous:
            return {
                **{k: report[k] for k in previous},
                "arm_divergence": report["tried_candidates_per_method"],
            }
    return report


def evaluate(ledger, args):
    folder = ledger.path.parent / "search-studies" / component(args.study)
    path = folder / "freeze.json"
    raw = path.read_bytes()
    study, fingerprint = parse(raw), digest(raw)
    check(
        study["study"] == args.study and sha(study["enrollment"]), "wrong search freeze"
    )
    result_path = folder / "evaluation.json"
    api = loop_io()
    with api.writer_lock(folder / "study.lock"):
        if result_path.exists():
            existing = parse(result_path.read_bytes())
            check(
                existing["freeze_sha256"] == fingerprint
                and existing["manifest_sha256"] == digest(args.manifest.read_bytes()),
                "holdout already evaluated",
            )
        report = score(ledger, study, fingerprint, args.manifest)
        if result_path.exists():
            report = _sealed_format(study, existing, report)
            check(existing == report, "evaluation differs from sealed result")
        else:
            api.publish_config(result_path, canonical(report) + "\n")
        return report
