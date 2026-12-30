"""Content-addressed development stages for an enrolled local search."""

import json
from pathlib import Path

from recipe_lab.core import workset
from recipe_lab.core.loop_evidence import check, component, digest, sha
from recipe_lab.evidence import decision_summary, execution_usage, recovery
from recipe_lab.evidence.schedule import canonical, episode_ids, parse
from recipe_lab.search import (
    allocator,
    behavior_history,
    coverage,
    mode_control,
    parameter_space,
    portfolio,
    ranking,
    search_accounting,
    search_state,
    search_tree,
    stability,
    vector_cache,
)


def add_arguments(subs):
    parser = subs.add_parser(
        "search-stage",
        help="inspect, initialize or transition an enrolled development search",
    )
    parser.add_argument("--study", required=True)
    parser.add_argument(
        "--parent",
        help="development measurement containing the current policy's request prefixes",
    )
    vector_cache.options(parser)
    parser.add_argument("--fast")
    parser.add_argument("--signal-evidence", type=Path)
    parser.add_argument(
        "--replay-bin",
        type=Path,
        help="local router executable for history checks during promotion",
    )
    parser.add_argument("--edit-space", type=Path, action="append", default=[])
    parser.add_argument("--schedule-card", type=Path, action="append", default=[])
    parser.add_argument("--from-stage", help="expected active stage fingerprint")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--decide",
        action="store_true",
        help="select the next action using the active stage and remaining global budget",
    )
    action.add_argument(
        "--promote", type=Path, help="closed, advancing development trial card"
    )
    action.add_argument(
        "--rollback", metavar="STAGE_SHA256", help="restore an earlier ancestor"
    )


def fingerprint(row):
    return digest(canonical(row).encode())


def _pinned(path):
    return {
        "path": str(Path(path).resolve()),
        "sha256": digest(Path(path).read_bytes()),
    }


def _read_pin(ref):
    path = Path(ref["path"])
    check(digest(path.read_bytes()) == ref["sha256"], "stage evidence changed")
    return path


@workset.operation("allocation")
def decide(ledger, folder, enrollment, events):
    summary = status(folder, enrollment, events)
    if (
        summary["open_slots"]
        or summary["remaining_trials"] <= 0
        or summary["remaining_episodes"] < summary["minimum_trial_episodes"]
    ):
        return {
            **summary,
            "status": (
                "resume_open_trial" if summary["open_slots"] else "budget_exhausted"
            ),
        }
    check(events, "initialize the first search stage")
    closed, _ = trial_receipts(folder, enrollment)
    if not portfolio.enabled(enrollment):
        return _local(ledger, events, closed, events[-1], enrollment, summary)
    decisions = []
    info = summary["parent_search"]
    for stage in events:
        decision = _local(ledger, events, closed, stage, enrollment, summary)
        if decision.get("status") == "environment_blocked":
            return decision
        decisions.append(decision)
    if info["prepare"]:
        return {**summary, "status": "prepare_parent"}
    return portfolio.allocate(summary, decisions)


def _comparison(events, stage):
    return (
        events[-1]
        .get("parent_history", {})
        .get(stage["stage_sha256"], stage["evidence"].get("behavior_history", {}))
    )


def _local(ledger, events, closed, stage, enrollment, summary):
    inputs = stage["inputs"]
    prior = enrollment.get("exploration_history", ())
    # Only the identical parent packet permits direct reuse of an entire
    # behavior class. Distinct packets require independent confirmation.
    same_packet = {
        ref["candidate_sha256"]
        for ref in prior
        if ref["parent"]["config_sha256"] == stage["parent"]["config_sha256"]
        and ref["packet"]["sha256"] == inputs["packet"]["sha256"]
    }
    cards = [_read_pin(ref) for ref in inputs["release_cards"]]
    for ref in closed.values():
        if ref["stage_sha256"] == stage["stage_sha256"] or ref[
            "stage_sha256"
        ] == stage.get("restored_stage"):
            cards.append(
                _read_pin({"path": ref["card_path"], "sha256": ref["card_sha256"]})
            )
    tree = search_tree.build(
        ledger,
        stage["parent"]["measurement"],
        fast=inputs["fast"],
        cards=list(dict.fromkeys(cards)),
        include_trial_prefixes=False,
        signal_evidence=_read_pin(inputs["packet"]),
        edit_spaces=[_read_pin(ref) for ref in inputs["spaces"]],
        prior_configs=same_packet,
        acceptance_baselines=enrollment.get("baselines"),
        balance_quality=enrollment.get("portfolio_revision") == portfolio.REVISION,
    )
    search_tree.require_sufficient_evidence(tree)
    goal = (tree.get("evidence") or {}).get("quality_goal")
    if goal:
        goal["direction"] = portfolio.direction(
            enrollment, summary["parent_search"], stage, goal
        )
    visited = {e["parent"]["config_sha256"] for e in events}
    comparison = _comparison(events, stage)
    if comparison.get("status") == "compared":
        first = events[0]["inputs"]["packet"]
        anchor = comparison.get("anchor_sha256", first["sha256"])
        pins = {e["inputs"]["packet"]["sha256"]: e["inputs"]["packet"] for e in events}
        pins.update({x["packet"]["sha256"]: x["packet"] for x in prior})
        check(anchor in pins, "history anchor is missing")
        _read_pin(pins[anchor])
    duplicates = comparison.get("duplicates", {})
    tested = {
        row["candidate_sha256"]
        for row in closed.values()
        if row["stage_sha256"] in (stage["stage_sha256"], stage.get("restored_stage"))
        or (comparison and row["status"] != "defer")
    }
    tested.update(x["candidate_sha256"] for x in prior)
    for family in tree["root"]["families"]:
        for node in family["classes"]:
            coords = [
                c
                for c in parameter_space.coordinates(node)
                if c.get("config_sha256") not in visited
                and c.get("config_sha256")
                and stage["candidates"].get(c["class_id"]) == c["config_sha256"]
            ]
            remaining = [
                c
                for c in coords
                if c["config_sha256"] not in duplicates
                and c["config_sha256"] not in tested
            ]
            if node.get("prior_behavior"):
                node["stage_exclusion"] = "previously_measured_behavior"
            elif remaining:
                node["coordinates"] = remaining
            elif coords:
                node["coordinates"] = coords
                node["stage_exclusion"] = "previously_measured_behavior"
            else:
                node["stage_exclusion"] = "outside_active_stage_or_previously_accepted"
    # Preserve the state digest and repeat gates of enrolled legacy schedules.
    adaptive = portfolio.adaptive(enrollment)
    state = search_state.build(
        tree, headroom=None, respect_exclusions=adaptive or bool(prior)
    )
    mode = mode_control.diagnose(
        state,
        mode_control.previous_from_tree(tree),
        tree=tree,
        adaptive=adaptive,
        reversions=comparison.get("reversions") if adaptive else None,
    )
    multi = portfolio.enabled(enrollment)
    if multi and mode_control.environment_blocked(state):
        return {**summary, "status": "environment_blocked", "mode": mode}
    source = (
        summary["parent_search"]["confirmation"]
        if multi
        else stability.confirmation(enrollment, summary, closed)
    )
    dispatch = stage
    if multi and source and closed[source]["stage_sha256"] != stage["stage_sha256"]:
        source = None
    if source and (
        mode["mode"] in ("EXPLORE", "EXPLOIT") or mode.get("deferrable_repeat")
    ):
        row = closed[source]
        dispatch = next(e for e in events if e["stage_sha256"] == row["stage_sha256"])
        _read_pin(dispatch["inputs"]["packet"])
        mode = _confirmation_mode(mode, source, row, dispatch, enrollment)
    receipt = allocator.select(
        tree, state, mode, reversions=comparison.get("reversions") if multi else None
    )
    receipt["parent"] = dispatch["parent"]["measurement"]
    if comparison:
        receipt["behavior_history"] = comparison
    return {
        "schema": "recipe-lab-decide-v1",
        "search_stage_sha256": dispatch["stage_sha256"],
        **(
            {"coverage": dispatch["evidence"]["coverage"]}
            if multi
            else {"coverage": summary["coverage"]} if "coverage" in summary else {}
        ),
        **({"packet": dispatch["inputs"]["packet"]} if multi else {}),
        "mode": mode,
        "receipt": receipt,
        **({"requested_confirmation": source} if source else {}),
        **(
            {"status": "no_eligible_candidate"}
            if mode["mode"] in ("EXPLORE", "EXPLOIT") and not receipt["selected"]
            else {}
        ),
    }


def _confirmation_mode(mode, source, row, dispatch, enrollment):
    path = _read_pin({"path": row["card_path"], "sha256": row["card_sha256"]})
    card = parse(path.read_bytes())
    original = card["allocator_receipt"]
    edit = original.get("selected") or original["measurement"]["target"]
    check(
        card["study"] == source
        and card["based_on"] == dispatch["parent"]["measurement"]
        and card["tree_node"].get("config_sha256", edit.get("config_sha256"))
        == row["candidate_sha256"],
        "confirmation differs from original trial",
    )
    target = {
        **{k: edit[k] for k in ("family", "class_id", "proposal") if k in edit},
        "parent": card["based_on"],
        "candidate_sha256": row["candidate_sha256"],
        "cases": sorted(enrollment["development_controls"]),
    }
    reason = "confirm a development result sensitive to task omission or replication"
    mode = mode.copy()
    deferred = mode.pop("deferrable_repeat", None)
    return {
        **mode,
        "mode": "MEASURE",
        "parent": target["parent"],
        "reason": reason,
        "overrides": [*mode["overrides"], reason],
        "measurement": {
            "target": target,
            "confirmation_of": source,
            **({"deferred_repeat": deferred} if deferred else {}),
            "packet": dispatch["inputs"]["packet"],
            "missing_evidence": None,
        },
    }


def enrollment_fields(ledger, report):
    targets = report["target_development"]["tasks_by_instruction"].values()
    dev, known = {}, set()
    for ref in targets:
        row = ledger.measure(ref["measurement"])
        task = ref["task"]
        dev[task] = fingerprint(row["cases"][task]["controls"])
        known.update(episode_ids(row))
    return {
        "initial_parent": report["based_on"],
        "initial_config_sha256": ledger.measure(report["based_on"])["config_sha256"],
        "development_controls": dev,
        "initial_episodes": sorted(known),
        "declared_initial_space": bool(report.get("qualified_action_spaces")),
    }


def history(folder, enrollment):
    events = []
    for index, path in enumerate(sorted((folder / "stages").glob("*/stage.json"))):
        raw = path.read_bytes()
        row = parse(raw)
        stage_id = fingerprint(row)
        check(
            raw == (canonical(row) + "\n").encode()
            and path.parent.name == f"{index:06d}-{stage_id}"
            and row["enrollment"] == enrollment["enrollment"]
            and row["previous"] == (events[-1]["stage_sha256"] if events else None),
            "stage history or enrollment fingerprint changed",
        )
        events.append({**row, "stage_sha256": stage_id})
    return events


def trial_receipts(folder, enrollment, method="tree_guided"):
    closed, active = {}, []
    for slot in enrollment["methods"][method]:
        start = folder / (slot + ".started.json")
        end = folder / (slot + ".closed.json")
        if end.exists():
            row = parse(end.read_bytes())
            check(
                row["enrollment"] == enrollment["enrollment"],
                "closed trial belongs to another search",
            )
            closed[slot] = row
        elif start.exists():
            active.append(slot)
    return closed, active


def prefix_cost(events):
    return sum(len(e.get("new_prefix_attempts", [])) for e in events)


def _selection(enrollment, stage, closed, cohort):
    if "stage_transitions" in enrollment:
        plan = enrollment["stage_transitions"]
        initial = {
            "measurement": plan["initial_parent"],
            "config_sha256": plan["initial_config_sha256"],
            "rank": None,
        }
    else:
        initial = {"config_sha256": enrollment["initial_parent_sha256"], "rank": None}
    evidence = {}
    assessed = enrollment.get("initial_assessment")
    if assessed is not None:
        paired = cohort.get("initial_assessment", assessed)
        evidence["initial_assessment"] = paired
        if (
            paired["baseline_acceptance"] == "insufficient_evidence"
            and assessed["rank"] is not None
        ):
            # Keep the measured incumbent until comparable evidence is available.
            evidence["incumbent_comparison"] = (
                "unpaired_starting_repeats"
                if paired["repeats"] != assessed["repeats"]
                else "insufficient_starting_cohort_evidence"
            )
            evidence["incumbent_assessment"] = assessed
            return {
                **initial,
                "origin": "initial_parent",
                "rank": assessed["rank"],
            }, evidence
        initial.update(origin="initial_parent", rank=paired["rank"])
    best = stage.get("best") or initial
    if assessed is not None and best["config_sha256"] == initial["config_sha256"]:
        best = initial
    # Reconsider the original contender when a new best time changes the tie set.
    seed = initial if "ranking" in enrollment else best
    candidates = [seed] if seed["rank"] is not None else []
    for slot, record in closed.items():
        if record.get("rank") is not None:
            candidates.append(
                {
                    "config_sha256": record["candidate_sha256"],
                    "study": slot,
                    "rank": record["rank"],
                    **({"origin": "trial"} if assessed is not None else {}),
                }
            )
    if "stability" in enrollment:
        winner, evidence["stability"] = stability.selection(
            enrollment, closed, candidates
        )
        if not winner:
            return initial, evidence
        if winner.get("study") == best.get("study") and best.get("measurement"):
            winner = {**best, **winner}
        return winner, evidence
    if not candidates:
        return best, evidence
    if "ranking" not in enrollment:
        return max(candidates, key=lambda row: row["rank"]), evidence
    winner = ranking.choose(candidates, enrollment["ranking"])
    if winner.get("study") == best.get("study") and winner["rank"] == best["rank"]:
        winner = best  # Keep the promoted measurement ID.
    return winner, evidence


def status(folder, enrollment, events):
    closed, open_slots = trial_receipts(folder, enrollment)
    spent = sum(r["spent_episodes"] for r in closed.values())
    extra = sum(r.get("recovery_episodes", 0) for r in closed.values())
    for slot in open_slots:
        state = folder.parents[1] / "schedules" / slot / "state.json"
        if state.is_file():
            snapshot = parse(state.read_bytes())
            if "recovery" in enrollment:
                registered = parse((folder / (slot + ".started.json")).read_bytes())
                cost = recovery.spend(snapshot, registered["recovery"])
                spent += cost["physical_episodes"]
                extra += cost["recovery_episodes"]
            else:
                spent += len(snapshot["attempts"])
    stage = events[-1] if events else {}
    path = folder / "stage.json"
    cohort = parse(path.read_bytes()) if path.is_file() else {}
    best, evidence = _selection(enrollment, stage, closed, cohort)
    if "ranking" in enrollment:
        evidence["ranking"] = enrollment["ranking"]
    if "coverage" in stage.get("evidence", {}):
        evidence["coverage"] = stage["evidence"]["coverage"]
    repeats = cohort.get("repeats", 1)
    report = {
        "study": enrollment["study"],
        "stage_sha256": stage.get("stage_sha256"),
        "parent": stage.get("parent"),
        "best": best,
        **evidence,
        **(
            {
                "selection_status": (
                    "baseline_qualified"
                    if best["rank"] is not None
                    else "initial_parent_fallback"
                )
            }
            if enrollment.get("stage_selection") == "declared_baselines"
            else {}
        ),
        "stages": len(events),
        "open_slots": open_slots,
        "completed_trials": len(closed),
        "remaining_trials": len(enrollment["methods"]["tree_guided"])
        - len(closed)
        - len(open_slots),
        **(
            {
                "parent_evaluation": enrollment["parent_evaluation"],
                "max_concurrency": enrollment.get("max_concurrency", 1),
            }
            if "parent_evaluation" in enrollment
            else {}
        ),
        "minimum_trial_episodes": minimum_trial_episodes(
            repeats,
            (
                len(enrollment["development_controls"])
                if enrollment.get("cohort_evaluation")
                else 2
            ),
            enrollment=enrollment,
        ),
        "trial_episodes": spent,
        **(
            {
                "search_episodes": spent - extra,
                "recovery_episodes": extra,
                "remaining_recovery_episodes": enrollment["recovery"]["extra_episodes"]
                - extra,
            }
            if "recovery" in enrollment
            else {}
        ),
        "prefix_episodes": prefix_cost(events),
        "remaining_episodes": enrollment["budget"]["episodes"]
        - (spent - extra)
        - prefix_cost(events),
    }
    if portfolio.enabled(enrollment):
        report["parent_search"] = portfolio.describe(enrollment, events, closed, report)
    return report


def _indices(tree):
    candidates = {}
    for family in tree["root"]["families"]:
        for node in family["classes"]:
            if not node["editable"] or node.get("parent"):
                continue
            for coordinate in parameter_space.coordinates(node):
                candidate = coordinate.get("config_sha256")
                if candidate:
                    candidates[coordinate["class_id"]] = candidate
    return candidates


def _paid_prefixes(ledger, enrollment, folder, events, parent):
    """Charge new physical episodes once; a merged view of paid trials costs no extra."""
    known = set(enrollment["stage_transitions"]["initial_episodes"])
    discarded = set()
    known.update(
        a["episode_sha256"] for e in events for a in e.get("new_prefix_attempts", [])
    )
    closed, _ = trial_receipts(folder, enrollment)
    for study in closed:
        state = parse(
            (ledger.path.parent / "schedules" / study / "state.json").read_bytes()
        )
        known.update(a["episode_sha256"] for a in state["attempts"])
        discarded.update(a["episode_sha256"] for a in recovery.superseded(state))
    attempts = []
    for task, case in parent["cases"].items():
        evidence = parent["evidence"]
        paths = [
            Path(n)
            for n in evidence
            if Path(n).parts[-5:]
            == ("runs", task, parent["arm"], "main", "result.json")
        ]
        check(len(paths) == 1, "stage prefix needs one verified episode per task")
        result = paths[0]
        physical = fingerprint(
            {
                k: evidence[str(result.with_name(k))]
                for k in ("result.json", "requests.jsonl")
            }
        )
        check(
            physical not in discarded, "superseded trial cannot supply parent evidence"
        )
        if physical not in known:
            attempts.append(
                {
                    "episode_sha256": physical,
                    "task": task,
                    "strict": case["correct"],
                    "seconds": case["seconds"],
                    "termination": case["termination"],
                    "usage": case.get("usage"),
                }
            )
            known.add(physical)
    return attempts


def _rank(outcome):
    # Compare on the fixed guard/target/repeats only. Invalid attempts still consume budget.
    observations = [
        a
        for g in outcome["by_task"].values()
        for a in g["attempts"]
        if a["valid"] and a["role"] == "candidate"
    ]
    return [
        sum(a["strict"] for a in observations),
        -sum(a["seconds"] for a in observations),
    ]


def _promote(ledger, card, previous, enrollment, folder):
    summary = decision_summary.summarize(ledger, card)
    trial = summary["study"]
    closed, _ = trial_receipts(folder, enrollment)
    receipt = closed.get(trial, {})
    check(
        receipt.get("stage_sha256") == previous
        and receipt["card_sha256"] == summary["card_sha256"]
        and receipt["status"] == summary["decision"] == "advance"
        and summary["complete"],
        "promotion requires a closed advancing trial from the active stage",
    )
    return {
        "study": trial,
        "card_sha256": summary["card_sha256"],
        "state_sha256": summary["state_sha256"],
        "action": summary["action"],
        "candidate_sha256": summary["candidate_sha256"],
        "rank": (
            receipt.get("rank") if "baseline_acceptance" in receipt else _rank(summary)
        ),
    }


def _args_identity(args, previous):
    return {
        **(
            {"replay_sha256": digest(args.replay_bin.read_bytes())}
            if getattr(args, "replay_bin", None)
            else {}
        ),
        "previous": previous,
        "parent_measurement": args.parent,
        "fast": args.fast,
        "packet_sha256": (
            digest(args.signal_evidence.read_bytes()) if args.signal_evidence else None
        ),
        "spaces": [digest(p.read_bytes()) for p in args.edit_space],
        "release_cards": [digest(p.read_bytes()) for p in args.schedule_card],
        "promotion_card": digest(args.promote.read_bytes()) if args.promote else None,
        "rollback": args.rollback,
    }


def transition(ledger, args):
    io = search_accounting.io()
    root = search_accounting.enrollment_root(ledger)
    folder = root / component(args.study)
    check(
        (folder / "enrollment.json").is_file(),
        "search must be enrolled before opening its first stage",
    )
    with io.writer_lock(root / "registry.lock"):
        enrollment = parse((folder / "enrollment.json").read_bytes())
        plan = enrollment.get("stage_transitions")
        if not plan and args.decide and "fixed_tree" in enrollment:
            from recipe_lab.search import fixed_root  # noqa: PLC0415

            return fixed_root.decide(ledger, folder, enrollment)
        check(plan, "fixed-root search does not allow stage transitions")
        events = history(folder, enrollment)
        summary = status(folder, enrollment, events)
        if args.decide:
            return decide(ledger, folder, enrollment, events)
        if not (args.parent or args.promote or args.rollback):
            return summary
        prev = args.from_stage
        request = _args_identity(args, prev)
        if events and events[-1]["request"] == request:
            return summary
        check(
            not (
                ledger.path.parent
                / "search-studies"
                / enrollment["study"]
                / "freeze.json"
            ).exists(),
            "search selections are already frozen",
        )
        check(
            not summary["open_slots"],
            "close the active trial before a stage transition",
        )
        check(prev == summary["stage_sha256"], "active stage changed")
        multi = portfolio.enabled(enrollment)
        source = prev
        if multi and events:
            check(
                not args.rollback, "portfolio reuses original stages through --decide"
            )
            decision = decide(ledger, folder, enrollment, events)
            plan_next = summary["parent_search"]["prepare"]
            check(
                decision.get("status") == "prepare_parent"
                and plan_next
                and args.promote
                and digest(args.promote.read_bytes()) == plan_next["card_sha256"],
                "portfolio requires the recommended expansion from --decide",
            )
            source = plan_next["source_stage_sha256"]
        if args.rollback:
            earlier = _rollback(events, sha(args.rollback))
            check(
                not args.parent
                and not args.promote
                and not args.signal_evidence
                and not args.edit_space,
                "rollback restores the ancestor's frozen inputs",
            )
            stage = {
                k: earlier[k]
                for k in ("parent", "tree_sha256", "evidence", "candidates", "inputs")
            }
            stage.update(
                kind="rollback",
                ancestor=earlier.get("ancestor"),
                best=summary["best"],
                restored_stage=earlier.get("restored_stage", earlier["stage_sha256"]),
            )
        else:
            check(
                args.parent and args.fast and args.signal_evidence,
                "supply parent, fast model and signal evidence",
            )
            if events:
                check(
                    args.fast == events[0]["inputs"]["fast"],
                    "fast model differs from the initial stage",
                )
            check(
                bool(prev) == bool(args.promote),
                "a new parent requires a promotion card",
            )
            promotion = (
                _promote(ledger, args.promote, source, enrollment, folder)
                if args.promote
                else None
            )
            parent = ledger.measure(args.parent)
            if multi:
                check(
                    (promotion or args.parent == plan["initial_parent"])
                    and parent["cases"].keys() == plan["development_controls"].keys(),
                    "portfolio needs the enrolled starting measurement and complete development cohort",
                )
            expected = (
                promotion["candidate_sha256"]
                if promotion
                else plan["initial_config_sha256"]
            )
            check(
                parent["split"] == "dev" and parent["config_sha256"] == expected,
                "stage requires measured development prefixes from the approved policy",
            )
            check(
                parent["cases"]
                and all(
                    plan["development_controls"].get(t) == fingerprint(c["controls"])
                    for t, c in parent["cases"].items()
                ),
                "stage prefix tasks or controls outside frozen development split",
            )
            if prev and plan["declared_initial_space"]:
                check(
                    args.edit_space, "declare the allowed edits for the promoted parent"
                )
            check(
                not any(e["parent"]["config_sha256"] == expected for e in events),
                "configuration cycle in stage promotion",
            )
            cards = list(
                dict.fromkeys(
                    [*args.schedule_card, *([args.promote] if args.promote else [])]
                )
            )
            tree = search_tree.build(
                ledger,
                args.parent,
                fast=args.fast,
                signal_evidence=args.signal_evidence,
                edit_spaces=args.edit_space,
                cards=cards,
                acceptance_baselines=enrollment.get("baselines"),
                balance_quality=enrollment.get("portfolio_revision")
                == portfolio.REVISION,
                include_trial_prefixes=False,
            )
            search_tree.require_sufficient_evidence(tree)
            check(
                (tree["evidence"].get("exposure") or {}).get("sufficient") is True,
                "stage needs replayable prefixes for this parent",
            )
            visited = {e["parent"]["config_sha256"] for e in events}
            candidates = {k: v for k, v in _indices(tree).items() if v not in visited}
            allowed = None
            if not prev and plan["declared_initial_space"]:
                allowed = set(enrollment["eligible_candidates"])
                candidates = {k: v for k, v in candidates.items() if v in allowed}
            profile = {"measurement": args.parent, "config_sha256": expected}
            best = summary["best"]
            if (
                promotion
                and promotion["rank"] is not None
                and (
                    "ranking" not in enrollment
                    or promotion["study"] == best.get("study")
                )
                and (
                    best["rank"] is None
                    or (
                        best.get("origin") != "initial_parent"
                        and promotion["rank"] >= best["rank"]
                    )
                )
            ):
                best = {**profile, "rank": promotion["rank"]}
                if "initial_assessment" in enrollment:
                    best.update(origin="trial", study=promotion["study"])
            attempts = _paid_prefixes(ledger, enrollment, folder, events, parent)
            if multi and promotion:
                check(
                    len(attempts) + summary["minimum_trial_episodes"]
                    <= summary["remaining_episodes"],
                    "reuse paid prefixes to leave budget for a portfolio trial",
                )
            check(
                len(attempts) <= summary["remaining_episodes"],
                "new prefix executions exceed the remaining search budget",
            )
            diagnostics = coverage.summarize(
                tree, parent, args.signal_evidence, candidates, allowed=allowed
            )
            comparison = behavior_history.compare(
                ledger,
                events,
                trial_receipts(folder, enrollment)[0],
                parent,
                args.signal_evidence,
                getattr(args, "replay_bin", None),
                candidates.values(),
                prior=enrollment.get("exploration_history", ()),
            )
            stage = {
                "kind": "promotion" if promotion else "initial",
                "parent": profile,
                "ancestor": source,
                "best": best,
                "promotion": promotion,
                "tree_sha256": digest(
                    json.dumps(tree, sort_keys=True, ensure_ascii=False).encode()
                ),
                "evidence": {
                    **tree["evidence"],
                    "coverage": diagnostics,
                    "behavior_history": comparison,
                },
                "inputs": {
                    "fast": args.fast,
                    "packet": _pinned(args.signal_evidence),
                    "spaces": [_pinned(p) for p in args.edit_space],
                    "release_cards": [_pinned(p) for p in cards],
                },
                "candidates": candidates,
                "new_prefix_attempts": attempts,
            }
            if multi and events:
                stage["parent_history"] = {
                    old["stage_sha256"]: behavior_history.compare(
                        ledger,
                        [*events, stage],
                        trial_receipts(folder, enrollment)[0],
                        ledger.measure(old["parent"]["measurement"]),
                        _read_pin(old["inputs"]["packet"]),
                        getattr(args, "replay_bin", None),
                        old["candidates"].values(),
                        previous=_comparison(events, old),
                        prior=enrollment.get("exploration_history", ()),
                    )
                    for old in events
                }
        row = {
            **stage,
            "schema": "recipe-lab-search-stage-v1",
            "enrollment": enrollment["enrollment"],
            "previous": prev,
            "request": request,
        }
        key = fingerprint(row)
        path = folder / "stages" / f"{len(events):06d}-{key}" / "stage.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        io.publish_config(path, canonical(row) + "\n")
        return status(folder, enrollment, [*events, {**row, "stage_sha256": key}])


def _rollback(events, target):
    by_id = {e["stage_sha256"]: e for e in events}
    current = events[-1].get("ancestor") if events else None
    while current:
        stage = by_id[current]
        if current == target:
            return stage
        current = stage.get("ancestor")
    raise ValueError("rollback target must be an ancestor of the active stage")


def validate_trial(folder, enrollment, stage, binding, prior):
    events = history(folder, enrollment)
    check(
        events and binding,
        "staged search requires a current search_stage_sha256 on a v3 schedule card",
    )
    key, class_id, mode = binding[:3]
    selected = next((e for e in events if e["stage_sha256"] == key), None)
    expected = prior["stage_sha256"] if prior else events[-1]["stage_sha256"]
    if not prior and portfolio.enabled(enrollment):
        head = (binding[3].get("parent_search") or {}).get("head_stage_sha256")
        check(head == events[-1]["stage_sha256"], "trial names a stale portfolio head")
        # The global decision is reproduced before any new card is registered.
        expected = key
    if not prior and mode == "MEASURE":
        source = (binding[3].get("measurement") or {}).get("confirmation_of")
        if source:
            row = trial_receipts(folder, enrollment)[0].get(source)
            check(
                row and enrollment.get("stability", {}).get("confirmation_trials"),
                "unregistered confirmation",
            )
            expected = row["stage_sha256"]
    check(
        selected and key == expected,
        "trial names a stale stage",
    )
    check(
        stage["parent_measurement"] == selected["parent"]["measurement"]
        and stage["parent_config_sha256"] == selected["parent"]["config_sha256"],
        "trial uses a different stage parent",
    )
    check(
        all(
            enrollment["stage_transitions"]["development_controls"].get(t) == h
            for t, h in stage["controls_sha256"].items()
        ),
        "trial tasks or controls outside frozen development split",
    )
    return selected, events, class_id, mode


def trial_cohort(stage):
    return {
        k: v
        for k, v in stage.items()
        if k not in ("parent_measurement", "parent_config_sha256")
    }


def check_signature_scope(stage, report):
    if report.get("schema") in {
        "recipe-lab-window-signature-v1",
        "recipe-lab-edit-signature-v1",
    }:
        check(
            report["prefixes"] == stage["parent"]["measurement"],
            "signature uses different stage prefixes",
        )
        if report["schema"] == "recipe-lab-edit-signature-v1":
            check(
                report["signal_evidence_sha256"] == stage["inputs"]["packet"]["sha256"],
                "signature uses a different stage signal packet",
            )


def minimum_trial_episodes(repeats, tasks=2, *, enrollment=None):
    """Charge only the physical assignments required by this enrollment."""
    if (enrollment or {}).get("parent_evaluation") == "reuse_verified":
        check(repeats == 1, "multiple repeats require parent_evaluation=fresh_paired")
        return tasks
    return 2 * tasks * repeats


def fixed_best(folder, enrollment, method):
    closed, _ = trial_receipts(folder, enrollment, method)
    path = folder / "stage.json"
    cohort = parse(path.read_bytes()) if path.is_file() else {}
    best, _ = _selection(enrollment, {}, closed, cohort)
    return best


def freeze_method(folder, enrollment, policy):
    events = history(folder, enrollment)
    current = status(folder, enrollment, events)
    best = current["best"]
    check(
        best["config_sha256"] == policy,
        "freeze the best verified staged policy",
    )
    attempts = [a for e in events for a in e.get("new_prefix_attempts", [])]
    return {
        "stage_sha256": events[-1]["stage_sha256"] if events else None,
        "stage_count": len(events),
        "best": best,
        **{
            key: current[key]
            for key in (
                "selection_status",
                "initial_assessment",
                "incumbent_comparison",
                "incumbent_assessment",
                "stability",
                "parent_search",
            )
            if key in current
        },
        "prefix_episodes": len(attempts),
        "prefix_usage": execution_usage.summarize(attempts),
    }
