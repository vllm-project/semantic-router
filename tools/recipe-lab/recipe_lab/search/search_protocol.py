"""Read-only enrollment check for an equal-budget comparison of recipe search methods."""

from pathlib import Path

import yaml

from recipe_lab.actions import projection_action
from recipe_lab.actions.window_action import (
    apply_window,
    load_space,
    space_mapping,
    window_bounds,
)
from recipe_lab.core.loop_evidence import (
    check,
    component,
    digest,
    pinned_file,
    require_isolated,
    sha,
)
from recipe_lab.core.routing_semantics import strategy
from recipe_lab.evidence import recovery
from recipe_lab.evidence.schedule import canonical, parse
from recipe_lab.evidence.signature import prefix_receipts, task_signature
from recipe_lab.planning.planning_space import native_edits, window_targets
from recipe_lab.planning.target_dev import prompt_identities
from recipe_lab.search import (
    baselines,
    parent_comparison,
    qualification,
    ranking,
    stability,
)
from recipe_lab.search.parameter_space import ACTION_FAMILY, priority_order
from recipe_lab.search.parameter_space import edit_class as _class_id

METHODS = ["existing_skill", "random", "guided"]
METHODS_V2 = ["existing_skill", "random", "guided", "tree_guided"]
BASE_FIELDS = {
    "schema",
    "study",
    "based_on",
    "prefixes",
    "space",
    "space_sha256",
    "seed",
    "budget",
    "split_plans",
}
V2_FIELDS = (BASE_FIELDS - {"space", "space_sha256"}) | {
    "methods",
    "tree",
    "action_spaces",
}


def add_arguments(parser):
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument(
        "--schedule-card",
        type=Path,
        action="append",
        default=[],
        help="completed development schedule releasing an assigned prefix",
    )
    parser.add_argument(
        "--target-prefixes",
        action="append",
        default=[],
        metavar="DEV_MEASUREMENT",
        help="verified prefix measurement from the allocated development tasks (repeatable)",
    )
    parser.add_argument(
        "--candidate-trials-per-method",
        type=int,
        help="number of distinct candidate configurations each method may try",
    )
    parser.add_argument(
        "--target-dev-manifest",
        type=Path,
        help="frozen development instructions and the solver's prompt template",
    )
    parser.add_argument(
        "--target-dev-manifest-sha256",
        help="manifest digest from the independent development packet export",
    )


def split_checks(protocol, folder, methods=None):
    refs = protocol["split_plans"]
    methods = list(methods or METHODS)
    expected_schema = (
        "recipe-lab-search-split-v2"
        if protocol.get("schema")
        in ("recipe-lab-search-preflight-v2", "recipe-lab-search-preflight-v3")
        else "recipe-lab-search-split-v1"
    )
    check(
        isinstance(refs, dict) and set(refs) == {"dev", "holdout"},
        "declare both split plan slots",
    )
    identities, ids_by_split, blockers = {}, {}, []
    for split in ("dev", "holdout"):
        ref = refs[split]
        if ref is None:
            blockers.append(f"needs_independent_{split}_plan")
            identities[split] = None
            ids_by_split[split] = set()
            continue
        check(
            isinstance(ref, dict) and set(ref) == {"file", "sha256"},
            "invalid split plan reference",
        )
        plan = parse(pinned_file(folder, ref["file"], ref["sha256"]))
        check(
            isinstance(plan, dict)
            and set(plan)
            == {"schema", "study", "split", "methods", "instruction_sha256"},
            "expected split allocation metadata only",
        )
        check(
            plan["schema"] == expected_schema
            and plan["study"] == protocol["study"]
            and plan["split"] == split
            and plan["methods"] == methods,
            "incompatible split allocation",
        )
        ids = plan["instruction_sha256"]
        check(
            isinstance(ids, list)
            and ids
            and all(sha(i) for i in ids)
            and len(set(ids)) == len(ids),
            "invalid or duplicated task fingerprints",
        )
        check(
            not set(ids).intersection(ids_by_split.get("dev", set())),
            "holdout overlaps allocated development",
        )
        ids_by_split[split] = set(ids)
        identities[split] = {"sha256": ref["sha256"], "tasks": len(ids)}
    return identities, ids_by_split, blockers


def instruction_ids(row):
    ids = {
        name: sha(case["controls"]["case"]["instruction_sha256"])
        for name, case in row["cases"].items()
    }
    check(
        ids and len(set(ids.values())) == len(ids), "duplicate or missing task identity"
    )
    return ids


def confirm_task_manifest(row, declared, prompt_map, identity_binding):
    files = [Path(f) for f in row["evidence"] if Path(f).name == "frozen.json"]
    check(len(files) == 1, "expected one frozen task manifest")
    raw = files[0].read_bytes()
    check(digest(raw) == row["evidence"][str(files[0])], "frozen task manifest changed")
    packet = parse(raw)
    check(
        packet.get("split", "dev") == "dev", "frozen packet is not development evidence"
    )
    check(
        {name: item["instruction_sha256"] for name, item in packet["cases"].items()}
        == declared,
        "prefix tasks differ from frozen task manifest",
    )
    if prompt_map:
        check(
            packet.get("split") == "dev"
            and packet.get("solver_files", {}).get(
                identity_binding.get("template_file", "prompt-template.txt")
            )
            == identity_binding["template_sha256"],
            "solver template differs from frozen development measurement",
        )
        if identity_binding["method"] == "swe_solver_template":
            for name, observed in declared.items():
                check(
                    packet["cases"][name].get("repo") == prompt_map[observed]["repo"],
                    "repo differs from frozen development measurement",
                )


def _space_fast(space, strong):
    if space.get("schema") == "recipe-lab-tool-space-v1":
        return space["fast"]
    models = space.get("allowed_models")
    if isinstance(models, list):
        remaining = [model for model in models if model != strong]
        if len(remaining) == 1:
            return remaining[0]
    return strong


def action_space_classes(doc, base, entries, folder):
    """Resolve pinned action spaces and enumerate their behavior classes."""
    actions, qualified, excluded, blockers = {}, [], [], []
    owners, sites = {}, {}
    for entry in entries:
        raw = pinned_file(folder, entry["file"], entry["sha256"])
        space = space_mapping(raw)
        action = space.get("action")
        family = ACTION_FAMILY.get(action)
        check(family is not None, "unsupported action space")
        check(
            space.get("base_config_sha256") == base["config_sha256"]
            and space.get("public_model") == base["public_model"]
            and space.get("recipe") == base["recipe"],
            "action space does not bind this parent configuration and public model",
        )
        reference = entry["qualification"]
        record = parse(pinned_file(folder, reference["file"], reference["sha256"]))
        qualification.validate(record)
        check(
            record["space_sha256"] == entry["sha256"],
            "qualification pins another action space",
        )
        check(
            record["family"] == family,
            "qualification family differs from the action space",
        )
        gate = qualification.status(record, expected_parent=base["config_sha256"])
        row = {
            "file": entry["file"],
            "sha256": entry["sha256"],
            "family": family,
            "qualification_sha256": reference["sha256"],
            "pilot_episodes": (record.get("headroom") or {}).get("episodes"),
        }
        if not gate["qualified"]:
            excluded.append({**row, "reasons": gate["reasons"]})
            continue
        boundaries = (
            projection_action.targets(require_isolated(doc, base["public_model"]))
            if family == "projection"
            else ()
        )
        windows = (
            list(
                window_targets(
                    doc,
                    require_isolated(doc, base["public_model"]),
                    base["public_model"],
                )
            )
            if family == "trigger"
            else ()
        )
        fast = _space_fast(space, base["strong_model"])
        found = 0
        for candidate, changed in native_edits(
            doc,
            raw,
            base_sha=base["config_sha256"],
            public_model=base["public_model"],
            strong=base["strong_model"],
            fast=fast,
        ):
            edit = candidate.get("edit") or {}
            kind = ACTION_FAMILY[edit.get("action")]
            class_id = _class_id(kind, edit, boundaries, windows)
            if class_id in actions:
                if owners[class_id] == entry["sha256"]:
                    continue
                blockers.append("duplicate_action_space_class")
                continue
            actions[class_id] = {
                "class_id": class_id,
                "family": kind,
                "config_sha256": digest(
                    yaml.safe_dump(
                        changed, sort_keys=False, allow_unicode=True
                    ).encode()
                ),
                "parent": False,
                "space_sha256": entry["sha256"],
            }
            owners[class_id] = entry["sha256"]
            found += 1
        qualified.append({**row, "classes": found})
        if action == "tool_result_window_upper":
            window = load_space(raw)
            key = tuple(window[k] for k in ("decision", "lower_signal", "upper_signal"))
            site = sites.setdefault(key, window)
            site["allowed_upper"] = sorted(
                set(site["allowed_upper"]) | set(window["allowed_upper"])
            )
    return {
        "actions": [actions[class_id] for class_id in sorted(actions)],
        "qualified": qualified,
        "excluded": excluded,
        "blockers": blockers,
        "windows": list(sites.values()),
        "space_sha256": digest(
            canonical([entry["sha256"] for entry in entries]).encode()
        ),
        "qualified_space_sha256": digest(
            canonical([row["sha256"] for row in qualified]).encode()
        ),
    }


def priority_aliases(doc, base, actions):
    """Pin rank-only aliases to one audited configuration for this parent."""
    if not any(a["family"] == "priority" for a in actions):
        return {}
    recipe = require_isolated(doc, base["public_model"])
    if strategy(recipe, doc) != "priority":
        return {}
    ranks = {lane["name"]: lane.get("priority", 0) for lane in recipe["decisions"]}
    if len(set(ranks.values())) != len(recipe["decisions"]):
        return {}
    representatives = {
        tuple(sorted(ranks, key=ranks.get, reverse=True)): base["config_sha256"]
    }
    aliases = {}
    for action in sorted(actions, key=lambda a: a["class_id"]):
        order = priority_order(action, ranks)
        if order:
            key = action["config_sha256"]
            representative = representatives.setdefault(order, key)
            if representative != key:
                aliases[key] = representative
    return aliases


def class_report(reports, actions, seed, aliases=None):
    """Use one observed non-parent representative per window site and behavior."""
    coverage = reports[0] if reports else empty_report()
    redundant = {
        row["config_sha256"]
        for report in reports
        for row in report["actions"]
        if row["upper"] not in report["shared_class_representatives"]
    }
    redundant.update(aliases or {})
    representatives = sorted(
        action["class_id"]
        for action in actions
        if action["config_sha256"] not in redundant
    )
    return {
        "actions": actions,
        **({"priority_aliases": aliases} if aliases else {}),
        "observed_equivalence_classes": {
            (key if len(reports) == 1 else f"{index}:{key}"): bounds
            for index, report in enumerate(reports)
            for key, bounds in report["observed_equivalence_classes"].items()
        },
        "distinct_new_classes": len(representatives),
        "coverage_by_task": coverage.get("coverage_by_task") or {},
        "prefix_receipt_sha256": coverage.get("prefix_receipt_sha256") or {},
        "shared_class_representatives": representatives,
        "random_class_order": sorted(
            representatives,
            key=lambda class_id: digest(canonical([seed, class_id]).encode()),
        ),
    }


def empty_report():
    return {
        "actions": [],
        "observed_equivalence_classes": {},
        "distinct_new_classes": 0,
        "coverage_by_task": {},
        "prefix_receipt_sha256": {},
        "shared_class_representatives": [],
        "random_class_order": [],
    }


def check_concurrency(measurement, width):
    """A legacy receipt without a batch width cannot establish a parallel baseline."""
    for case in measurement["cases"].values():
        actual = case["controls"].get("concurrency", 1)
        check(
            type(actual) is int and actual == width,
            "max_concurrency differs from frozen development controls",
        )


def preflight(ledger, args, *, exploration=None):
    from recipe_lab.loop import (  # noqa: PLC0415
        baseline_config,
        check_visible,
        comparable,
        released_assignments,
        same_deployment,
        verify,
    )

    raw = args.protocol.read_bytes()
    protocol = parse(raw)
    schema = protocol.get("schema") if isinstance(protocol, dict) else None
    configurable = schema == "recipe-lab-search-preflight-v3"
    check(
        isinstance(protocol, dict)
        and (
            (
                schema == "recipe-lab-search-preflight-v1"
                and set(protocol) == BASE_FIELDS
            )
            or (
                schema == "recipe-lab-search-preflight-v2"
                and set(protocol) - {"wiring_only"} == V2_FIELDS
            )
            or (
                configurable
                and set(protocol)
                - {
                    "wiring_only",
                    "baselines",
                    "objectives",
                    "ranking",
                    "stability",
                    "parent_selection",
                    "promotion",
                    "recovery",
                    "stage_transitions",
                    "protected_tasks",
                    "parent_evaluation",
                    "max_concurrency",
                }
                == V2_FIELDS
            )
        ),
        "invalid preflight protocol fields",
    )
    check(
        schema
        in (
            "recipe-lab-search-preflight-v1",
            "recipe-lab-search-preflight-v2",
            "recipe-lab-search-preflight-v3",
        ),
        "unknown search protocol",
    )
    protected = protocol.get("protected_tasks", [])
    check(
        isinstance(protected, list)
        and all(isinstance(task, str) and task.strip() for task in protected)
        and len(set(protected)) == len(protected),
        "protected_tasks must list distinct development task names",
    )
    staged = protocol.get("stage_transitions", False)
    check(
        type(protocol.get("wiring_only", False)) is bool, "wiring_only must be boolean"
    )
    check(type(staged) is bool, "stage_transitions must be boolean")
    if "parent_selection" in protocol:
        check(
            staged and protocol["parent_selection"] == "portfolio",
            "parent_selection requires a staged portfolio search",
        )
        # Use the same task evidence for direct comparisons and final ranking.
        protocol.setdefault("stability", {})
    check(
        protocol.get("parent_evaluation", "reuse_verified")
        in ("reuse_verified", "fresh_paired"),
        "parent_evaluation must be reuse_verified or fresh_paired",
    )
    width = protocol.get("max_concurrency", 1)
    check(
        type(width) is int and width > 0, "max_concurrency must be a positive integer"
    )
    check(
        width == 1
        or protocol.get("parent_evaluation", "reuse_verified") == "reuse_verified",
        "parallel assignment requires parent_evaluation=reuse_verified",
    )
    if schema == "recipe-lab-search-preflight-v1":
        methods = list(METHODS)
    else:
        spaces = protocol["action_spaces"]
        check(
            isinstance(spaces, list)
            and (spaces or staged)
            and all(
                isinstance(space, dict)
                and set(space) == {"file", "sha256", "qualification"}
                and isinstance(space["qualification"], dict)
                and set(space["qualification"]) == {"file", "sha256"}
                for space in spaces
            ),
            "declare pinned action spaces with their qualifications",
        )
        methods = protocol["methods"]
        check(
            isinstance(methods, list)
            and len(methods) == len(set(methods))
            and methods
            and all(name in METHODS_V2 for name in methods),
            "declare unique v2 search methods",
        )
        check(
            (
                methods == ["tree_guided"]
                if staged
                else "tree_guided" in methods
                and any(
                    name in ("existing_skill", "random", "guided") for name in methods
                )
            ),
            "v2 needs tree_guided and at least one control method",
        )
    component(protocol["study"])
    seed, budget = protocol["seed"], protocol["budget"]
    trials = getattr(args, "candidate_trials_per_method", None)
    check(type(seed) is int and seed >= 0, "a nonnegative integer seed is required")
    check(
        trials is None or (type(trials) is int and trials > 0),
        "candidate trials per method must be a positive integer",
    )
    check(
        isinstance(budget, dict)
        and set(budget) == {"episodes", "proposal_model_tokens"}
        and type(budget["episodes"]) is int
        and budget["episodes"] > 0
        and type(budget["proposal_model_tokens"]) is int
        and budget["proposal_model_tokens"] >= (0 if configurable else 1),
        "declare a positive integer episode budget and an integer proposer-token budget "
        "(v3 allows zero for a search without model proposals)",
    )
    checks = (
        ledger.measure(protocol["based_on"]),
        ledger.measure(protocol["prefixes"]),
    )
    base, prefixes = checks
    check(
        base["split"] == prefixes["split"] == "dev",
        "preflight requires development measurements",
    )
    tree_sha = None
    if schema != "recipe-lab-search-preflight-v1" and protocol["tree"] is not None:
        ref = protocol["tree"]
        check(
            isinstance(ref, dict) and set(ref) == {"file", "sha256"},
            "invalid frozen tree reference",
        )
        tree = parse(pinned_file(args.protocol.parent, ref["file"], ref["sha256"]))
        check(
            isinstance(tree, dict) and isinstance(tree.get("root"), dict),
            "invalid frozen tree",
        )
        tree_sha = ref["sha256"]
    allocations, ids, plan_blockers = split_checks(
        protocol, args.protocol.parent, methods=methods
    )
    known = set(instruction_ids(base).values()) | set(
        instruction_ids(prefixes).values()
    )
    targets = [ledger.measure(ref) for ref in getattr(args, "target_prefixes", [])]
    if configurable:
        for row in [base, *targets]:
            check_concurrency(row, width)
    check(
        not known.intersection(ids["holdout"]), "holdout overlaps observed development"
    )
    check(
        all(row["split"] == "dev" for row in targets),
        "target prefixes require development measurements",
    )
    manifest = getattr(args, "target_dev_manifest", None)
    manifest_sha = getattr(args, "target_dev_manifest_sha256", None)
    check(
        (manifest is None) == (manifest_sha is None) and (manifest is None or targets),
        "supply target prefixes and both development manifest arguments together",
    )
    prompt_map, identity_binding = {}, {"method": "same_instruction_sha256"}
    if manifest is not None:
        prompt_map, identity_binding = prompt_identities(
            manifest, manifest_sha, protocol["study"], ids["dev"]
        )
    if not targets:
        check(
            not known.intersection(ids["dev"]),
            "split overlaps observed development; supply target prefixes to check the allocated dev tasks",
        )
    target_tasks = {}
    for row in targets:
        check(
            row["config_sha256"] == base["config_sha256"],
            "target prefixes must originate from the frozen parent configuration",
        )
        names = instruction_ids(row)
        if prompt_map:
            check(
                set(names.values()) <= prompt_map.keys(),
                "solver prompt outside frozen development manifest",
            )
        mapped = {
            name: prompt_map[fp]["raw"] if prompt_map else fp
            for name, fp in names.items()
        }
        claimed = set(mapped.values())
        check(
            claimed <= ids["dev"],
            "target prefixes must belong to the frozen development allocation",
        )
        check(
            not target_tasks.keys() & claimed,
            "duplicate target development prefix task",
        )
        target_tasks.update(
            {
                identity: {
                    "task": name,
                    "measurement": row["record_id"],
                    "observed_instruction_sha256": names[name],
                }
                for name, identity in mapped.items()
            }
        )
    check(
        len({r["task"] for r in target_tasks.values()}) == len(target_tasks),
        "ambiguous development task names across target packets",
    )
    # Check all declared task identities before opening any episode or request logs.
    released = released_assignments(ledger, getattr(args, "schedule_card", []))
    check_visible([base, prefixes, *targets], released)
    for row in targets:
        confirm_task_manifest(row, instruction_ids(row), prompt_map, identity_binding)
    verify(base)
    if prefixes["record_id"] != base["record_id"]:
        verify(prefixes)
    comparable(base, prefixes)
    doc = baseline_config(base)
    class_actions = None
    report_blockers = []
    if schema == "recipe-lab-search-preflight-v1":
        window = load_space(
            pinned_file(
                args.protocol.parent, protocol["space"], protocol["space_sha256"]
            )
        )
        check(
            window["public_model"] == base["public_model"]
            and window["base_config_sha256"] == base["config_sha256"],
            "space differs from the predeclared parent",
        )
        windows = [window]
        allowed_upper = window["allowed_upper"]
        space_sha256 = protocol["space_sha256"]
        space_rows = None
    else:
        declared = action_space_classes(
            doc, base, protocol["action_spaces"], args.protocol.parent
        )
        class_actions = declared["actions"]
        aliases = priority_aliases(doc, base, class_actions)
        windows = declared["windows"]
        allowed_upper = None
        space_sha256 = declared["space_sha256"]
        report_blockers = list(declared["blockers"])
        if declared["excluded"]:
            report_blockers.append("excluded_action_space")
        space_rows = {
            "qualified_action_spaces": declared["qualified"],
            "excluded_action_spaces": declared["excluded"],
            "qualified_space_sha256": declared["qualified_space_sha256"],
        }

    def observed_classes(traces):
        reports = [action_report(base, doc, site, traces, seed) for site in windows]
        return (
            class_report(reports, class_actions, seed, aliases)
            if class_actions is not None
            else reports[0]
        )

    historical = observed_classes(list(prefix_receipts(prefixes)) if windows else [])
    active = historical
    comparison_source = "historical_prefixes"
    target_report = {"status": "not_checked"}
    blockers = [*report_blockers, *plan_blockers]
    target_observed = False
    if targets:
        traces = []
        for row in targets:
            verify(row)
            same_deployment(base, row)
            names = instruction_ids(row)
            traces.extend(
                (prompt_map[names[t]]["raw"] if prompt_map else names[t], data, fp)
                for t, data, fp in prefix_receipts(row)
            )
        active = observed_classes(traces)
        comparison_source = "target_dev_prefixes"
        check(
            set(protected) <= {r["task"] for r in target_tasks.values()},
            "protected task outside development allocation",
        )
        missing = ids["dev"] - target_tasks.keys()
        if missing:
            blockers.append("missing_target_development_tasks")
        unobserved = []
        if windows:
            unobserved = [
                t for t, c in active["coverage_by_task"].items() if not c["observed"]
            ]
            if unobserved:
                blockers.append("unobservable_target_development_task")
        target_observed = not missing and not unobserved
        target_report = {
            "status": "checked",
            "tasks_by_instruction": target_tasks,
            "identity_binding": identity_binding,
            "missing_instruction_sha256": sorted(missing),
            **active,
        }
    adaptive = protocol.get("stage_transitions") is True
    if not adaptive and active["distinct_new_classes"] < 2:  # noqa: PLR2004
        blockers.insert(0, "insufficient_distinguishable_new_actions")
    remaining_classes = None
    selection_headroom = "unknown"
    if target_observed and trials is not None:
        remaining_classes = max(0, active["distinct_new_classes"] - trials)
        selection_headroom = "non_exhaustive" if remaining_classes else "exhaustive"
        if not remaining_classes and not adaptive:
            blockers.append("candidate_trials_cover_all_distinguishable_new_actions")
    status = "target_actions_distinguished" if targets else "protocol_ready"
    declared = {}
    if configurable:
        declared["baselines"] = baselines.resolve(
            ledger,
            protocol,
            base,
            methods,
            released,
            ids["holdout"],
            folder=args.protocol.parent,
        )
        if "recovery" in protocol:
            check(
                staged
                and protocol.get("parent_evaluation", "reuse_verified")
                == "reuse_verified",
                "recovery requires a staged search with verified parent reuse",
            )
            declared["recovery"] = recovery.resolve(protocol["recovery"])
        policy = ranking.resolve(protocol, declared["baselines"])
        if policy:
            declared["ranking"] = policy
        if "promotion" in protocol:
            check(
                policy and protocol.get("parent_selection") == "portfolio",
                "promotion requires a ranked staged portfolio",
            )
            declared["promotion"] = parent_comparison.resolve(
                protocol["promotion"], declared["baselines"]
            )
        if "stability" in protocol:
            check(
                staged
                and policy
                and protocol.get("parent_evaluation", "reuse_verified")
                == "reuse_verified",
                "stability requires ranked staged search with verified parent reuse",
            )
            if "parent_selection" in protocol:
                check(
                    not targets
                    or (
                        all(
                            t["measurement"] == base["record_id"]
                            for t in target_tasks.values()
                        )
                        and {t["task"] for t in target_tasks.values()}
                        == base["cases"].keys()
                    ),
                    "portfolio requires the complete initial development measurement",
                )
                declared["parent_selection"] = protocol["parent_selection"]
            declared["stability"] = stability.resolve(
                ledger,
                protocol,
                declared["baselines"],
                trials,
                base,
                exploration=exploration,
            )
    return {
        "schema": "recipe-lab-search-preflight-report-v2",
        **({"max_concurrency": width} if "max_concurrency" in protocol else {}),
        # Preserve the preflight digest of protocols predating this option.
        **(
            {"parent_evaluation": protocol["parent_evaluation"]}
            if "parent_evaluation" in protocol
            else {}
        ),
        **({"stage_transitions": True} if staged else {}),
        **({"wiring_only": True} if protocol.get("wiring_only") else {}),
        **({"protected_tasks": protected} if protected else {}),
        **declared,
        "study": protocol["study"],
        "protocol_sha256": digest(raw),
        "status": "insufficient" if blockers else status,
        "blockers": blockers,
        "based_on": base["record_id"],
        "prefixes": prefixes["record_id"],
        "space_sha256": space_sha256,
        "allowed_upper": allowed_upper,
        **(space_rows or {}),
        **{
            k: v
            for k, v in historical.items()
            if k not in {"shared_class_representatives", "random_class_order"}
        },
        "target_development": target_report,
        "comparison": {
            "methods": methods,
            "shared_budget_per_method": budget,
            "split_plans": allocations,
            **(
                {"tree_sha256": tree_sha}
                if schema != "recipe-lab-search-preflight-v1"
                else {}
            ),
            "class_representative_source": comparison_source,
            "candidate_trials_per_method": trials,
            "target_selection_headroom": selection_headroom,
            "target_new_classes_beyond_trials": remaining_classes,
            "shared_class_representatives": active["shared_class_representatives"],
            "random_seed": seed,
            "random_class_order": active["random_class_order"],
            "sampling_rule": (
                "order one representative per changed observed class by "
                "SHA-256 of [seed, upper]"
                if schema == "recipe-lab-search-preflight-v1"
                else "order one representative per declared class by "
                "SHA-256 of [seed, class_id]"
            ),
        },
        "native_grader_qualification": "not_assessed",
        "paid_search_authorized": None,
        "search_executed": False,
        "scope": "Fixed-prefix predicate coverage. The top-level signatures describe the protocol's historical prefix record. Target signatures use only supplied records matched to the frozen dev allocation. Whole-task performance, grader qualification and search execution require separate evidence.",
    }


def action_report(base, doc, space, traces, seed):
    lower, current = window_bounds(doc, space)
    hashes, coverage, actions, classes = {}, {}, [], {}
    # The current setting always participates as a reference, even when its
    # no-op value was deliberately excluded from the declared edit domain.
    for upper in sorted({current, *space["allowed_upper"]}):
        cfg_hash = base["config_sha256"]
        if upper != current:
            candidate, _ = apply_window(
                doc,
                space,
                public_model=base["public_model"],
                config_sha256=cfg_hash,
                upper=upper,
            )
            cfg_hash = digest(
                yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True).encode()
            )
        hits = {}
        for task, receipt, fingerprint in traces:
            row = task_signature(
                receipt,
                base["public_model"],
                {"lower": lower, "before_upper": current, "after_upper": upper},
            )
            hashes[task] = fingerprint
            coverage[task] = {
                k: row[k] for k in ("observed", "unknown", "missing_by_reason")
            }
            hits[task] = row["after_hit_calls"]
        sig = digest(canonical(hits).encode())
        actions.append(
            {
                "upper": upper,
                "config_sha256": cfg_hash,
                "observed_predicate_sha256": sig,
                "parent": upper == current,
            }
        )
        classes.setdefault(sig, []).append(upper)
    candidates = [min(bounds) for bounds in classes.values() if current not in bounds]
    permutation = sorted(
        candidates, key=lambda upper: digest(canonical([seed, upper]).encode())
    )
    return {
        "actions": actions,
        "observed_equivalence_classes": classes,
        "distinct_new_classes": len(candidates),
        "coverage_by_task": coverage,
        "prefix_receipt_sha256": hashes,
        "shared_class_representatives": sorted(candidates),
        "random_class_order": permutation,
    }
