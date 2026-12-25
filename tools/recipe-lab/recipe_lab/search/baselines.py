"""Resolve fixed policy controls before search and validate direct-model execution."""

import json
import math
from pathlib import Path

from recipe_lab.core.loop_evidence import (
    check,
    component,
    digest,
    require_isolated,
    sha,
    submission_fields,
)
from recipe_lab.evidence import transport_review
from recipe_lab.evidence.schedule import canonical, episode_ids
from recipe_lab.search import objectives, parent_comparison, portfolio, stability


def _unconditional(rules):
    """Match RuleNode.IsCatchAll at the deployed decision root."""
    if rules is None:
        return True
    if (
        not isinstance(rules, dict)
        or rules.get("type")
        or rules.get("conditions") not in (None, [])
    ):
        return False
    operator = rules.get("operator", "")
    return isinstance(operator, str) and (
        operator.lower() == "and" or (operator == "" and not rules.get("name"))
    )


def direct_settings(doc, public, source):
    recipe = require_isolated(doc, public)
    lanes = recipe.get("decisions") or []
    check(
        recipe.get("strategy") in (None, "priority")
        and len(lanes) == 1
        and _unconditional(lanes[0].get("rules"))
        and lanes[0].get("algorithm", {"type": "static"}) == {"type": "static"},
        "direct_model needs one unconditional static route",
    )
    refs = lanes[0].get("modelRefs") or []
    check(
        len(refs) == 1 and refs[0].get("model") == source["model"],
        "direct_model has multiple or different backends",
    )
    ref = refs[0]
    check(
        set(ref)
        <= {
            "model",
            "use_reasoning",
            "reasoning_effort",
            "reasoning_mode",
            "reasoning_description",
        },
        "unsupported direct_model inference settings",
    )
    # Canonical non-native decision modelRefs default to use_reasoning=false.
    enabled = ref.get("use_reasoning", False)
    check(type(enabled) is bool, "unknown deployed use_reasoning")
    default_mode = "enabled" if enabled else "disabled"
    mode = ref.get("reasoning_mode") or default_mode
    check(
        mode in ({"enabled", "adaptive"} if enabled else {"disabled"}),
        "inconsistent direct_model reasoning mode",
    )
    policy = {
        "model": ref["model"],
        "use_reasoning": enabled,
        "reasoning_mode": mode,
        "reasoning_effort": ref.get("reasoning_effort") or None,
    }
    for key in ("use_reasoning", "reasoning_mode", "reasoning_effort"):
        if key in source:
            check(
                type(source[key]) is type(policy[key]) and source[key] == policy[key],
                f"direct_model {key} differs from deployment",
            )
    return policy


def endpoint_settings(source):
    """Pin a provider identity independently of aliases and gateway defaults."""
    settings = {
        k: source.get(k)
        for k in (
            "model",
            "returned_model",
            "endpoint_sha256",
            "reasoning_mode",
            "reasoning_effort",
        )
    }
    sha(settings["endpoint_sha256"])
    check(
        all(
            isinstance(settings[k], str) and settings[k].strip()
            for k in ("model", "returned_model")
        )
        and settings["reasoning_mode"] in ("default", "enabled", "disabled", "adaptive")
        and (
            settings["reasoning_effort"] is None
            or (
                isinstance(settings["reasoning_effort"], str)
                and settings["reasoning_effort"].strip()
            )
        ),
        "invalid endpoint model or reasoning settings",
    )
    return settings


def direct_receipt(usage, replay, policy):
    """Join the served-model replay by the ID on each observed request."""
    calls = (usage or {}).get("calls")
    if not calls or not usage.get("requests_complete", False):
        return "missing complete request evidence"
    if any(not c.get("model") for c in calls):
        return "missing served model"
    if any(c["model"] != policy["model"] for c in calls):
        return "observed a different backend"
    if "endpoint_sha256" in policy:
        if (
            replay is not None
            or set(usage["source_sha256"]) - {"counters"} != {"native", "provider"}
            or any(c.get("provider") != policy for c in calls)
        ):
            return "missing or mismatched endpoint evidence"
        return None
    if not replay:
        return "missing served reasoning evidence"
    records = {}
    for line in replay.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            return "unreadable served-model replay"
        if not isinstance(row, dict):
            return "unreadable served-model replay"
        key = row.get("id")
        if isinstance(key, str) and key:
            records[key] = row if key not in records else None
    seen = set()
    for call in calls:
        key = call.get("replay_id")
        record = records.get(key)
        if not key or not record or key in seen:
            return "missing unique served-model replay"
        seen.add(key)
        if record.get("selected_model") != policy["model"]:
            return "served-model replay differs from observed backend"
        mode = record.get("reasoning_mode")
        mode = {"on": "enabled", "off": "disabled"}.get(mode, mode)
        if not mode:
            return "missing served reasoning mode"
        if mode != policy["reasoning_mode"] or (
            policy["reasoning_effort"] is not None
            and record.get("reasoning_effort") != policy["reasoning_effort"]
        ):
            return "served reasoning settings differ from deployment"
    return None


def _verify_direct(row, policy):
    files = {
        v: Path(k)
        for k, v in row["evidence"].items()
        if Path(k).name == "router-replay.jsonl"
    }
    requests = 0
    proofs = {}
    for task, case in row["cases"].items():
        usage = case.get("usage") or {}
        sha = usage.get("source_sha256", {}).get("replay")
        raw = files[sha].read_bytes() if sha in files else None
        check(raw is None or digest(raw) == sha, "direct-model replay changed")
        reason = direct_receipt(usage, raw, policy)
        check(reason is None, f"direct_model {task}: {reason}")
        requests += len(usage["calls"])
        proofs[task] = dict(usage["source_sha256"])
    return {"verified_requests": requests, "source_sha256_by_task": proofs}


def _control(ledger, source, measurement):
    if source["kind"] == "provider_endpoint":
        return ledger.measure(measurement, kind="endpoint")
    return ledger.measure(measurement)


def resolve(ledger, protocol, parent, methods, released, reserved, *, folder=None):
    from recipe_lab.loop import baseline_config, check_visible, verify  # noqa: PLC0415

    custom = protocol.get("objectives", {})
    check(
        isinstance(custom, dict) and not set(custom).intersection(objectives.BUILTINS),
        "custom objective names must be unique and distinct from built-ins",
    )
    definitions = {**objectives.BUILTINS, **custom}
    for name in custom:
        component(name)
        objectives.objective(name, definitions)
    specs = protocol.get(
        "baselines",
        [
            {
                "id": "parent",
                "source": {"kind": "initial_parent"},
                "objective": objectives.DEFAULT_OBJECTIVE,
            }
        ],
    )
    check(isinstance(specs, list) and specs, "declare at least one baseline")
    result = {}
    for spec in specs:
        check(
            isinstance(spec, dict)
            and set(spec) - {"transport_review"} == {"id", "source", "objective"},
            "invalid baseline declaration",
        )
        key, source = component(spec["id"]), spec["source"]
        check(
            key not in methods and key not in result, "duplicate baseline or method ID"
        )
        check(
            isinstance(source, dict) and isinstance(source.get("kind"), str),
            "declare a baseline source",
        )
        kind = source["kind"]
        if kind == "initial_parent":
            check(
                set(source) == {"kind"}, "initial_parent uses the initial measurement"
            )
            row = parent
        else:
            fields = {"kind", "measurement"}
            if kind == "direct_model":
                fields |= {
                    "model",
                    "use_reasoning",
                    "reasoning_effort",
                    "reasoning_mode",
                }
                check(
                    isinstance(source.get("model"), str) and source["model"],
                    "direct_model requires a model alias",
                )
            if kind == "provider_endpoint":
                fields.update(endpoint_settings(source))
            check(
                kind in {"direct_model", "provider_endpoint", "frozen_recipe"},
                "unknown baseline source",
            )
            check(
                set(source) <= fields and isinstance(source.get("measurement"), str),
                "baseline requires a pinned development measurement and known source fields",
            )
            row = _control(ledger, source, source["measurement"])
        check(
            row["split"] == "dev"
            and row["public_model"] == parent["public_model"]
            and row["strong_model"] == parent["strong_model"],
            "baseline must belong to the same public development experiment",
        )
        check(
            not any(
                c["controls"]["case"]["instruction_sha256"] in reserved
                for c in row["cases"].values()
            ),
            "baseline overlaps reserved holdout",
        )
        check_visible([row], released)
        verify(row)
        if kind != "provider_endpoint":
            doc = baseline_config(row)
        item = {
            "source": source,
            "measurement": row["record_id"],
            "policy_sha256": row["config_sha256"],
            "public_model": row["public_model"],
            "strong_model": parent["strong_model"],
            "runtime_sha256": sorted(
                {c["active_sha256"] for c in row["cases"].values()}
            ),
            "task_controls_sha256": {
                t: digest(canonical(c["controls"]).encode())
                for t, c in row["cases"].items()
            },
            "objective": objectives.objective(spec["objective"], definitions),
        }
        if kind == "direct_model":
            item["effective_settings"] = direct_settings(
                doc, row["public_model"], source
            )
        if kind == "provider_endpoint":
            check(
                row["config_sha256"] != parent["config_sha256"],
                "endpoint needs its own policy",
            )
            item["effective_settings"] = endpoint_settings(source)
        if "effective_settings" in item:
            item["routing_evidence"] = _verify_direct(row, item["effective_settings"])
        if "transport_review" in spec:
            check(
                kind != "initial_parent"
                and row["config_sha256"] != parent["config_sha256"],
                "only a distinct fixed baseline can use a transport review",
            )
            item["transport_review"] = transport_review.verify(
                folder, spec["transport_review"], parent, row
            )
        result[key] = item
    return result


def measurement_attempts(row, tasks=None):
    return [
        {
            "task": task,
            "repeat": 1,
            "controls_sha256": digest(canonical(case["controls"]).encode()),
            **objectives.time_budget(case["controls"]),
            **submission_fields(case),
            "strict": case["correct"],
            "seconds": case["seconds"],
            "usage": case.get("usage"),
        }
        for task, case in row["cases"].items()
        if tasks is None or task in tasks
    ]


def parent_reference(parent, controls):
    """Read one verified development observation per task, outside the trial ledger."""
    from recipe_lab.loop import verify  # noqa: PLC0415

    check(parent["split"] == "dev", "parent reference requires development evidence")
    verify(parent)
    rows = measurement_attempts(parent, controls)
    check(
        {row["task"]: row["controls_sha256"] for row in rows} == controls,
        "parent reference differs from enrolled development tasks or controls",
    )
    check(
        all(
            type(row["strict"]) is bool
            and type(row["seconds"]) in (int, float)
            and math.isfinite(row["seconds"])
            and row["seconds"] > 0
            for row in rows
        ),
        "parent reference lacks a valid grade or duration",
    )
    return rows


def uses_trial_parent(item, parent_sha):
    return (
        "transport_review" not in item
        and item["policy_sha256"] == parent_sha
        and item["source"]["kind"]
        not in (
            "direct_model",
            "provider_endpoint",
        )
    )


def development_feedback(
    ledger,
    baselines,
    parent,
    candidate,
    parent_cells,
    candidate_sha256,
    *,
    references=None,
):
    """Only comparable development cells contribute. A frozen single run has one repeat."""
    from recipe_lab.loop import verify  # noqa: PLC0415

    tasks = {a["task"] for a in candidate}
    result = {}
    for key, item in baselines.items():
        if uses_trial_parent(item, parent["config_sha256"]):
            ref = parent_cells
        else:
            control = _control(ledger, item["source"], item["measurement"])
            verify(control)
            ref = measurement_attempts(control, tasks)
        if references is not None:
            references[key] = ref
        result[key] = objectives.assess(
            item["objective"],
            ref,
            candidate,
            item["strong_model"],
            same_policy=candidate_sha256 == item["policy_sha256"],
            fixed_baseline=item,
        )
    return result


def _shortfall(feedback, size):
    """Maximum net deficit on the same tasks. Overlapping controls get one vote."""
    if not feedback or any(f.get("paired_cells") != size for f in feedback.values()):
        return None
    deficits = {}
    for result in feedback.values():
        for rule in result.get("guards", []):
            name = rule["metric"]
            if name not in (*objectives.MAXIMIZE, *objectives.PAIRED_LOSSES):
                continue
            if rule["passed"] is None:
                return None
            scale = abs(rule["reference"]) if rule.get("scale") == "relative" else 1
            gap = -rule["gain"] - rule["tolerance"] * scale
            field = objectives.PAIRED_LOSSES.get(name, name)
            if field == "strict":
                field = objectives.QUALITY
            deficits[field] = max(deficits.get(field, 0), math.ceil(gap))
    return deficits or None


def quality_gaps(ledger, declared, parent, *, goal=None):
    """Locate losses behind failed, required development guards on this parent."""
    if not declared:
        return {}
    attempts = measurement_attempts(parent)
    references = {}
    feedback = development_feedback(
        ledger,
        declared,
        parent,
        attempts,
        attempts,
        parent["config_sha256"],
        references=references,
    )
    fields = {
        objectives.QUALITY: "strict",
        objectives.SUBMITTED: objectives.SUBMITTED,
        **objectives.PAIRED_LOSSES,
    }
    current = {a["task"]: a for a in attempts}
    focus = None
    if goal is not None and (deficits := _shortfall(feedback, len(current))):
        focus = next((m for m in objectives.MAXIMIZE if deficits.get(m)), None)
        goal.update(
            metric=focus,
            shortfall=deficits.get(focus, 0),
            passed=sum(r["strict"] is True for r in attempts),
            tasks=len(current),
        )
    gaps = {}
    for name, result in feedback.items():
        if result.get("paired_cells") != len(current):
            continue
        failed = {
            fields[r["metric"]]
            for r in result.get("guards", [])
            if r["metric"] in fields
            and r["passed"] is False
            and (not focus or fields[r["metric"]] == fields[focus])
        }
        if not failed:
            continue
        model = declared[name].get("effective_settings", {}).get("model")
        for ref in references[name]:
            task = ref["task"]
            if any(
                ref.get(field) is True and current[task].get(field) is False
                for field in failed
            ):
                # A routed control may have used different models. No single
                # model is credited with its success.
                gaps.setdefault(task, set()).add(model)
    return gaps


def development_context(
    ledger,
    enrollment,
    parent,
    candidate,
    parent_cells,
    candidate_sha256,
    *,
    scheduled=False,
):
    references = {}
    feedback = development_feedback(
        ledger,
        enrollment["baselines"],
        parent,
        candidate,
        parent_cells,
        candidate_sha256,
        references=references,
    )
    result = {"baseline_feedback": feedback}
    if scheduled and "stability" in enrollment:
        result["sample"] = stability.sample(
            candidate,
            references,
            enrollment["baselines"],
            parent_cells,
            promotion=enrollment.get("promotion"),
            parent_sha=parent.get("config_sha256"),
        )
    if "ranking" in enrollment:
        result["ranking"] = enrollment["ranking"]
    if (
        enrollment.get("cohort_evaluation")
        or enrollment.get("stage_selection") == "declared_baselines"
    ):
        result["baseline_acceptance"] = objectives.acceptance(feedback)
    if (
        enrollment.get("cohort_evaluation")
        and enrollment.get("stage_transitions")
        and (result["baseline_acceptance"] == "not_met" or "promotion" in enrollment)
    ):
        # A smaller step towards all objectives may seed a later stage. Only
        # the original fixed thresholds can qualify a policy for freezing.
        if portfolio.adaptive(enrollment):
            result["local_feedback"] = parent_comparison.local_feedback(
                enrollment, parent_cells, candidate, feedback
            )
            if scheduled and enrollment.get("promotion", {}).get(
                "require_intervention"
            ):
                from recipe_lab.evidence import intervention  # noqa: PLC0415

                step = result["local_feedback"]["immediate_parent"]
                step["intervention"] = intervention.observe(ledger, parent, candidate)
                if (
                    step["intervention"]["status"] != "observed"
                    and step["status"] == "met"
                ):
                    step["status"] = "not_met"
            return result
        local = {}
        for key, item in enrollment["baselines"].items():
            goal = item["objective"]
            relaxed = {
                group: [{**rule, "min_improvement": 0} for rule in goal[group]]
                for group in ("improve_all", "improve_any")
                if group in goal
            }
            local[key] = objectives.assess(
                {**goal, **relaxed}, parent_cells, candidate, item["strong_model"]
            )
        result["local_feedback"] = local
    return result


def initial_assessment(ledger, enrollment, measurements, controls, repeats=1):
    """Score the measured starting policy on exactly the allocated development cells."""
    from recipe_lab.loop import verify  # noqa: PLC0415

    def physical_episodes(row, tasks):
        return episode_ids(
            {
                "evidence": {
                    path: pin
                    for path, pin in row["evidence"].items()
                    if Path(path).parent.name == "main"
                    and Path(path).parent.parent.parent.name in tasks
                }
            }
        )

    initial = enrollment["initial_parent_sha256"]
    tasks = {task: measurements[task] for task in controls}
    attempts = []
    episodes = set()
    for ident in sorted(set(tasks.values())):
        row = ledger.measure(ident)
        check(
            row["split"] == "dev" and row["config_sha256"] == initial,
            "starting policy measurement differs from enrollment",
        )
        verify(row)
        selected = {t for t in tasks if tasks[t] == ident}
        attempts.extend(measurement_attempts(row, selected))
        episodes.update(physical_episodes(row, selected))
    check(
        {a["task"]: a["controls_sha256"] for a in attempts} == controls,
        "starting policy evidence differs from frozen development controls",
    )
    feedback = {}
    references = {}
    for key, baseline in enrollment["baselines"].items():
        ref = _control(ledger, baseline["source"], baseline["measurement"])
        verify(ref)
        same_policy = baseline["policy_sha256"] == initial
        if repeats != 1:
            score = {
                "status": "insufficient_evidence",
                "reason": "starting measurement has only one repeat",
            }
        elif not same_policy and episodes.intersection(physical_episodes(ref, tasks)):
            score = {
                "status": "insufficient_evidence",
                "reason": "starting policy and baseline share a physical episode",
            }
        else:
            references[key] = measurement_attempts(ref, tasks)
            score = objectives.assess(
                baseline["objective"],
                references[key],
                attempts,
                baseline["strong_model"],
                same_policy=same_policy,
                fixed_baseline=baseline,
            )
        feedback[key] = dict(
            score,
            measurement=baseline["measurement"],
            policy_sha256=baseline["policy_sha256"],
            source=baseline["source"],
            strong_model=baseline["strong_model"],
        )
    acceptance = objectives.acceptance(feedback)
    # The initial parent may itself be a fixed reference. It cannot beat
    # itself, but its observations still define the first local comparison.
    compare_parent = portfolio.enabled(enrollment) and all(
        score.get("paired_cells") == len(controls) for score in feedback.values()
    )
    return {
        **(
            {
                "sample": stability.sample(
                    attempts, references, enrollment["baselines"], initial=True
                )
            }
            if "stability" in enrollment and (acceptance == "met" or compare_parent)
            else {}
        ),
        "baseline_feedback": feedback,
        "baseline_acceptance": acceptance,
        "task_measurements": tasks,
        "controls_sha256": controls,
        "repeats": repeats,
        "rank": (
            objectives.rank(
                attempts,
                feedback if enrollment.get("cohort_evaluation") else None,
                enrollment.get("ranking"),
            )
            if acceptance == "met"
            else None
        ),
    }


def schedule_context(ledger, card, parent, history, candidate_sha256):
    from recipe_lab.search import search_accounting  # noqa: PLC0415

    match = search_accounting.lookup_trial(
        search_accounting.enrollment_root(ledger), card["study"]
    )
    if not match or "baselines" not in match[1]:
        return {}
    enrollment = match[1]
    by_role = {"candidate": [], "baseline": []}
    reference = card.get("_cohort", {}).get("reference")
    if reference:
        by_role["baseline"] = [dict(row, valid=True) for row in reference]
    for item in history:
        if "interruption" in item.get("evidence", {}):
            continue
        case = parent["cases"][item["task"]]
        by_role[item["role"]].append(
            {
                **item,
                "controls_sha256": digest(canonical(case["controls"]).encode()),
                **objectives.time_budget(case["controls"]),
            }
        )
    complete = True
    if enrollment.get("cohort_evaluation"):
        expected = {
            (task, rep)
            for task in enrollment["development_controls"]
            for rep in range(1, card["repeats"] + 1)
        }
        complete = all(
            {(a["task"], a["repeat"]) for a in rows if a["valid"]} == expected
            for rows in by_role.values()
        )
    return {
        "search_study": enrollment["study"],
        **({"ranking": enrollment["ranking"]} if "ranking" in enrollment else {}),
        **(
            {
                "parent_evaluation": enrollment["parent_evaluation"],
                "reused_parent": (
                    {
                        "measurement": parent["record_id"],
                        "config_sha256": parent["config_sha256"],
                        "tasks": len(reference),
                    }
                    if reference
                    else None
                ),
            }
            if "parent_evaluation" in enrollment
            else {}
        ),
        "baseline_policies": {
            k: v["policy_sha256"] for k, v in enrollment["baselines"].items()
        },
        **(
            development_context(
                ledger,
                enrollment,
                parent,
                by_role["candidate"],
                by_role["baseline"],
                candidate_sha256,
                scheduled=True,
            )
            if complete
            else {
                "baseline_feedback": {
                    k: {
                        "status": "insufficient_evidence",
                        "reason": "incomplete development cohort",
                    }
                    for k in enrollment["baselines"]
                },
                "baseline_acceptance": "insufficient_evidence",
            }
        ),
    }
