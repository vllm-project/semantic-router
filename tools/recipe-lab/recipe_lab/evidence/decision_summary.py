"""Read back one prospective development decision and the evidence a proposer can use."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from recipe_lab.core import workset
from recipe_lab.core.loop_evidence import (
    AGENT_BUDGET_STOPS,
    RECEIPT_STOPS,
    check,
    component,
    digest,
    sha,
)
from recipe_lab.evidence import execution_usage
from recipe_lab.evidence.schedule import (
    canonical,
    decision,
    parse,
    protocol,
    replay_attempts,
    trial_tasks,
)


def pinned_episode_file(row, task, filename, *, optional=False):
    check(row["split"] == "dev", "observations require development measurements")
    suffix = ("runs", task, row["arm"], "main", filename)
    files = [Path(name) for name in row["evidence"] if Path(name).parts[-5:] == suffix]
    if optional and not files:
        return None
    check(len(files) == 1, f"expected one development {filename}")
    raw = files[0].read_bytes()
    check(digest(raw) == row["evidence"][str(files[0])], f"changed {filename}")
    return raw


def requests_and_terminal(row, task):
    raw = pinned_episode_file(row, task, "requests.jsonl")
    dispatch, response = {}, {}
    for line in raw.splitlines():
        event = parse(line)
        if event["event"] in ("dispatch", "response"):
            bucket = dispatch if event["event"] == "dispatch" else response
            check(event["call"] not in bucket, "duplicate call receipt")
            bucket[event["call"]] = event
    check(dispatch and dispatch.keys() == response.keys(), "unpaired call receipt")
    result = parse(pinned_episode_file(row, task, "result.json"))
    outcome = row["cases"][task]
    grade = result.get("grade")
    if outcome.get("grade_status") in (
        "not_run_no_submission",
        "not_run_residual_patch",
    ):
        stop_matches = result["termination"] in AGENT_BUDGET_STOPS
        if "terminal_class" in outcome:
            end = parse(pinned_episode_file(row, task, "execution-end.json"))
            proof = pinned_episode_file(row, task, "unsubmitted.json")
            stop_matches = (
                result.get("submitted") is False
                and result["termination"] in RECEIPT_STOPS
                and digest(proof) == end["unsubmitted_proof_sha256"]
                and parse(proof)["classification"] == outcome["terminal_class"]
            )
        agrees = (
            grade is None
            and outcome["correct"] is False
            and result.get("submitted", False) is False
            and stop_matches
        )
    elif row.get("format") == "routed":
        # The independent score is bound to the result hash, not embedded in it.
        agrees = grade is None
    else:
        agrees = isinstance(grade, dict) and grade.get("correct") is outcome["correct"]
    check(
        result["termination"] == outcome["termination"] and agrees,
        "development result disagrees with measurement",
    )
    call = next(reversed(dispatch))
    params = dispatch[call].get("params")
    reply = response[call]
    complete = reply.get("http") == 200 and reply.get("done") is True  # noqa: PLR2004
    usage = reply.get("usage") if complete else None
    details = (
        usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    )
    finish = reply.get("finish") if complete else None
    terminal = {
        "termination": outcome["termination"],
        "last_call": call,
        "finish_reason": (
            finish
            if finish
            in ("stop", "length", "tool_calls", "function_call", "content_filter")
            else None
        ),
        "explicit_request_limits": {
            key: params[key]
            for key in ("max_tokens", "max_completion_tokens", "max_output_tokens")
            if isinstance(params, dict)
            and type(params.get(key)) is int
            and params[key] > 0
        },
        "completion_tokens": token_count(usage, "completion_tokens"),
        "reasoning_tokens": token_count(details, "reasoning_tokens"),
        "upstream_request_limits": None,
    }
    if "terminal_class" in outcome:
        terminal["terminal_class"] = outcome["terminal_class"]
    return dispatch, response, terminal


def token_count(obj, key):
    value = obj.get(key) if isinstance(obj, dict) else None
    return value if type(value) is int and value >= 0 else None


def output_limit_symptom(strict, terminal):
    return strict is False and terminal["termination"] in (
        "native_output_limit",
        "max_tokens",
    )


def unchanged_body(request):
    body = request.get("body_sha256_in")
    if (
        isinstance(body, str)
        and re.fullmatch("[0-9a-f]{64}", body)
        and request.get("body_sha256_sent") == body
    ):
        return body
    return None


def route_receipt(ledger, item):
    row = ledger.measure(item["evidence"]["measurement"])
    dispatch, response, terminal = requests_and_terminal(row, item["task"])
    selected = Counter()
    by_body = defaultdict(list)
    for call, req in dispatch.items():
        reply = response[call]
        model = None
        if (
            reply.get("http") == 200  # noqa: PLR2004
            and reply.get("done") is True
            and reply.get("returned_model")
        ):
            model = reply.get("selected_model")
        if model:
            selected[model] += 1
        if body := unchanged_body(req):
            by_body[body].append(model)
    return (
        {
            "calls": len(dispatch),
            "observed_models": dict(selected),
            "unknown_model_calls": len(dispatch) - sum(selected.values()),
        },
        by_body,
        terminal,
    )


def actual_observations(ledger, history, tasks):
    results = {task: {"attempts": [], "matched_requests": []} for task in tasks}
    routes = defaultdict(dict)
    for item in history:
        task, rep, role = item["task"], item["repeat"], item["role"]
        fields = (
            "assignment_id",
            "role",
            "repeat",
            "valid",
            "seconds",
            "timing_source",
            "episode_sha256",
        )
        row = {key: item[key] for key in fields}
        if item["valid"]:
            observed, bodies, terminal = route_receipt(ledger, item)
            row.update(
                strict=item["strict"],
                measurement=item["evidence"]["measurement"],
                routing=observed,
                terminal=terminal,
            )
            routes[task, rep][role] = bodies
        else:
            row["invalid_reason"] = item["reason"]
            if "interruption" in item["evidence"]:
                row["infrastructure_interruption"] = True
        results[task]["attempts"].append(row)
    for (task, rep), roles in sorted(routes.items()):
        if roles.keys() != {"baseline", "candidate"}:
            continue
        left, right = roles["baseline"], roles["candidate"]
        shared = pairs = changes = 0
        for body in sorted(left.keys() & right.keys()):
            shared += 1
            if (
                len(left[body]) == len(right[body]) == 1
                and left[body][0]
                and right[body][0]
            ):
                pairs += 1
                changes += int(left[body][0] != right[body][0])
        results[task]["matched_requests"].append(
            {
                "repeat": rep,
                "shared_body_hashes": shared,
                "comparable_requests": pairs,
                "different_selected_models": changes if pairs else None,
            }
        )
    return results


REOPEN = {
    "advance": "Confirm quality and elapsed time on independent tasks before adoption.",
    "revise": "Use observed decisions and paired times to choose a new edit or an informative repeat.",
    "drop": "Reopen with a changed guard mechanism or a repeat that can discriminate the proposed explanation.",
    "no observed target predicate change": "Collect a relevant development prefix or test a different action.",
    "insufficient target prefix coverage": "Supply verifiable target request evidence for the unknown predicate values.",
    "episode budget exhausted before complete pairs": "Register more budget for the missing pairs.",
    "insufficient recovery budget": "Re-enroll with an explicit infrastructure reserve.",
    "incomplete promotion evidence": "Supply comparable evidence for the promotion guards.",
    "incomplete declared baseline evidence": "Collect comparable evidence for all declared objectives.",
    "the fresh guard baseline did not reproduce": "Reproduce guard baseline success before retesting the edit.",
    "opposite paired quality outcomes at equal pass counts": "Repeat the affected tasks before using latency to advance the candidate.",
    "paired strict regression within repeats": "Repeat the affected task pairs before using an aggregate pass or latency gain.",
}


def explanation_class(summary):
    """Map one completed decision to the coarse explanation used by case cards."""
    status, reason = summary.get("decision"), summary.get("reason") or ""
    if status == "drop":
        task = summary.get("regressed_task")
        if task:
            return (
                "guard_regression"
                if task == summary.get("guard_task")
                else (
                    "target_regression"
                    if task == summary.get("target_task")
                    else "task_regression"
                )
            )
        if "guard" in reason:
            return "guard_regression"
        if "target" in reason:
            return "target_regression"
    if status == "defer":
        for prefix, name in (
            ("no observed target predicate change", "no_observed_change"),
            ("insufficient target prefix coverage", "missing_prefix_evidence"),
            ("episode budget exhausted", "budget_exhausted"),
            ("the fresh guard baseline", "guard_not_reproduced"),
            ("fresh guard baseline", "guard_not_reproduced"),
            ("opposite paired quality outcomes", "unstable_pairs"),
        ):
            if reason.startswith(prefix):
                return name
    return "other" if status in ("drop", "defer") else None


@workset.operation("summary")
def summarize(ledger, card_path):
    raw_card = card_path.read_bytes()
    study = component(parse(raw_card)["study"])
    state_path = ledger.path.parent / "schedules" / study / "state.json"
    state_bytes = state_path.read_bytes() if state_path.is_file() else None
    state = parse(state_bytes) if state_bytes is not None else None
    if state is not None:
        check(
            state["card_sha256"] == digest(raw_card),
            "experiment card changed after enrollment",
        )
    card, card_hash, signature, parent = protocol(ledger, card_path)
    check(card_hash == digest(raw_card), "experiment card changed during readback")
    tasks = trial_tasks(card)
    result = {
        "schema": "recipe-lab-decision-summary-v1",
        "study": study,
        "split": "dev",
        "card_sha256": card_hash,
        "state_sha256": digest(state_bytes) if state_bytes is not None else None,
        "parent": parent["record_id"],
        "parent_config_sha256": signature["base_config_sha256"],
        "task_controls_sha256": {
            t: digest(canonical(parent["cases"][t]["controls"]).encode()) for t in tasks
        },
        "candidate_sha256": signature["candidate_sha256"],
        "prefixes": signature["prefixes"],
        "signature_sha256": card["signature_sha256"],
        "hypotheses": card["hypotheses"],
        "prediction": card["prediction"],
        "action": signature["action"],
        "guard_task": tasks[0],
        "target_task": tasks[1],
        "fixed_prefixes": {
            t: {
                k: signature["by_task"][t][k]
                for k in ("observed", "unknown", "changed")
            }
            for t in tasks
        },
    }
    if card["schema"] == "recipe-lab-schedule-v3":
        result["mode"] = card["mode"]
        result["tree_node"] = card["tree_node"]
        result["allocator_receipt"] = card["allocator_receipt"]
        result["allocator_receipt_sha256"] = digest(
            canonical(card["allocator_receipt"]).encode()
        )
        if "prediction_detail" in card:
            result["prediction_detail_sha256"] = digest(
                canonical(card["prediction_detail"]).encode()
            )
            result["prediction_detail"] = card["prediction_detail"]
        else:
            result["prediction_detail_absent"] = True
        for key in ("rules_out", "reopen_if"):
            if key in card:
                result[key] = card[key]
        if "measurement" in card:
            result["measurement_sha256"] = digest(
                canonical(card["measurement"]).encode()
            )
    if state is None or "enrollment" not in state:
        check(
            not state or not state["attempts"],
            "legacy nonempty schedule lacks prospective assignments",
        )
        result.update(
            decision="not_enrolled",
            complete=False,
            next_action="Enroll the card before dispatch.",
        )
    else:
        sha(state["enrollment"])
        history = replay_attempts(ledger, card, signature, parent, state)
        from recipe_lab.search.baselines import schedule_context  # noqa: PLC0415

        result.update(
            schedule_context(
                ledger, card, parent, history, signature["candidate_sha256"]
            )
        )
        plan = decision(
            card,
            signature,
            history,
            feedback=result,
            legacy_prefix_reason="prefix_diagnostics_version" not in state,
        )
        if "_recovery" in card:
            from recipe_lab.evidence import recovery  # noqa: PLC0415

            recovery.apply_costs(plan, state, card["_recovery"])
            result["recovery"] = plan["recovery"]
        if "regressed_task" in plan:
            result["regressed_task"] = plan["regressed_task"]
        if "objective_reward" in plan:
            result["objective_reward"] = plan["objective_reward"]
        if "target_prefix_coverage" in plan:
            result["target_prefix_coverage"] = plan["target_prefix_coverage"]
        status = plan["status"]
        result.update(decision=status, complete=status != "run")
        if status != "run" and "completed_after_record" in state:
            result["completed_after_record"] = state["completed_after_record"]
            result["completed_at_ns"] = state["completed_at_ns"]
        result["execution_usage"] = {
            role: execution_usage.summarize(
                item for item in history if item["role"] == role
            )
            for role in ("baseline", "candidate")
        }
        result["cost"] = {
            k: plan[k]
            for k in (
                "spent_episodes",
                "budget_episodes",
                "invalid_attempts",
                "valid_agent_seconds",
                "invalid_attempt_wall_seconds",
            )
        }
        if status == "run":
            result["next_action"] = (
                "Finish the scheduled development comparison."
                if result.get("reused_parent")
                else "Finish the scheduled paired development comparison."
            )
        else:
            result.update(
                reason=plan["reason"],
                next_action=plan.get("consequence", plan["reason"]),
            )
            result["explanation_class"] = explanation_class(result)
            if plan.get("within_noise"):
                result["within_noise"] = True
            if "repeat_tasks" in plan:
                result["repeat_tasks"] = plan["repeat_tasks"]
            result["by_task"] = actual_observations(ledger, history, tasks)
            for row in card.get("_cohort", {}).get("reference") or ():
                result["by_task"][row["task"]]["parent_reference"] = {
                    key: row[key] for key in ("strict", "seconds", "controls_sha256")
                }
            if any(
                output_limit_symptom(attempt["strict"], attempt["terminal"])
                for stats in result["by_task"].values()
                for attempt in stats["attempts"]
                if attempt["valid"]
            ):
                result["symptoms"] = ["strict_failure_native_output_limit"]
            for task, stats in plan.get("paired_by_task", {}).items():
                result["by_task"][task]["paired"] = {
                    **stats,
                    "joint_seconds_saved": (
                        stats["joint_seconds_saved"]
                        if stats["joint_successes"]
                        else None
                    ),
                }
            result["reopen_when"] = REOPEN[
                plan["reason"] if status == "defer" else status
            ]
            result["unverified"] = [
                "Only equal request-body hashes with one complete model observation per arm are compared within each task and repeat.",
                "Independent trajectories cannot establish that a backend selection caused the task outcome or its duration.",
                "Transfer to new tasks and deployment benefit require independent evaluation.",
            ]
    latest = state_path.read_bytes() if state_path.is_file() else None
    check(
        state_bytes == latest and card_path.read_bytes() == raw_card,
        "schedule changed during readback; retry",
    )
    return result
