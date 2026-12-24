"""Plan and resume a paired, whole-task development comparison."""

import json
import math
import os
import re
import secrets
import tempfile
import time
from collections import deque
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

from recipe_lab.core.loop_evidence import (
    HTTP_OK,
    check,
    check_client,
    component,
    digest,
    packet_split,
    sha,
    submission_fields,
)
from recipe_lab.evidence import execution_usage
from recipe_lab.evidence.signature import signature
from recipe_lab.planning.headroom import unique_fields


def add_arguments(parser):
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument(
        "--attempt", type=Path, help="import one completed or invalid attempt"
    )


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_fields)


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def meaningful(value):
    return isinstance(value, str) and bool(value.strip())


V3_MODES = ("EXPLORE", "EXPLOIT", "MEASURE")


def _receipt_class_rows(receipt):
    """Every class the allocator receipt names, with its declared family."""
    rows = {}
    target = (receipt.get("measurement") or {}).get("target")
    if isinstance(target, dict) and meaningful(target.get("class_id")):
        rows[target["class_id"]] = target.get("family")
    selected = receipt.get("selected")
    if isinstance(selected, dict) and meaningful(selected.get("class_id")):
        rows[selected["class_id"]] = selected.get("family")
    for key in ("candidates", "excluded", "pruning"):
        for item in receipt.get(key) or []:
            if isinstance(item, dict) and meaningful(item.get("class_id")):
                rows.setdefault(item["class_id"], item.get("family"))
    return rows


def trial_tasks(card):
    if "_cohort" in card:
        return card["_cohort"]["tasks"]
    return (card["guard_task"], card["target_task"])


def _v3_checks(card):
    """Validate the PR14 additions without changing v2 semantics.

    The card does not carry the tree inputs (parent, fast model, edit spaces),
    so the allocator receipt is the verifiable snapshot of the tree: the node
    must name the same tree digest, the receipt must know the class, and
    EXPLORE / EXPLOIT must match the allocator's selected class.
    """
    check(
        card.get("mode") in V3_MODES,
        "schedule v3 mode must be EXPLORE, EXPLOIT or MEASURE",
    )
    node = card.get("tree_node")
    check(isinstance(node, dict), "schedule v3 requires tree_node")
    check(
        all(meaningful(node.get(key)) for key in ("class_id", "family")),
        "schedule v3 tree_node needs class_id and family",
    )
    check(
        isinstance(node.get("tree_sha256"), str)
        and re.fullmatch("[0-9a-f]{64}", node["tree_sha256"]) is not None,
        "schedule v3 tree_node needs a tree_sha256 digest",
    )
    receipt = card.get("allocator_receipt")
    check(
        isinstance(receipt, dict)
        and receipt.get("schema") == "recipe-lab-allocator-receipt-v1",
        "schedule v3 requires an allocator receipt",
    )
    check(
        isinstance(receipt.get("tree_sha256"), str)
        and re.fullmatch("[0-9a-f]{64}", receipt["tree_sha256"]) is not None,
        "schedule v3 allocator receipt needs a tree_sha256 digest",
    )
    check(
        receipt["tree_sha256"] == node["tree_sha256"],
        "schedule v3 tree_node and allocator receipt name different trees",
    )
    check(
        card["mode"] == receipt.get("mode"),
        "schedule v3 mode differs from the allocator receipt",
    )
    allowed = ("MEASURE",) if card["mode"] == "MEASURE" else ("EXPLORE", "EXPLOIT")
    check(
        receipt.get("effective_mode", card["mode"]) in allowed,
        "schedule v3 allocator effective mode is incompatible with its diagnosis",
    )
    if "parent" in receipt:
        check(
            receipt["parent"] == card.get("based_on"),
            "allocator receipt names a different parent",
        )
    classes = _receipt_class_rows(receipt)
    check(
        node["class_id"] in classes,
        "schedule v3 tree_node class is absent from the allocator receipt",
    )
    declared_family = classes.get(node["class_id"])
    check(
        declared_family in (None, node["family"]),
        "schedule v3 tree_node family differs from the allocator receipt",
    )
    node_sha = node.get("config_sha256")
    if node_sha is not None:
        check(
            isinstance(node_sha, str)
            and re.fullmatch("[0-9a-f]{64}", node_sha) is not None,
            "schedule v3 tree_node config_sha256 must be a digest",
        )
    else:
        check(
            not node["class_id"].startswith("window:"),
            "schedule v3 window class needs the candidate config_sha256",
        )
    if card["mode"] in ("EXPLORE", "EXPLOIT"):
        selected = receipt.get("selected")
        check(
            isinstance(selected, dict)
            and selected.get("class_id") == node["class_id"]
            and selected.get("family") == node["family"],
            "an EXPLORE/EXPLOIT card must select the allocator's class",
        )
    detail = card.get("prediction_detail")
    if detail is not None:
        check(
            isinstance(detail, dict)
            and all(
                meaningful(detail.get(key))
                for key in ("expected_change", "mechanism", "success")
            ),
            "schedule v3 prediction_detail needs expected_change, mechanism and success",
        )
    if card["mode"] == "MEASURE":
        measurement = card.get("measurement")
        check(
            isinstance(measurement, dict)
            and isinstance(measurement.get("cases"), list)
            and measurement["cases"]
            and all(map(meaningful, measurement["cases"])),
            "schedule v3 MEASURE card needs measurement.cases",
        )
        if "measurement" in receipt:
            target = (receipt.get("measurement") or {}).get("target")
            check(
                isinstance(target, dict)
                and target.get("parent") == card.get("based_on")
                and target.get("class_id") == node["class_id"]
                and node_sha is not None
                and target.get("candidate_sha256") == node_sha
                and set(target.get("cases") or ())
                == set(measurement["cases"])
                == set(trial_tasks(card)),
                "MEASURE card must repeat the requested candidate and paired cases",
            )
    fallback = card.get("fallback")
    if fallback is not None:
        check(
            isinstance(fallback, dict) and fallback.get("action") == "keep_parent",
            "schedule v3 fallback must keep_parent",
        )
    mde = card.get("mde_seconds")
    if mde is not None:
        check(
            type(mde) in (int, float) and math.isfinite(mde) and mde > 0,
            "schedule v3 mde_seconds must be positive",
        )


def validated_plan(ledger, card, plan, candidate_path):
    from recipe_lab.planning.planner import replay_plan  # noqa: PLC0415

    check(
        plan["schema"] == "recipe-lab-development-plan-v1"
        and plan["based_on"] == card["based_on"],
        "wrong development plan or parent",
    )
    verified = replay_plan(ledger, plan)
    check(
        same_receipt(verified, plan), "plan differs from verified development evidence"
    )
    step = verified["next"]
    target, guard = card["target_task"], card["guard_task"]
    check(
        step["action"] == "plan_paired_development"
        and target == step["task"]
        and guard in step["reproduced_guard_options"],
        "plan requires a verified real probe, ranked target and distinct reproduced guard",
    )
    check(
        digest(candidate_path.read_bytes()) == step["candidate_sha256"],
        "candidate bytes differ from the planned public probe",
    )
    check_candidate_matches_node(card, candidate_path)
    sources = verified["prefix_evidence"][step["candidate"]]
    by_task, cases = {}, {}
    for task in trial_tasks(card):
        rows = [r for r in sources if r["task"] == task]
        check(rows, "missing planned development task")
        # The planner has verified all repeats for this task used identical controls.
        cases[task] = ledger.measure(rows[0]["measurement"])["cases"][task]
        by_task[task] = {
            "observed": sum(r["dispatches"] - len(r["unknown_calls"]) for r in rows),
            "unknown": sum(len(r["unknown_calls"]) for r in rows),
            "changed": sum(len(r["opportunity_calls"]) for r in rows),
        }
    selected = next(
        c for c in verified["space"]["candidates"] if c["id"] == step["candidate"]
    )
    report = {
        "base_config_sha256": verified["space"]["base_config_sha256"],
        "candidate_sha256": step["candidate_sha256"],
        "by_task": by_task,
        "prefixes": list(dict.fromkeys(row["measurement"] for row in sources)),
        "action": {
            "candidate": step["candidate"],
            "predicate": selected["predicate"],
            "coverage": "source strong requests reachable by the candidate predicate",
        },
    }
    return report, {**ledger.measure(card["based_on"]), "cases": cases}


def check_candidate_matches_node(card, candidate_path):
    """A v3 tree_node that names its edit also pins the candidate bytes."""
    node_sha = (card.get("tree_node") or {}).get("config_sha256")
    selected = (card.get("allocator_receipt") or {}).get("selected") or {}
    selected_sha = selected.get("config_sha256")
    if node_sha is None and selected_sha is None:
        return
    actual = digest(candidate_path.read_bytes())
    if selected_sha is not None:
        check(actual == selected_sha, "candidate bytes differ from the allocated edit")
    if node_sha is not None:
        check(actual == node_sha, "candidate bytes differ from the tree_node edit")


def same_receipt(actual, saved):
    # JSON object keys become strings on disk (including numeric call IDs).
    return canonical(parse(json.dumps(actual))) == canonical(saved)


_validating_cards = ContextVar("recipe_lab_validating_cards", default=frozenset())


def protocol(ledger, path):
    from recipe_lab.search.search_accounting import historical_card  # noqa: PLC0415

    card, fingerprint, report, parent = checked_protocol(ledger, path)
    return historical_card(ledger, card, fingerprint), fingerprint, report, parent


def checked_protocol(ledger, path):
    identity = path.resolve()
    active = _validating_cards.get()
    check(identity not in active, "cyclic development schedule dependency")
    token = _validating_cards.set(active | {identity})
    try:
        return _protocol(ledger, path)
    finally:
        _validating_cards.reset(token)


def _protocol(ledger, path):
    raw = path.read_bytes()
    card = parse(raw)
    check(
        card["schema"]
        in (
            "recipe-lab-schedule-v1",
            "recipe-lab-schedule-v2",
            "recipe-lab-schedule-v3",
        ),
        "unknown experiment card schema",
    )
    component(card["study"])
    from recipe_lab.search.search_accounting import bind_cohort  # noqa: PLC0415

    if ledger is not None:
        card = bind_cohort(ledger, card)
    check(
        type(card["budget_episodes"]) is int and card["budget_episodes"] >= 0,
        "budget_episodes must be a nonnegative whole number",
    )
    check(
        type(card["repeats"]) is int and card["repeats"] > 0,
        "repeats must be a positive whole number",
    )
    hypotheses = card["hypotheses"]
    check(
        isinstance(hypotheses, list)
        and len(hypotheses) == 2  # noqa: PLR2004
        and all(map(meaningful, hypotheses))
        and hypotheses[0].strip() != hypotheses[1].strip(),
        "record two different explanations",
    )
    check(meaningful(card["prediction"]), "record the predicted change")
    check(
        set(card["decisions"]) == {"advance", "revise", "drop"}
        and all(map(meaningful, card["decisions"].values())),
        "record the three decision consequences",
    )
    report_raw = (path.parent / card["signature"]).read_bytes()
    check(
        digest(report_raw) == sha(card["signature_sha256"]), "signature receipt changed"
    )
    report = parse(report_raw)
    if card["schema"] == "recipe-lab-schedule-v3":
        _v3_checks(card)
        check_candidate_matches_node(card, path.parent / card["candidate"])
    structural = report.get("schema") == "recipe-lab-edit-signature-v1"
    if structural:
        check(meaningful(card.get("space")), "structural card needs space")
        check(
            meaningful(card.get("signal_evidence")),
            "structural card needs signal_evidence",
        )
    staged_window = (
        card["schema"] == "recipe-lab-schedule-v3"
        and card.get("search_stage_sha256") is not None
        and report.get("schema") == "recipe-lab-window-signature-v1"
    )
    if (
        not structural
        and not staged_window
        and card["schema"]
        in (
            "recipe-lab-schedule-v2",
            "recipe-lab-schedule-v3",
        )
    ):
        report, parent = validated_plan(
            ledger, card, report, path.parent / card["candidate"]
        )
        return card, digest(raw), report, parent
    releases = []
    for ref in report.get("release_cards", []):
        release = Path(ref["file"])
        check(
            digest(release.read_bytes()) == sha(ref["sha256"]),
            "development release card changed",
        )
        releases.append(release)
    actual = signature(
        ledger,
        SimpleNamespace(
            base=card["based_on"],
            prefixes=report["prefixes"],
            candidate=path.parent / card["candidate"],
            space=path.parent / card["space"],
            upper=None if structural else report["action"]["after_upper"],
            value=str(report["value"]) if structural else None,
            signal_evidence=(
                path.parent / card["signal_evidence"] if structural else None
            ),
            fast=report["fast"] if structural else None,
            schedule_card=releases,
        ),
    )
    check(
        same_receipt(actual, report),
        "signature differs from verified development evidence",
    )
    parent = ledger.measure(card["based_on"])
    target, guard = card["target_task"], card["guard_task"]
    check(
        target != guard
        and set(trial_tasks(card)) <= report["by_task"].keys() & parent["cases"].keys(),
        "need distinct development target and guard",
    )
    check(
        (
            "_cohort" in card
            and report["base_config_sha256"] not in card["_cohort"]["strict_parents"]
        )
        or parent["cases"][guard]["correct"] is True,
        "the guard needs a baseline strict success",
    )
    if staged_window:
        gateway_evidence(path, card, actual, parent)
    return card, digest(raw), report, parent


def gateway_evidence(path, card, report, parent):
    """A v1 signature predicts a window change; a new trial also needs a real route receipt."""
    from recipe_lab.planning.planning_probe import actual_count  # noqa: PLC0415

    check(
        meaningful(card.get("gateway_receipt"))
        and meaningful(card.get("gateway_receipt_sha256")),
        "window signatures require a real paired gateway receipt before issuing assignments",
    )
    raw = (path.parent / card["gateway_receipt"]).read_bytes()
    check(
        digest(raw) == sha(card["gateway_receipt_sha256"]),
        "development gateway receipt changed",
    )
    receipt = parse(raw)
    check(
        receipt.get("kind") == "real"
        and receipt.get("backend_mode") == "real"
        and receipt.get("passed") is True,
        "window signatures require a passing real gateway receipt before issuing assignments",
    )
    check(
        receipt.get("source_sha") == report["candidate_sha256"]
        and receipt.get("parent_source_sha") == report["base_config_sha256"]
        and receipt.get("public_model") == parent["public_model"],
        "gateway receipt differs from this card's candidate or parent",
    )
    sha(receipt.get("projected_sha"))
    action = report["action"]
    lower, before, after = (
        action["lower"],
        action["before_upper"],
        action["after_upper"],
    )
    retained = changed = 0
    for row in receipt.get("probes", []):
        if not isinstance(row, dict) or not row.get("case"):
            raise ValueError("gateway receipt needs named probe observations")
        parent_row = row.get("parent")
        check(
            isinstance(parent_row, dict)
            and parent_row.get("request_sha256") == row.get("request_sha256"),
            "gateway receipt needs a paired parent observation per request",
        )
        for side in (row, parent_row):
            check(
                side.get("http") == HTTP_OK
                and side.get("done") is True
                and isinstance(side.get("selected"), str)
                and side["selected"]
                and isinstance(side.get("returned"), str)
                and side["returned"],
                "gateway receipt needs completed parent and candidate responses",
            )
        count = actual_count(row.get("roles"), "tool_results")
        check(count is not None, "gateway probe needs a visible tool-result count")
        if lower <= count <= min(before, after):
            retained += int(row["selected"] == parent_row["selected"])
        elif min(before, after) < count <= max(before, after):
            changed += int(row["selected"] != parent_row["selected"])
    check(
        retained > 0 and changed > 0,
        "gateway receipt must show the retained route and the changed boundary",
    )


def measurements_for(ledger, attempt, parent, config_hash):
    from recipe_lab.loop import verify  # noqa: PLC0415

    row = ledger.measure(attempt["measurement"])
    check(row["split"] == "dev", "scheduled measurement must be development evidence")
    verify(row)
    task = attempt["task"]
    check(
        row["public_model"] == parent["public_model"]
        and row["strong_model"] == parent["strong_model"]
        and row["config_sha256"] == config_hash,
        "measurement is not the scheduled development configuration",
    )
    case = row["cases"][task]
    check(
        canonical(case["controls"]) == canonical(parent["cases"][task]["controls"]),
        "task or run controls differ from the frozen parent",
    )
    result_files = [
        Path(p)
        for p in row["evidence"]
        if Path(p).parts[-5:] == ("runs", task, row["arm"], "main", "result.json")
    ]
    check(len(result_files) == 1, "expected one audited per-task run")
    result = result_files[0]
    binding = result.parents[4] / "bindings" / task / (row["arm"] + ".json")
    raw = binding.read_bytes()
    check(
        row["evidence"].get(str(binding)) == digest(raw),
        "missing or changed graded run binding",
    )
    check(
        parse(raw).get("assignment_id") == attempt["assignment_id"],
        "graded run binding lacks the matching prospective assignment",
    )
    check(
        set(row["cases"]) == {task},
        "scheduled measurements must contain exactly the assigned task",
    )
    receipts = {}
    for name in ("execution-start.json", "execution-end.json"):
        file = result.parent / name
        check(
            str(file) in row["evidence"],
            "scheduled measurement lacks a launch and completion receipt",
        )
        payload = file.read_bytes()
        check(
            row["evidence"][str(file)] == digest(payload),
            "scheduled launch or completion receipt changed",
        )
        receipts[name] = parse(payload)
    start, end = receipts["execution-start.json"], receipts["execution-end.json"]
    controls = parent["cases"][task]["controls"]
    check(
        start["assignment_id"] == end["assignment_id"] == attempt["assignment_id"]
        and start["clock"] == end["clock"] == "CLOCK_BOOTTIME"
        and meaningful(start.get("boot_id"))
        and start["boot_id"] == end["boot_id"]
        and type(start.get("monotonic_ns")) is int
        and type(end.get("monotonic_ns")) is int
        and 0 <= start["monotonic_ns"] < end["monotonic_ns"]
        and start.get("controls_sha256") == digest(canonical(controls).encode()),
        "scheduled measurement lacks assignment-bound launch and completion receipts",
    )
    files = {
        k: row["evidence"][str(result.parent / k)]
        for k in ("result.json", "requests.jsonl")
    }
    return {
        "valid": True,
        "strict": case["correct"],
        **submission_fields(case),
        "seconds": case["seconds"],
        "timing_source": (
            "agent_seconds" if row.get("format") == "routed" else "dsh_agent_seconds"
        ),
        "termination": case["termination"],
        "usage": case.get("usage")
        or execution_usage.receipt(
            dsh=result.with_name("requests.jsonl").read_bytes(),
            roles={row["strong_model"]: "strong"},
        ),
        "run_fingerprints": files,
        "evidence": {"measurement": row["record_id"]},
    }


def invalid_attempt(attempt, parent, config_hash):
    task, arm = component(attempt["task"]), component(attempt["arm"])
    root = Path(attempt["invalid_run"]).resolve() / "dsh"
    folder = root / "runs" / task / arm / "main"
    meta = {}

    def read(file):
        raw = file.read_bytes()
        meta[str(file.relative_to(root))] = digest(raw)
        return parse(raw)

    frozen = read(root / "frozen.json")
    # Reject sealed evaluation data before any other invalid-run evidence is used.
    packet_split(frozen, "dev")
    binding = read(root / "bindings" / task / (arm + ".json"))
    controls = parent["cases"][task]["controls"]
    stable = {
        k: frozen["cases"][task][k]
        for k in (
            "expected_criteria",
            "instruction_sha256",
            "image",
            "author_agent_timeout_s",
            "author_verifier_timeout_s",
        )
    }
    check(
        canonical(stable) == canonical(controls["case"]),
        "invalid-run task mismatch",
    )
    assignment = attempt["assignment_id"]
    check(
        binding.get("assignment_id") == assignment,
        "invalid run binding lacks the matching prospective assignment",
    )
    check(
        binding["model"] == parent["public_model"]
        and binding["source_sha256"] == config_hash
        and binding["client_window"] == controls["client_window"],
        "invalid attempt is not from the scheduled deployment",
    )
    sha(binding["active_runtime_hash"])
    start = read(folder / "execution-start.json")
    end = read(folder / "execution-end.json")
    check(
        start["assignment_id"] == end["assignment_id"] == assignment
        and start["controls_sha256"] == digest(canonical(controls).encode())
        and start["clock"] == end["clock"] == "CLOCK_BOOTTIME"
        and meaningful(start["boot_id"])
        and start["boot_id"] == end["boot_id"]
        and type(start["monotonic_ns"]) is int
        and type(end["monotonic_ns"]) is int
        and 0 <= start["monotonic_ns"] < end["monotonic_ns"],
        "invalid attempt lacks matching launch controls and a same-boot execution span",
    )
    runner_exit, judge_exit, reason = (
        end["runner_exit"],
        end["judge_exit"],
        end["status"],
    )
    check(
        type(runner_exit) is int and (judge_exit is None or type(judge_exit) is int),
        "invalid runner or judge exit evidence",
    )
    native = read(folder / "result.json") if (folder / "result.json").is_file() else {}
    if reason == "model_endpoint_error":
        check(native.get("termination") == reason, "missing native endpoint error")
    elif reason == "runner_error":
        check(
            runner_exit != 0
            or native.get("runner_error")
            or native.get("termination") == "dsh_error",
            "missing runner failure evidence",
        )
    elif reason == "grader_error":
        check(
            (judge_exit is not None and judge_exit != 0)
            or (
                judge_exit is None
                and native.get("judge_error") == "official_verifier_timeout"
            ),
            "missing independent grader failure evidence",
        )
        if "judge_exit" in native:
            check(native["judge_exit"] == judge_exit, "conflicting native grader exit")
    else:
        raise ValueError("unsupported invalid-attempt reason")
    if (folder / "protocol.json").is_file():
        proto = read(folder / "protocol.json")
        check(
            proto["model"] == parent["public_model"]
            and proto["arm"] == arm
            and proto["verified_task_packet_sha256"] == meta["frozen.json"]
            and proto["prompt_sha256"] == controls["case"]["instruction_sha256"],
            "invalid attempt uses a different packet or arm",
        )
        for key, val in controls.items():
            if key not in ("case", "client_window"):
                check(
                    canonical(proto[key]) == canonical(val),
                    f"invalid attempt control differs: {key}",
                )
    else:
        check(reason == "runner_error", "native execution protocol missing")
    if (folder / "provider.json").is_file():
        check_client(folder, parent["public_model"], controls["client_window"])
    files = {}
    requests = None
    for name in ("result.json", "requests.jsonl"):
        if (folder / name).is_file():
            raw = (folder / name).read_bytes()
            files[name] = digest(raw)
            if name == "requests.jsonl":
                requests = raw
    if len(files) != 2:  # noqa: PLR2004
        files.update(
            {
                n: meta[str((folder / n).relative_to(root))]
                for n in ("execution-start.json", "execution-end.json")
            }
        )
    return {
        "valid": False,
        "reason": reason,
        "seconds": (end["monotonic_ns"] - start["monotonic_ns"]) / 1_000_000_000,
        "timing_source": "driver_attempt_wall_seconds",
        "termination": reason,
        "usage": execution_usage.receipt(
            dsh=requests,
            config=config_hash,
            roles={
                parent["strong_model"]: "strong",
                **({parent["fast_model"]: "fast"} if parent.get("fast_model") else {}),
            },
            **execution_usage.native_sources(
                root.parent, task, len(frozen["cases"]) == 1, Path.read_bytes
            ),
        ),
        "run_fingerprints": files,
        "evidence": {"invalid_run": str(root.parent), "arm": arm, "file_sha256": meta},
    }


def collect(ledger, attempt, parent, report):
    check(
        "assignment_id" in attempt, "attempt must carry its prospective assignment_id"
    )
    sha(attempt["assignment_id"])
    check(
        attempt["role"] in ("baseline", "candidate") and type(attempt["repeat"]) is int,
        "invalid scheduled role or repeat",
    )
    role = attempt["role"]
    config_hash = (
        report["base_config_sha256"]
        if role == "baseline"
        else report["candidate_sha256"]
    )
    check(
        ("measurement" in attempt) != ("invalid_run" in attempt),
        "supply one audited measurement or one invalid_run with arm",
    )
    result = (
        measurements_for(ledger, attempt, parent, config_hash)
        if "measurement" in attempt
        else invalid_attempt(attempt, parent, config_hash)
    )
    seconds = result["seconds"]
    check(
        type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0,
        "invalid episode duration",
    )
    return {
        **{k: attempt[k] for k in ("repeat", "task", "role", "assignment_id")},
        **result,
        "config_sha256": config_hash,
        "episode_sha256": digest(canonical(result["run_fingerprints"]).encode()),
    }


def _parallel_window(card, report, history, strict):
    """Reconstruct issued work in completion order. Each issue reserves one episode."""
    cohort = card["_cohort"]
    width = cohort["max_concurrency"]
    check(
        cohort["reference"] and card["repeats"] == 1,
        "parallel trials require a verified parent",
    )
    protected = {
        ref["task"]
        for ref in cohort["reference"]
        if ref["strict"] and (strict or ref["task"] in cohort["protected"])
    }
    queue = deque(trial_tasks(card))
    pending = {}
    issued = 0
    draining = False

    def fill():
        nonlocal issued
        while queue and len(pending) < width and issued < card["budget_episodes"]:
            task = queue.popleft()
            issued += 1
            pending[task] = {
                "ordinal": issued,
                "repeat": 1,
                "task": task,
                "role": "candidate",
                "config_sha256": report["candidate_sha256"],
            }

    fill()
    for attempt in history:
        task = attempt["task"]
        check(task in pending, "completion outside reserved assignments")
        del pending[task]
        if not attempt["valid"]:
            queue.appendleft(task)
        elif task in protected and not attempt["strict"]:
            draining = True
        if not draining:
            fill()
    return {
        "max_concurrency": width,
        "assignments": list(pending.values()),
        "draining": draining,
        "reserved_episodes": len(pending),
    }


def decision(card, report, history, *, legacy_prefix_reason=False, feedback=None):
    from recipe_lab.search import objectives  # noqa: PLC0415

    cohort = card.get("_cohort")
    tasks = trial_tasks(card)
    strict = not cohort or report["base_config_sha256"] in cohort["strict_parents"]
    cases = {}
    for item in history:
        if item["valid"]:
            cases[item["repeat"], item["task"], item["role"]] = item
    target, guard = card["target_task"], card["guard_task"]
    result = {
        "spent_episodes": len(history),
        "budget_episodes": card["budget_episodes"],
        "invalid_attempts": len(history) - len(cases),
        "seconds_all_attempts": math.fsum(x["seconds"] for x in history),
        "valid_agent_seconds": math.fsum(x["seconds"] for x in history if x["valid"]),
        "invalid_attempt_wall_seconds": math.fsum(
            x["seconds"] for x in history if not x["valid"]
        ),
    }
    target_prefix = report["by_task"][target]
    if cohort:
        prefixes = [report["by_task"][task] for task in tasks]
        target_prefix = {
            key: sum(p.get(key, 0) for p in prefixes)
            for key in ("changed", "unknown", "observed")
        }
    if not target_prefix["changed"]:
        if not legacy_prefix_reason and (
            target_prefix.get("unknown", 0) > 0 or target_prefix.get("observed") == 0
        ):
            return {
                **result,
                "status": "defer",
                "reason": "insufficient target prefix coverage",
                "target_prefix_coverage": {
                    "observed": target_prefix.get("observed", 0),
                    "unknown": target_prefix.get("unknown", 0),
                },
            }
        return {
            **result,
            "status": "defer",
            "reason": "no observed target predicate change",
        }
    stats = {
        task: {
            "baseline_passes": 0,
            "candidate_passes": 0,
            "paired_regressions": 0,
            "joint_successes": 0,
            "joint_seconds_saved": 0.0,
        }
        for task in tasks
    }
    result["paired_by_task"] = stats
    # Reference observations supply comparison cells only. They never become
    # assignments, physical attempts, retry costs or new ledger evidence.
    for row in (cohort or {}).get("reference") or ():
        cases[row["repeat"], row["task"], "baseline"] = row
    parallel = (cohort or {}).get("max_concurrency", 1) > 1
    if parallel:
        result.update(_parallel_window(card, report, history, strict))
    regression = None
    for rep in range(1, card["repeats"] + 1):
        for task_idx, task in enumerate(tasks):
            if parallel and (rep, task, "candidate") not in cases:
                continue
            roles = (
                ("baseline", "candidate")
                if (rep + task_idx) % 2
                else ("candidate", "baseline")
            )
            for role in roles:
                if (rep, task, role) in cases:
                    continue
                if len(history) >= card["budget_episodes"]:
                    return {
                        **result,
                        "status": "defer",
                        "reason": "episode budget exhausted before complete pairs",
                    }
                config_key = (
                    "base_config_sha256" if role == "baseline" else "candidate_sha256"
                )
                return {
                    **result,
                    "status": "run",
                    "next": {
                        "repeat": rep,
                        "task": task,
                        "role": role,
                        "config_sha256": report[config_key],
                    },
                }
            baseline, candidate = [
                cases[rep, task, r] for r in ("baseline", "candidate")
            ]
            stat = stats[task]
            stat["baseline_passes"] += int(baseline["strict"])
            stat["candidate_passes"] += int(candidate["strict"])
            if baseline["strict"] and not candidate["strict"]:
                stat["paired_regressions"] += 1
            if baseline["strict"] and candidate["strict"]:
                stat["joint_successes"] += 1
                stat["joint_seconds_saved"] += (
                    baseline["seconds"] - candidate["seconds"]
                )
            protected = cohort and task in cohort["protected"]
            if (protected and stat["paired_regressions"]) or (
                strict
                and rep == card["repeats"]
                and (stat["candidate_passes"] < stat["baseline_passes"])
            ):
                regression = regression or {
                    "status": "drop",
                    "reason": f"strict regression on {task}",
                    "regressed_task": task,
                    "consequence": card["decisions"]["drop"],
                }
                if not parallel:
                    return {**result, **regression}
    if parallel:
        if result["reserved_episodes"]:
            return {**result, "status": "run"}
        if regression:
            return {**result, **regression}
        if any((1, task, "candidate") not in cases for task in tasks):
            return {
                **result,
                "status": "defer",
                "reason": "episode budget exhausted before complete pairs",
            }
    gains = sum(s["candidate_passes"] - s["baseline_passes"] for s in stats.values())
    if strict and stats[guard]["baseline_passes"] == 0:
        return {
            **result,
            "status": "defer",
            "reason": "the fresh guard baseline did not reproduce",
        }
    regressions = [task for task, stat in stats.items() if stat["paired_regressions"]]
    if strict and regressions:
        return {
            **result,
            "status": "defer",
            "reason": "paired strict regression within repeats",
            "repeat_tasks": regressions,
        }
    if cohort:
        # A partial replay only needs the next slot. A complete observation
        # always uses the very same baseline report as decision-summary.
        if not feedback:
            return {**result, "status": "defer", "reason": "missing cohort assessment"}
        status, reason, reward = objectives.development_result(
            feedback["baseline_feedback"],
            staged=cohort["staged"],
            local=feedback.get("local_feedback"),
            mde_seconds=card.get("mde_seconds"),
            policy=feedback.get("ranking"),
        )
        return {
            **result,
            "status": status,
            "reason": reason,
            "objective_reward": reward,
            **(
                {"within_noise": True}
                if reason == "paired difference within MDE"
                else {}
            ),
            **(
                {"consequence": card["decisions"][status]}
                if status in card["decisions"]
                else {}
            ),
        }
    saved = math.fsum(s["joint_seconds_saved"] for s in stats.values())
    mde = card.get("mde_seconds")
    within_noise = bool(
        gains == 0
        and type(mde) in (int, float)
        and math.isfinite(mde)
        and abs(saved) < mde
    )
    if gains > 0:
        status = "advance"
    elif within_noise:
        status = "revise"
    elif saved > 0:
        status = "advance"
    else:
        status = "revise"
    result = {
        **result,
        "status": status,
        "reason": (
            "paired difference within MDE"
            if within_noise
            else "paired development comparison"
        ),
        "consequence": card["decisions"][status],
    }
    if within_noise:
        result["within_noise"] = True
    return result


def assigned_plan(card, report, history, enrollment, **options):
    plan = decision(card, report, history, **options)
    if plan["status"] == "run":
        for slot in _slots(plan):
            ordinal = slot.pop("ordinal", len(history) + 1)
            slot["assignment_id"] = digest(
                canonical([enrollment, ordinal, slot]).encode()
            )
    return plan


def _slots(plan):
    if "assignments" in plan:
        return plan["assignments"]
    return [plan["next"]]


def episode_ids(row):
    seen = set()
    for name, value in row["evidence"].items():
        path = Path(name)
        if path.name != "result.json":
            continue
        requests = row["evidence"].get(str(path.with_name("requests.jsonl")))
        if requests:
            seen.add(
                digest(
                    canonical(
                        {"result.json": value, "requests.jsonl": requests}
                    ).encode()
                )
            )
    return seen


def historical_episodes(ledger):
    """Pin known development executions so re-wrapping their evidence cannot enroll them."""
    seen = set()
    for row in ledger.rows():
        if row["kind"] in ("measurement", "endpoint") and row["split"] == "dev":
            seen.update(episode_ids(row))
    return sorted(seen)


def replay_attempts(ledger, card, report, parent, state, attempt_file=None):
    """Recheck a snapshot and optional new observation without writing state."""
    history = state["attempts"]
    enrollment = sha(state["enrollment"])
    inputs = []
    for previous in history:
        ref = {
            k: previous["evidence"][k]
            for k in ("measurement", "invalid_run", "arm")
            if k in previous["evidence"]
        }
        inputs.append(({**previous, **ref}, previous))
    if attempt_file:
        new = parse(attempt_file.read_bytes())
        if "invalid_run" in new:
            new["invalid_run"] = str(
                (attempt_file.parent / new["invalid_run"]).resolve()
            )
        inputs.append((new, None))
    replay = []
    physical = {}
    for attempt, old in inputs:
        check(
            attempt["task"] in trial_tasks(card),
            "task outside development card",
        )
        item = collect(ledger, attempt, parent, report)
        # Keep pre-accounting frozen attempts byte-for-byte replayable.
        previous = old or physical.get(item["episode_sha256"])
        if previous is not None and "submitted" not in previous:
            item.pop("submitted", None)
        if previous is not None and "usage" not in previous:
            item.pop("usage", None)
            item.pop("termination", None)
        identity = item["episode_sha256"]
        check(
            identity not in state["historical_episodes"],
            "physical episode predates this prospective enrollment",
        )
        if old is None and physical.get(identity) == item:
            continue  # idempotent re-delivery of exactly this observation
        check(identity not in physical, "physical episode reused")
        if old is not None:
            check(old == item, "stored attempt differs from original evidence")
        plan = assigned_plan(card, report, replay, enrollment)
        check(
            plan["status"] == "run"
            and any(
                all(item[k] == v for k, v in slot.items()) for slot in _slots(plan)
            ),
            "attempt does not match next scheduled slot",
        )
        physical[identity] = item
        replay.append(item)
    return replay


def trial_stage(card, report, parent, *, episode_cap):
    """Pin the paired stage every method in one search study must share."""
    guard, target = card["guard_task"], card["target_task"]
    return {
        "parent_measurement": card["based_on"],
        "parent_config_sha256": report["base_config_sha256"],
        "guard_task": guard,
        "target_task": target,
        "controls_sha256": {
            task: digest(canonical(parent["cases"][task]["controls"]).encode())
            for task in trial_tasks(card)
        },
        "repeats": card["repeats"],
        "episode_cap": episode_cap,
    }


def schedule(ledger, args):
    from recipe_lab.loop import writer_lock  # noqa: PLC0415
    from recipe_lab.search.baselines import schedule_context  # noqa: PLC0415
    from recipe_lab.search.search_accounting import (  # noqa: PLC0415
        after_trial,
        before_trial,
        scoped_budget,
    )

    card, card_hash, report, parent = protocol(ledger, args.card)
    if card["schema"] == "recipe-lab-schedule-v1":
        gateway_evidence(args.card, card, report, parent)
    workspace = ledger.path.parent / "schedules" / card["study"]
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / "state.json"
    with writer_lock(workspace / "writer.lock"):
        state = {"card_sha256": card_hash, "attempts": []}
        if path.exists():
            state = parse(path.read_bytes())
        check(
            state["card_sha256"] == card_hash,
            "experiment card changed after enrollment",
        )
        history = state["attempts"]
        enroll = "enrollment" not in state
        registration = before_trial(
            ledger,
            card["study"],
            card_hash,
            report["candidate_sha256"],
            signature=report,
            stage=trial_stage(
                card,
                report,
                parent,
                episode_cap=parse(args.card.read_bytes())["budget_episodes"],
            ),
            binding=(
                (
                    sha(card["search_stage_sha256"]),
                    card["tree_node"]["class_id"],
                    card["mode"],
                    card["allocator_receipt"],
                    args.card,
                )
                if card["schema"] == "recipe-lab-schedule-v3"
                and "search_stage_sha256" in card
                else None
            ),
        )
        search_token = registration["enrollment"] if registration else None
        card = scoped_budget(card, registration)
        if enroll:
            check(
                not history,
                "legacy nonempty schedule lacks prospective assignments; retain as historical",
            )
            state["enrollment"] = secrets.token_hex(32)
            state["prefix_diagnostics_version"] = 2
            state["historical_episodes"] = historical_episodes(ledger)
            if search_token is not None:
                state["search_enrollment"] = search_token
        else:
            check(
                state.get("search_enrollment") == search_token,
                "search enrollment differs from scheduled study",
            )
        replay = replay_attempts(ledger, card, report, parent, state, args.attempt)
        context = schedule_context(
            ledger, card, parent, replay, report["candidate_sha256"]
        )
        plan = assigned_plan(
            card,
            report,
            replay,
            state["enrollment"],
            feedback=context,
            legacy_prefix_reason="prefix_diagnostics_version" not in state,
        )
        if enroll or len(replay) != len(history):
            state["attempts"] = replay
            if plan["status"] != "run":
                state["completed_after_record"] = ledger.rows()[-1]["record_id"]
                state["completed_at_ns"] = time.time_ns()
            with tempfile.NamedTemporaryFile(dir=workspace, delete=False) as f:
                staging = Path(f.name)
            try:
                staging.write_text(canonical(state) + "\n", encoding="utf-8")
                os.replace(staging, path)
            finally:
                staging.unlink(missing_ok=True)
        after_trial(
            ledger,
            card["study"],
            card_hash,
            plan["status"],
            plan["spent_episodes"],
            history=replay,
            baseline_acceptance=context.get("baseline_acceptance"),
            feedback=context.get("baseline_feedback"),
            sample=context.get("sample"),
            promotion=context.get("local_feedback", {}).get("immediate_parent"),
        )
        return {
            "study": card["study"],
            "card_sha256": card_hash,
            "state": str(path.resolve()),
            **context,
            **plan,
        }
