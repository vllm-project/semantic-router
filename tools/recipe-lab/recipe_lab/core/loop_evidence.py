"""Read a frozen DSH development run and pin the evidence behind each observation."""

import hashlib
import json
import math
import re
from collections import Counter, deque
from pathlib import Path

import yaml

from recipe_lab.evidence import execution_usage

# The replay receipts' HTTP convention and the near-stream-cutoff timing
# window (seconds) the evidence reader reports as incomplete-at-cutoff.
HTTP_OK = 200
NEAR_CUTOFF_LOW_S = 295
NEAR_CUTOFF_HIGH_S = 305


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pinned_file(parent, name, fingerprint):
    """Read one sibling file and verify the exact bytes named by a manifest."""
    check(
        isinstance(name, str)
        and Path(name).name == name
        and name not in {"", ".", ".."},
        "use a sibling metadata file",
    )
    path = (parent / name).resolve(strict=True)
    check(path.parent == parent.resolve(), "metadata file outside protocol directory")
    raw = path.read_bytes()
    check(digest(raw) == sha(fingerprint), "metadata fingerprint mismatch")
    return raw


def is_number(value):
    """A finite int or float - the shared bounded-numeric predicate."""
    return type(value) in (int, float) and math.isfinite(value)


OUTPUT_LIMIT_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
TRUNCATED_FINISH = {"length"}
FILTERED_FINISH = {"content_filter"}
AGENT_BUDGET_STOPS = {"agent_step_limit", "timeout", "max_tokens"}
VALIDATION_STOP = "validation_error_loop"
UNDELIVERED_STOPS = AGENT_BUDGET_STOPS | {VALIDATION_STOP}
# Unlike budget stops, interruptions need an independently pinned proof.
RECEIPT_STOPS = UNDELIVERED_STOPS | {"interrupted", "stopped"}
# Match AgentBench's DSH bridge tool-result window and repeat limit.
VALIDATION_WINDOW = 8
VALIDATION_REPEAT_LIMIT = 4


def call_evidence(request, reply):
    """Read the optional generation and stream fields of one receipt pair.

    `params` is the recorded request body and `wire_fields` the keys that
    reached the wire. The Router's applied value is only observable when the
    caller set it, so a missing or conflicting reservation stays None.
    """
    params = request.get("params")
    if not isinstance(params, dict):
        override = limit = effort = None
    else:
        fields = request.get("wire_fields")
        scoped = (
            set(fields)
            if isinstance(fields, list) and all(isinstance(key, str) for key in fields)
            else None
        )

        def present(key):
            return key in params and (scoped is None or key in scoped)

        limits = [params[key] for key in OUTPUT_LIMIT_KEYS if present(key)]
        usable = all(type(value) is int and value > 0 for value in limits)
        limit = limits[0] if limits and usable and len(set(limits)) == 1 else None
        value = params.get("reasoning_effort") if present("reasoning_effort") else None
        effort = value if isinstance(value, str) and value else None
        override = bool(limits) or effort is not None
    finish = reply.get("finish")
    finish = finish if isinstance(finish, str) else None
    done = reply.get("http") == HTTP_OK and reply.get("done") is True
    ttfb = reply.get("ttfb_ms")
    return {
        "explicit_override": override,
        "effective_max_tokens": limit,
        "reasoning_effort": effort,
        "completed": done,
        "truncated": done and finish in TRUNCATED_FINISH,
        "content_filtered": done and finish in FILTERED_FINISH,
        "ttfb_ms": ttfb if is_number(ttfb) and ttfb >= 0 else None,
    }


def timing_summary(values):
    """Describe recorded first-byte timings without inventing missing samples."""
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": median,
        "max": ordered[-1],
    }


def fit_status(requested, prompt, context_limit, output_limit):
    """Classify one request against the fast backend's token budget.

    `requested` is the caller's single unambiguous output reservation (or
    None), `prompt` the observed prompt-token estimate (or None); the two
    limits come from the backend card. Statuses are honest about unknown
    inputs: any missing piece yields `unknown`, never a rejection.
    """
    if requested is not None and output_limit is not None and requested > output_limit:
        return "requested_output_exceeds_output_limit"
    if (
        requested is not None
        and context_limit is not None
        and requested > context_limit
    ):
        return "requested_output_exceeds_context"
    if None in (requested, prompt, context_limit, output_limit):
        return "unknown"
    if prompt + requested > context_limit:
        return "source_token_estimate_exceeds_context"
    return "source_token_estimate_within_limits"


class InvalidExecutionError(ValueError):
    """An infrastructure failure cannot establish task quality."""


class ModelEndpointError(InvalidExecutionError):
    """The agent could not finish because its model endpoint stopped serving."""


class FrozenSplitMismatchError(ValueError):
    """The measurement cannot be shared in the requested dataset split."""


def packet_split(packet, requested):
    if "split" not in packet:
        # Historical packets relied on the importer's declared split.
        return requested or "dev"
    declared = packet["split"]
    if declared not in ("dev", "holdout"):
        raise FrozenSplitMismatchError("unrecognized split in frozen task packet")
    if requested is not None and requested != declared:
        raise FrozenSplitMismatchError(
            "requested split conflicts with frozen task packet"
        )
    return declared


def check_termination(termination, case):
    if termination == "model_endpoint_error":
        raise ModelEndpointError(
            f"{case}: model_endpoint_error invalidates the measurement"
        )
    if termination in {
        "runner_error",
        "grader_error",
        "judge_error",
        "official_verifier_timeout",
    }:
        raise InvalidExecutionError(
            f"{case}: {termination} invalidates the measurement"
        )


def check_runtime_result(result, case):
    check_termination(result["termination"], case)
    if any(result.get(k) for k in ("runner_error", "judge_error", "grader_error")):
        raise InvalidExecutionError(
            f"{case}: runner or grader reported an execution error"
        )


def sha(value):
    check(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
        "expected a SHA-256 fingerprint",
    )
    return value


def component(value):
    check(
        isinstance(value, str) and re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value),
        f"invalid task or arm name: {value!r}",
    )
    return value


def target(doc, public):
    check(doc.get("version") == "v0.5", "expected a v0.5 configuration")
    entries = [e for e in doc["entrypoints"] if public in e.get("model_names", [])]
    check(len(entries) == 1, "public model must resolve to exactly one entrypoint")
    name = entries[0]["recipe"]
    matches = [r for r in doc["recipes"] if r["name"] == name]
    check(len(matches) == 1, f"expected exactly one recipe named {name!r}")
    return matches[0]


def require_isolated(doc, public):
    recipe = target(doc, public)
    # Multiple model_names on one entrypoint are aliases of one deployment.
    # Independent entrypoints sharing a recipe still require an explicit split.
    owners = [e for e in doc["entrypoints"] if e["recipe"] == recipe["name"]]
    check(len(owners) == 1, "target recipe is shared with other public names")
    names = owners[0].get("model_names", [])
    check(
        isinstance(names, list)
        and all(isinstance(n, str) and n.strip() for n in names)
        and len(set(names)) == len(names)
        and all(
            not set(names).intersection(e["model_names"])
            for e in doc["entrypoints"]
            if e is not owners[0]
        ),
        "ambiguous or invalid public alias",
    )
    return recipe


class Files:
    def __init__(self):
        self.refs = {}

    def read(self, path):
        path = path.resolve(strict=True)
        data = path.read_bytes()
        fingerprint = digest(data)
        check(
            self.refs.setdefault(str(path), fingerprint) == fingerprint,
            "source receipt changed while recording",
        )
        return data

    def json(self, path):
        return json.loads(self.read(path))


def grade(score, expected):
    criteria = score["criteria"]
    if isinstance(criteria, list):
        pairs = [(item["name"], item["passed"]) for item in criteria]
    else:
        pairs = [(key, item["passed"]) for key, item in criteria.items()]
    actual = dict(pairs)
    check(
        expected
        and len(expected) == len(set(expected)) == len(pairs)
        and set(actual) == set(expected),
        "incomplete or duplicate grader criteria",
    )
    check(
        all(type(v) is bool for v in actual.values())
        and score["correct"] is all(actual.values()),
        "invalid strict grade",
    )
    return actual


def traffic(raw, result, public, cards, strong, *, require_complete=False):
    dispatch, responses = {}, {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["event"] not in ("dispatch", "response"):
            continue
        table = dispatch if row["event"] == "dispatch" else responses
        call = row["call"]
        check(call not in table, f"duplicate {row['event']} for call {call}")
        table[call] = row
    check(
        dispatch
        and set(dispatch) == set(responses)
        and len(dispatch) == result["model_requests"],
        "incomplete request receipts",
    )
    selected, returned = Counter(), Counter()
    tools = strong_tools = near_cutoff = incomplete = 0
    override_calls = unreadable = completed = truncated = filtered = 0
    limits, efforts, ttfb = Counter(), Counter(), []
    for call, request in dispatch.items():
        reply = responses[call]
        check(request["model"] == public, "public request model mismatch")
        model, upstream = reply.get("selected_model"), reply.get("returned_model")
        if require_complete:
            check(
                reply.get("http") == HTTP_OK and reply.get("done") is True,
                "unsubmitted task needs successful request receipts",
            )
        if reply.get("http") == HTTP_OK and reply.get("done") is True:
            check(
                model in cards and upstream,
                "complete stream lacks selected or returned model",
            )
        if model and upstream:
            check(
                model in cards and upstream in {model, cards[model]},
                "returned model differs from selection",
            )
        selected[model or "(missing)"] += 1
        returned[upstream or "(missing)"] += 1
        if request["last_role"] == "tool":
            tools += 1
            strong_tools += model == strong
        if reply.get("done") is not True:
            incomplete += 1
            if (
                reply.get("http") == HTTP_OK
                and NEAR_CUTOFF_LOW_S <= reply["elapsed_s"] <= NEAR_CUTOFF_HIGH_S
            ):
                near_cutoff += 1
        evidence = call_evidence(request, reply)
        if evidence["explicit_override"] is None:
            unreadable += 1
        elif evidence["explicit_override"]:
            override_calls += 1
        if evidence["effective_max_tokens"] is not None:
            limits[str(evidence["effective_max_tokens"])] += 1
        if evidence["reasoning_effort"] is not None:
            efforts[evidence["reasoning_effort"]] += 1
        completed += evidence["completed"]
        truncated += evidence["truncated"]
        filtered += evidence["content_filtered"]
        if evidence["ttfb_ms"] is not None:
            ttfb.append(evidence["ttfb_ms"])
    return {
        "selected_models": dict(selected),
        "returned_models": dict(returned),
        "tool_results": tools,
        "strong_tool_results": strong_tools,
        "near_300s_incomplete": near_cutoff,
        "incomplete_responses": incomplete,
        "generation": {
            "calls": len(dispatch),
            "explicit_override_calls": override_calls,
            "unreadable_calls": unreadable,
            "effective_max_tokens": {
                "values": dict(limits),
                "not_explicit_calls": len(dispatch) - sum(limits.values()),
            },
            "reasoning_effort": {
                "values": dict(efforts),
                "not_explicit_calls": len(dispatch) - sum(efforts.values()),
            },
        },
        "reliability": {
            "completed_calls": completed,
            "truncated_calls": truncated,
            "content_filtered_calls": filtered,
            "ttfb_ms": timing_summary(ttfb),
            "ttfb_unavailable_calls": len(dispatch) - len(ttfb),
        },
    }


def check_client(folder, public, window):
    # Read only the active model's effective fields. This file can contain
    # deployment-specific connection settings unrelated to a quality verdict.
    plugins = json.loads((folder / "provider.json").read_bytes())

    def config(name):
        entries = [x["config"] for x in plugins if x["id"] == name]
        check(len(entries) == 1, f"ambiguous or missing DSH plugin {name}")
        return entries[0]

    default = config("agent-default-model")
    check(default["model"] == public, "DSH default public model mismatch")
    provider = config("llm-pi-ai")["providers"][default["provider"]]
    matches = [m for m in provider["models"] if m["id"] == public]
    check(
        len(matches) == 1
        and type(matches[0].get("contextWindow")) is int
        and matches[0]["contextWindow"] == window,
        "DSH model window differs from gateway binding",
    )


def submission_receipt(native, grade, correct):
    """Unknown stays unknown. Every explicit receipt must agree with the verdict."""
    evidence = [r["submitted"] for r in (native, grade) if "submitted" in r]
    if not evidence:
        return {}
    check(
        all(type(v) is bool and v is evidence[0] for v in evidence)
        and (evidence[0] or not correct),
        "invalid or conflicting submission receipts",
    )
    return {"submitted": evidence[0]}


def submission_fields(case):
    """Project only audited grading or non-delivery receipts, never patch presence."""
    status = case.get("grade_status")
    if status in ("not_run_no_submission", "not_run_residual_patch"):
        check(case["correct"] is False, "unsubmitted work cannot be resolved")
        return submission_receipt(case, {"submitted": False}, False)
    if (
        status is None
        and type(case.get("total")) is int
        and type(case.get("passed")) is int
        and case["total"] > 0
        and 0 <= case["passed"] <= case["total"]
        and isinstance(case.get("failed"), list)
    ):
        return submission_receipt(case, {"submitted": True}, case["correct"])
    return {}


def _grade_summary(score, expected):
    checks = grade(score, expected)
    submission_receipt(score, {"submitted": True}, score["correct"])
    return {
        "correct": score["correct"],
        "passed": sum(checks.values()),
        "total": len(checks),
        "failed": [k for k, ok in checks.items() if not ok],
    }


def _posthoc_grade(evidence, case, criteria):
    receipt = json.loads(evidence["posthoc.json"])
    report = evidence["posthoc-report.json"]
    check(
        isinstance(receipt, dict)
        and receipt.get("instance_id") == case
        and receipt.get("patch_sha256") == digest(evidence["model.patch"])
        and type(receipt.get("judge_exit")) is int
        and receipt["judge_exit"] == 0
        and report.strip()
        and receipt.get("report_sha256") == digest(report)
        and isinstance(receipt.get("score"), dict),
        f"{case}: invalid posthoc grade evidence",
    )
    return _grade_summary(receipt["score"], criteria)


def _validation_events(raw, session, expected_tool, error):
    """Match the DSH bridge's four identical errors within eight tool results."""
    pending = {}
    seen = set()
    recent = deque(maxlen=VALIDATION_WINDOW)
    started = False
    terminal = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        check(isinstance(event, dict), "invalid DSH event")
        kind = event["type"]
        if not started:
            check(
                kind == "session" and event.get("sessionId") == session,
                "wrong DSH session",
            )
            started = True
            continue
        check(kind != "session", "multiple DSH sessions")
        if kind == "tool_call":
            key = event.get("callId")
            check(
                isinstance(key, str) and key and key not in seen,
                "missing or duplicate tool call ID",
            )
            seen.add(key)
            pending[key] = event["tool"]
            terminal = None
        elif kind == "tool_result":
            tool = pending.pop(event.get("callId"), None)
            check(tool, "unpaired tool result")
            matches = (
                tool == expected_tool
                and event.get("status") == "error"
                and event.get("result") == "Error: " + error
            )
            recent.append(matches)
            terminal = None
        elif kind == "status" and event.get("phase") == "turn_end":
            terminal = event.get("reason")
    check(
        not pending and sum(recent) >= VALIDATION_REPEAT_LIMIT,
        "validation stop lacks repeated matching DSH errors",
    )
    return terminal


def _validation_loop(task, status, raw):
    """Require a single lead agent and matching native and terminal failures."""
    failure = status.get("failure")
    topology = task.get("topology")
    check(
        isinstance(failure, dict) and isinstance(topology, dict),
        "missing DSH failure or topology",
    )
    session = failure.get("session_id")
    check(
        type(status.get("exit_code")) is int
        and status["exit_code"] == 1
        and failure.get("reason") == VALIDATION_STOP
        and isinstance(session, str)
        and session
        and topology.get("agent_ids") == [session]
        and topology.get("agent_roles") == {session: "lead"}
        and isinstance(task.get("session_id"), str)
        and task["session_id"]
        and topology.get("session_id") == task["session_id"],
        "validation stop lacks a matching DSH failure",
    )
    message = failure.get("message")
    check(isinstance(message, str), "missing validation failure message")
    match = re.fullmatch(
        r"Repeated invalid tool call ([^:]+): (invalid arguments: .+)", message
    )
    check(match, "unsupported validation failure")
    terminal = _validation_events(raw, session, *match.groups())
    check(
        isinstance(terminal, dict)
        and terminal.get("kind") == "error"
        and isinstance(terminal.get("error"), dict)
        and terminal["error"].get("message") == message,
        "validation stop lacks matching terminal event",
    )


def _stop_proof(files, folder, result, end, result_hash):
    """Verify the producer's terminal observation without interpreting tool logs."""
    receipt = folder / "unsubmitted.json"
    check(receipt.is_file(), "missing non-delivery proof")
    proof = files.json(receipt)
    check(
        isinstance(proof, dict)
        and files.refs[str(receipt.resolve())] == end.get("unsubmitted_proof_sha256")
        and proof.get("submitted") is False
        and proof.get("result") == "unresolved"
        and proof.get("termination") == result["termination"]
        and proof.get("classification") == end.get("classification")
        and proof.get("origin") in ("client", "agent", "policy", "plugin", "model"),
        "missing or conflicting non-delivery proof",
    )
    kind = component(proof.get("classification"))
    check_termination(kind, folder.parents[1].name)
    check_runtime_result(proof, folder.parents[1].name)
    sources = proof.get("proof")
    check(
        isinstance(sources, dict)
        and sources
        and all(isinstance(value, str) for value in sources.values()),
        "missing terminal source evidence",
    )
    # A producer can bind its proof after packaging the result, or bind the
    # underlying evidence in the result before issuing the end receipt.
    if "result_sha256" in proof:
        check(proof["result_sha256"] == result_hash, "proof belongs to another result")
    else:
        manifest = folder / "native-evidence.json"
        check(manifest.is_file(), "missing terminal source manifest")
        pins = files.json(manifest)
        check(
            files.refs[str(manifest.resolve())] == result.get("native_evidence_sha256")
            and isinstance(pins, dict)
            and all(sha(value) for value in pins.values())
            and set(sources.values()) <= set(pins.values())
            and end.get("native_status_sha256") in sources.values(),
            "terminal sources belong to another result",
        )
    root = folder.resolve() / "proof"
    for name, fingerprint in sources.items():
        path = root / component(name)
        check(
            path.is_file()
            and path.resolve() == path
            and digest(files.read(path)) == fingerprint,
            "missing or changed terminal source",
        )
    return kind


def delivery_outcome(files, folder, result, spec, *, legacy=False):
    """A completed grade and an audited stop are mutually exclusive."""
    path = folder / "execution-end.json"
    end = files.json(path) if path.exists() else {}
    result_hash = files.refs[str((folder / "result.json").resolve())]
    reason = result["termination"]
    check(
        isinstance(end, dict)
        and end.get("result_sha256", result_hash) == result_hash
        and end.get("termination", reason) == reason,
        "execution end belongs to another result or termination",
    )
    check_runtime_result(
        {**end, "termination": end.get("status", reason)}, folder.parents[1].name
    )
    flags = submission_receipt(result, end, False)
    check(
        "submitted" not in end or "result_sha256" in end,
        "submission receipt is not bound to a result",
    )
    has_proof = (
        "unsubmitted_proof_sha256" in end or (folder / "unsubmitted.json").exists()
    )
    if legacy:
        check(not has_proof, "ambiguous non-delivery proof formats")
        submission_receipt(flags, {"submitted": False}, False)
        return None  # The legacy adapter checks its original pinned artifacts.
    if flags.get("submitted") is not False:
        check(not has_proof, "conflicting non-delivery proof on a graded task")
        return None  # An independently verified grade is still required.
    check(
        result.get("submitted") is False
        and end.get("submitted") is False
        and end.get("result_sha256") == result_hash
        and end.get("termination") == reason
        and reason in RECEIPT_STOPS,
        "unverified non-delivery or unsupported termination",
    )
    _check_ungraded(folder, spec, result)
    outcome = _unsubmitted()
    if reason not in AGENT_BUDGET_STOPS or has_proof:
        outcome["terminal_class"] = _stop_proof(files, folder, result, end, result_hash)
    return outcome


def _unsubmitted():
    return {
        "correct": False,
        "grade_status": "not_run_no_submission",
        "passed": None,
        "total": None,
        "failed": [],
    }


def _check_ungraded(folder, spec, result):
    if result["termination"] == "timeout" and "author_agent_timeout_s" in spec:
        deadline = spec["author_agent_timeout_s"]
        check(
            is_number(deadline) and result["agent_seconds"] >= deadline > 0,
            "timeout before the declared agent deadline",
        )
    criteria = spec["expected_criteria"]
    check(
        isinstance(criteria, list)
        and criteria
        and all(isinstance(key, str) and key for key in criteria)
        and len(set(criteria)) == len(criteria),
        "unsubmitted task requires the planned grading criteria",
    )
    check(
        all(result.get(key) is None for key in ("grade", "judge_exit", "judge_sha256"))
        and not (folder / "grade/score.json").exists(),
        "conflicting grade on unsubmitted task",
    )


def _undelivered(files, folder, case, spec, result):
    """Count an evidenced AgentBench stop without inventing a grade."""
    reason = result["termination"]
    check(reason in UNDELIVERED_STOPS, "unsupported delivery failure")
    _check_ungraded(folder, spec, result)
    criteria = spec["expected_criteria"]
    pins = spec["undelivered"]
    required = {"task-result.json", "dsh-run-status.json", "model.patch"}
    if reason == VALIDATION_STOP:
        required.add("dsh.stdout.log")
    diagnostic = {"posthoc.json", "posthoc-report.json"}
    present = {name for name in diagnostic if (folder / name).exists()}
    check(
        (not present or present == diagnostic) and set(pins) == required | present,
        f"{case}: incomplete or unpinned stop evidence",
    )
    evidence = {}
    for name in sorted(pins):
        raw = files.read(folder / name)
        check(
            digest(raw) == pins[name],
            f"{case}: unsubmitted task evidence mismatch for {name}",
        )
        evidence[name] = raw
    task = json.loads(evidence["task-result.json"])
    status = json.loads(evidence["dsh-run-status.json"])
    patch = evidence["model.patch"]
    check(
        task.get("instance_id") == case
        and task.get("outcome") == "failed"
        and task.get("termination_reason") == status.get("termination_reason") == reason
        and is_number(task.get("duration_seconds"))
        and task["duration_seconds"] == result["agent_seconds"]
        and not task.get("error")
        and not status.get("error")
        and status.get("timed_out") is (reason == "timeout")
        and status.get("patch") == ("exported" if patch else "no_changes")
        and task.get("has_patch") is bool(patch)
        and type(task.get("patch_bytes")) is int
        and task["patch_bytes"] == len(patch)
        and (patch or not present),
        f"{case}: missing or conflicting stop evidence",
    )
    if reason == VALIDATION_STOP:
        _validation_loop(task, status, evidence["dsh.stdout.log"])
    outcome = _unsubmitted()
    if patch:
        outcome.update(
            grade_status="not_run_residual_patch", patch_sha256=digest(patch)
        )
    if present:
        outcome["posthoc_grade"] = _posthoc_grade(evidence, case, criteria)
    return outcome


def _episode_grade(files, folder, case, spec, result, protocol):
    if "undelivered" in spec:
        check(
            protocol["framework"] == "agentbench"
            and isinstance(spec["undelivered"], dict),
            f"{case}: unsubmitted task needs AgentBench evidence",
        )
        delivery_outcome(files, folder, result, spec, legacy=True)
        return _undelivered(files, folder, case, spec, result)
    stop = delivery_outcome(files, folder, result, spec)
    if stop is not None:
        return stop
    score = files.json(folder / "grade/score.json")
    check(
        type(result["judge_exit"]) is int
        and result["judge_exit"] == 0
        and result["grade"] == score,
        "missing or conflicting independent grade",
    )
    check(
        sha(result["judge_sha256"]) == spec["pinned_files"][spec["judge"][-1]],
        "task or judge fingerprint mismatch",
    )
    return _grade_summary(score, spec["expected_criteria"])


def episode(files, root, case, spec, arm, public, config_hash, info, cards, strong):
    name = component(case)
    folder = root / "runs" / name / arm / "main"
    result = files.json(folder / "result.json")
    check_runtime_result(result, name)
    protocol = files.json(folder / "protocol.json")
    binding = files.json(root / "bindings" / name / (arm + ".json"))
    check(
        binding["model"] == result["model"] == protocol["model"] == public
        and arm == result["arm"] == protocol["arm"],
        "binding/episode arm mismatch",
    )
    check(
        binding["source_sha256"] == config_hash, "wrong deployed source configuration"
    )
    active = sha(binding["active_runtime_hash"])
    window = binding["client_window"]
    check(type(window) is int and window > 0, "missing positive client window")
    check_client(folder, public, window)
    check(
        sha(protocol["runner_sha256"]) == info["runner_sha256"]
        and sha(protocol["verified_task_packet_sha256"])
        == files.refs[str((root / "frozen.json").resolve())],
        "runner or frozen packet identity mismatch",
    )
    check(
        sha(result["prompt_sha256"])
        == spec["instruction_sha256"]
        == protocol["prompt_sha256"],
        "task or judge fingerprint mismatch",
    )
    check(protocol["image"] == spec["image"], "task image mismatch")
    for key, declared in (
        ("official_agent_timeout_s", "author_agent_timeout_s"),
        ("official_verifier_timeout_s", "author_verifier_timeout_s"),
    ):
        check(
            protocol[key] == result[key] == spec[declared],
            "task timeout differs from frozen packet",
        )
    check(
        isinstance(result["agent_seconds"], (float, int))
        and not isinstance(result["agent_seconds"], bool)
        and math.isfinite(result["agent_seconds"])
        and result["agent_seconds"] > 0,
        "invalid task duration",
    )
    controls = {
        k: protocol[k]
        for k in (
            "dsh_version",
            "provider_impl_sha256",
            "runner_sha256",
            "request_limit",
            "configured_output_cap",
            "manual_retries",
            "prompt_mutations",
            "docker_network",
            "framework",
            "declared_environment",
            "applied_cpus",
            "applied_memory_mb",
            "storage",
        )
    }
    if "concurrency" in protocol:
        controls["concurrency"] = protocol["concurrency"]
    controls.update(
        client_window=window,
        case={
            k: spec[k]
            for k in (
                "expected_criteria",
                "instruction_sha256",
                "image",
                "author_agent_timeout_s",
                "author_verifier_timeout_s",
            )
        },
    )
    if (folder / "execution-start.json").is_file():
        files.read(folder / "execution-start.json")
    analysis = traffic(
        files.read(folder / "requests.jsonl"),
        result,
        public,
        cards,
        strong,
        require_complete="undelivered" in spec,
    )
    return dict(
        active_sha256=active,
        controls=controls,
        seconds=result["agent_seconds"],
        termination=result["termination"],
        **_episode_grade(files, folder, name, spec, result, protocol),
        **analysis,
    )


def read_run(args):
    root = Path(args.run).resolve() / "dsh"
    arm = component(args.arm)
    files = Files()
    config = Path(args.config).resolve()
    doc = yaml.safe_load(files.read(config))
    recipe = target(doc, args.public_model)
    cards = {
        m["name"]: m.get("provider_model_id") or m["name"]
        for m in doc["providers"]["models"]
    }
    check(args.strong in cards, "strong model missing from providers.models")
    info = files.json(root / "frozen.json")
    split = packet_split(info, args.split)
    check(
        info["replicates"] == 1 and info["cases"],
        "expected a frozen single replicate with tasks",
    )
    if "planned_tasks" in info:
        planned = info["planned_tasks"]
        check(
            isinstance(planned, list)
            and all(isinstance(task, str) for task in planned)
            and sorted(planned) == sorted(info["cases"]),
            "frozen cases must cover each planned task exactly once",
        )
    config_hash = files.refs[str(config)]
    cases = {
        case: episode(
            files,
            root,
            case,
            spec,
            arm,
            args.public_model,
            config_hash,
            info,
            cards,
            args.strong,
        )
        for case, spec in sorted(info["cases"].items())
    }
    check(
        len({x["active_sha256"] for x in cases.values()}) == 1,
        "active configuration changed between tasks",
    )
    run_root = root.parent
    roles = {args.strong: "strong"}
    pricing = {
        m["name"]: m["pricing"] for m in doc["providers"]["models"] if "pricing" in m
    }
    fast = getattr(args, "fast", None)
    if fast is not None:
        check(
            fast in cards and fast != args.strong,
            "fast model must be a distinct declared provider",
        )
        roles[fast] = "fast"
    if len(cases) == 1:
        for root_log in (
            run_root / "requests.jsonl",
            run_root.parent / "requests.jsonl",
        ):
            if root_log.is_file():
                files.read(root_log)
                break
    for case, observation in cases.items():
        for per_task in (
            run_root / case / "requests.jsonl",
            run_root.parent / case / "requests.jsonl",
        ):
            if per_task.is_file():
                files.read(per_task)
        folder = root / "runs" / case / arm / "main"
        observation["usage"] = execution_usage.receipt(
            dsh=files.read(folder / "requests.jsonl"),
            **execution_usage.native_sources(
                run_root, case, len(cases) == 1, files.read
            ),
            roles=roles,
            config=config_hash,
            pricing=pricing,
        )
    usage = execution_usage.summarize(
        {"usage": case["usage"], "seconds": case["seconds"], "strict": case["correct"]}
        for case in cases.values()
    )
    return {
        "kind": "measurement",
        "arm": arm,
        "split": split,
        "hypothesis": args.hypothesis,
        "based_on": args.based_on,
        "public_model": args.public_model,
        "strong_model": args.strong,
        **({"fast_model": fast} if fast else {}),
        "recipe": recipe["name"],
        "config": str(config),
        "config_sha256": config_hash,
        "cases": cases,
        "execution_usage": usage,
        "evidence": files.refs,
    }
