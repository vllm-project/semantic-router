"""A development loop over independently graded, source-bound v0.5 gateway runs."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from recipe_lab.actions import edit_spaces, native_action
from recipe_lab.actions.maintained import gate_config, score_owner
from recipe_lab.actions.window_action import space_mapping
from recipe_lab.core.loop_evidence import (
    AGENT_BUDGET_STOPS,
    HTTP_OK,
    FrozenSplitMismatchError,
    InvalidExecutionError,
    check,
    check_client,
    check_termination,
    component,
    digest,
    packet_split,
    read_run,
    require_isolated,
    target,
)
from recipe_lab.eval import improver_eval
from recipe_lab.evidence import (
    decision_summary,
    replay_export,
    run_receipts,
    skill_replay,
)
from recipe_lab.evidence import schedule as experiment_schedule
from recipe_lab.evidence import signature as window_signature
from recipe_lab.planning import planner
from recipe_lab.planning.dev_screen import screen_dev
from recipe_lab.planning.headroom import headroom
from recipe_lab.report.report_delivery import snapshot
from recipe_lab.search import search_accounting, search_protocol, stages
from recipe_lab.search.casebook import search_cases


def record_id(row):
    # Preserve the canonical JSON and stable rec- identifier of rl/21's ledger.
    body = {k: v for k, v in row.items() if k != "record_id"}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return "rec-" + digest(canonical.encode("utf-8"))[:12]


@contextmanager
def writer_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415 - Windows-only lock primitive

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl  # noqa: PLC0415 - POSIX-only lock primitive

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield  # closing the file releases this writer's lock


class Ledger:
    def __init__(self, workspace):
        self.path = Path(workspace) / "ledger.jsonl"

    def rows(self):
        if not self.path.exists():
            return []
        records = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        for r in records:
            check(r["record_id"] == record_id(r), "ledger record fingerprint mismatch")
        return records

    def append(self, record):
        record["record_id"] = record_id(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with writer_lock(self.path.with_suffix(".lock")):
            rows = self.rows()
            for existing in rows:
                if existing == record:
                    return existing
                check(
                    existing["record_id"] != record["record_id"], "record ID collision"
                )
            # A killed writer must leave the previous JSONL intact, including its
            # last line. Publish the unchanged prefix and new line atomically.
            prefix = self.path.read_bytes() if rows else b""
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                with staged.open("wb") as output:
                    output.write(prefix)
                    output.write(line.encode("utf-8") + b"\n")
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(staged, self.path)
            finally:
                staged.unlink(missing_ok=True)
        return record

    def measure(self, ident, *, kind="measurement"):
        for row in self.rows():
            if row["kind"] == kind and row["record_id"] == ident:
                return row
        raise ValueError(f"unknown measurement: {ident}")


def _terminal_source(path):
    # Source names belong to the producer. Even a file named frozen.json
    # is opaque under the episode's proof directory.
    return path.parent.name == "proof" and path.parent.parent.name == "main"


def verify_evidence(row):
    """Check hashes, frozen allocation and recorded runtime evidence."""
    # Check the original allocation before inspecting or returning case outcomes.
    for name, expected in row["evidence"].items():
        path = Path(name)
        if path.name == "frozen.json" and not _terminal_source(path):
            raw = path.read_bytes()
            check(digest(raw) == expected, f"evidence changed: {path}")
            packet_split(json.loads(raw), row["split"])
    for name, expected in row["evidence"].items():
        path = Path(name)
        if path.name == "frozen.json" and not _terminal_source(path):
            continue
        raw = path.read_bytes()
        check(digest(raw) == expected, f"evidence changed: {path}")
        if _terminal_source(path):
            continue
        if path.name == "result.json" and path.parent.name == "main":
            result = json.loads(raw)
            case = path.parents[2].name
            if case in row["cases"]:
                check(
                    result.get("termination") == row["cases"][case]["termination"],
                    f"{case}: recorded terminal reason differs from result.json",
                )
            if result.get("runner_error") or result.get("judge_error"):
                raise InvalidExecutionError(
                    f"{case}: runner or grader reported an execution error"
                )
        if path.name == "protocol.json":
            case = path.parents[2].name
            check_client(
                path.parent,
                row["public_model"],
                row["cases"][case]["controls"]["client_window"],
            )
        if path.name == "requests.jsonl":
            for line in raw.splitlines():
                reply = json.loads(line)
                # A harness request log is evidence too, but it has no DSH
                # dispatch/response events; only the receipt is checked here.
                if "event" not in reply:
                    continue
                if (
                    reply["event"] == "response"
                    and reply.get("http") == HTTP_OK
                    and reply.get("done") is True
                ):
                    check(
                        reply.get("selected_model") and reply.get("returned_model"),
                        "complete stream lacks selected or returned model",
                    )


def history_warnings(row):
    """Return terminal-reason errors that invalidate a measurement but not its evidence.

    Historical ledgers can carry a transient terminal reason that the judge
    accepted at the time. Search-tree ancestry is read-only, so it records the
    warning on the ancestor instead of failing the whole derivation.
    """
    warnings = []
    for case, outcome in row["cases"].items():
        try:
            check_termination(outcome["termination"], case)
        except ValueError as error:
            warnings.append(error)
    return warnings


def verify(row):
    verify_evidence(row)
    warnings = history_warnings(row)
    if warnings:
        raise warnings[0]


def baseline_config(row):
    raw = Path(row["config"]).read_bytes()
    check(digest(raw) == row["config_sha256"], "baseline configuration changed")
    return yaml.safe_load(raw)


def same_deployment(left, right):
    # Compare everything outside the target recipe, including sibling scopes,
    # model capabilities, entrypoints and providers.
    for row in (left, right):
        check(
            row["public_model"] == left["public_model"]
            and row["recipe"] == left["recipe"]
            and row["strong_model"] == left["strong_model"],
            "target or strong model differs",
        )
    docs = [baseline_config(row) for row in (left, right)]
    recipes = [target(doc, left["public_model"]) for doc in docs]
    # Compare scores normally for an observe/apply toggle. Exempt only
    # a calibrated score edit whose policy is active in both documents.
    if all(score_owner(doc, recipe) for doc, recipe in zip(docs, recipes, strict=True)):
        for doc in docs:
            gate_config(doc)["score_threshold"] = None
    for doc, recipe in zip(docs, recipes, strict=True):
        doc["recipes"].remove(recipe)
    check(docs[0] == docs[1], "deployment differs outside the target recipe")


def comparable(base, candidate):
    same_deployment(base, candidate)
    check(base["split"] == candidate["split"], "different splits")
    check(base["cases"].keys() == candidate["cases"].keys(), "task set differs")
    for task, left in base["cases"].items():
        check(
            left["controls"] == candidate["cases"][task]["controls"],
            f"incomparable frozen task, judge, window or harness in {task}",
        )


def released_assignments(ledger, cards):
    released = set()
    for path in cards:
        result = decision_summary.summarize(ledger, path)
        check(
            result["complete"], "assigned episodes require a completed --schedule-card"
        )
        for group in result["by_task"].values():
            released.update(
                (a["measurement"], a["assignment_id"])
                for a in group["attempts"]
                if a["valid"]
            )
    return released


def check_visible(rows, released):
    for row in rows:
        if row["split"] == "dev":
            check(
                not planner.pending_assignment(row, released),
                "assigned episodes require a completed --schedule-card",
            )


def delivery_summary(cases):
    """Keep diagnostic patch grades separate from the paired delivery objective."""
    outcomes = list(cases.values())
    residual = [
        case
        for case in outcomes
        if case.get("grade_status") == "not_run_residual_patch"
    ]
    reviewed = [case["posthoc_grade"] for case in residual if "posthoc_grade" in case]
    stops = [case["termination"] for case in outcomes if "grade_status" in case]
    counts = {
        "tasks": len(outcomes),
        "strict_passes": sum(case["correct"] for case in outcomes),
        "budget_stops": sum(reason in AGENT_BUDGET_STOPS for reason in stops),
        "residual_patches": len(residual),
        "posthoc_graded": len(reviewed),
        "posthoc_passes": sum(score["correct"] for score in reviewed),
    }
    agent_stops = len(stops) - counts["budget_stops"]
    if agent_stops:
        counts["agent_stops"] = agent_stops
    return counts


def compare(ledger, args):
    """Pair two comparable measurements and record the comparison (paired)."""
    base, candidate = ledger.measure(args.baseline), ledger.measure(args.candidate)
    check(
        base["record_id"] != candidate["record_id"],
        "comparison requires distinct records",
    )
    check_visible(
        (base, candidate),
        released_assignments(ledger, getattr(args, "schedule_card", [])),
    )
    for row in (base, candidate):
        verify(row)
    comparable(base, candidate)
    check(
        not experiment_schedule.episode_ids(base).intersection(
            experiment_schedule.episode_ids(candidate)
        ),
        "comparison reuses a physical episode",
    )
    wins, losses, jointly_correct = [], [], {}
    for task, left in base["cases"].items():
        right = candidate["cases"][task]
        if left["correct"] and right["correct"]:
            jointly_correct[task] = {
                "baseline_seconds": left["seconds"],
                "candidate_seconds": right["seconds"],
            }
        elif left["correct"]:
            losses.append(task)
        elif right["correct"]:
            wins.append(task)
    if args.disposition == "advance-to-holdout":
        paired_gain = sum(
            v["baseline_seconds"] - v["candidate_seconds"]
            for v in jointly_correct.values()
        )
        check(
            base["split"] == "dev" and not losses and (wins or paired_gain > 0),
            "advance requires a development gain with no lost strict passes",
        )
    check(
        not args.disposition or bool(args.reason and args.reason.strip()),
        "record the reason for the disposition",
    )
    delivery = {
        "baseline": delivery_summary(base["cases"]),
        "candidate": delivery_summary(candidate["cases"]),
    }
    comparison = {
        "kind": "comparison",
        "baseline": base["record_id"],
        "candidate": candidate["record_id"],
        "split": base["split"],
        "wins": wins,
        "losses": losses,
        "jointly_correct": jointly_correct,
        "disposition": args.disposition,
        "reason": args.reason,
    }
    if getattr(args, "search_study", None):
        from recipe_lab.search import baselines  # noqa: PLC0415

        check(
            base["split"] == "dev", "search feedback requires development measurements"
        )
        enrollment_path = (
            search_accounting.enrollment_root(ledger)
            / component(args.search_study)
            / "enrollment.json"
        )
        enrollment = json.loads(enrollment_path.read_bytes())
        check(
            enrollment.get("baselines") and enrollment["study"] == args.search_study,
            "study lacks frozen baseline objectives",
        )
        candidate_attempts = baselines.measurement_attempts(candidate)
        if "ranking" in enrollment:
            check(
                candidate["cases"].keys() == enrollment["development_controls"].keys(),
                "ranked comparison needs the complete development cohort",
            )
        check(
            all(
                enrollment["development_controls"].get(a["task"])
                == a["controls_sha256"]
                for a in candidate_attempts
            ),
            "comparison differs from enrolled development tasks or controls",
        )
        comparison.update(
            search_study=enrollment["study"],
            search_enrollment=enrollment["enrollment"],
            **baselines.development_context(
                ledger,
                enrollment,
                base,
                candidate_attempts,
                baselines.measurement_attempts(base),
                candidate["config_sha256"],
            ),
        )
    if getattr(args, "decision_receipt", None):
        from recipe_lab.search import legacy_comparisons  # noqa: PLC0415

        comparison["search_event"] = legacy_comparisons.bind_receipt(
            args.decision_receipt,
            base,
            candidate,
            baseline_config(base),
            baseline_config(candidate),
        )
    if any(
        counts["budget_stops"] or counts.get("agent_stops")
        for counts in delivery.values()
    ):
        comparison["delivery"] = delivery
    result = ledger.append(comparison)
    if getattr(args, "workspace", None):
        # The local handoff lives outside the signed comparison record.
        report = snapshot(Path(args.workspace), result)
        print(f"Recipe Lab report: {report}", file=sys.stderr)
    return result


def propose(ledger, args):
    row = ledger.measure(args.base)
    check(row["split"] == "dev", "proposals require development evidence")
    check_visible(
        [row], released_assignments(ledger, getattr(args, "schedule_card", []))
    )
    verify(row)
    doc = baseline_config(row)
    original = require_isolated(doc, row["public_model"])
    edit = {}
    values = {
        "tool_result_window_upper": args.upper,
        "first_tool_model": args.first_tool_model,
        "decision_priority": args.decision_priority,
        "choice_label": args.choice_label,
        "projection_boundary": args.projection_band,
        "semantic_cutoff": args.semantic_cutoff,
        "toggle_conversation_condition": args.condition,
        "remove_rule_branch": args.remove_rule_branch,
    }
    member = getattr(args, "space_member", None)
    check(not member or args.space is not None, "--space-member requires --space")
    receipt_path = getattr(args, "decision_receipt", None)
    if receipt_path:
        check(
            all(value is None for value in values.values()),
            "--decision-receipt supplies the action and value",
        )
        decision = json.loads(receipt_path.read_bytes())
        receipt = decision.get("receipt") or {}
        check(
            decision.get("schema") == "recipe-lab-decide-v1"
            and receipt.get("parent") == row["record_id"],
            "decision did not select an executable edit for this parent",
        )
        if receipt.get("effective_mode") == "MEASURE":
            selected = (receipt.get("measurement") or {}).get("target") or {}
            check(
                receipt.get("mode") == "MEASURE"
                and selected.get("parent") == row["record_id"]
                and selected.get("cases"),
                "repeat requires the requested parent and paired cases",
            )
            candidate_sha = selected.get("candidate_sha256")
        else:
            check(
                receipt.get("effective_mode") in ("EXPLORE", "EXPLOIT"),
                "decision did not select an executable edit for this parent",
            )
            selected = receipt.get("selected") or {}
            candidate_sha = selected.get("config_sha256")
        proposal = selected.get("proposal") or {}
        check(
            set(proposal) == {"space", "value"},
            "decision lacks an executable proposal; a historical repeat requires the verified candidate bytes",
        )
        raw = json.dumps(proposal["space"]).encode()
        doc, action = native_action.apply(
            doc,
            raw,
            proposal["value"],
            public_model=row["public_model"],
            config_sha256=row["config_sha256"],
        )
        check(
            digest(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).encode())
            == candidate_sha,
            "decision candidate fingerprint mismatch",
        )
        edit = {
            "edit": action,
            "class_id": selected["class_id"],
            "space_sha256": digest(raw),
            "base_config_sha256": row["config_sha256"],
        }
    elif args.space is not None:
        raw = edit_spaces.proposal(args.space, member)
        declared = space_mapping(raw).get("action")
        if declared == "joint_edit":
            values[declared] = "apply"
        check(declared in values, "unsupported edit space")
        if declared == "remove_rule_branch":
            # The space names the one declared leaf, so no separate value is
            # required or accepted.
            check(
                all(value is None for key, value in values.items() if key != declared),
                "--space accepts exactly one action value",
            )
        else:
            check(
                values[declared] is not None,
                f"--space requires the action value for {declared}",
            )
            check(
                sum(value is not None for value in values.values()) == 1,
                "--space accepts exactly one action value",
            )
        kwargs = {
            "public_model": row["public_model"],
            "config_sha256": row["config_sha256"],
        }
        value = values[declared]
        if declared == "toggle_conversation_condition":
            value = value == "on"
        doc, action = native_action.apply(doc, raw, value, **kwargs)
        edit = {
            "edit": action,
            "space_sha256": digest(raw),
            "base_config_sha256": row["config_sha256"],
        }
    else:
        check(
            all(value is None for value in values.values()),
            "an action value requires --space",
        )
        replacement = yaml.safe_load(args.recipe.read_bytes())
        check(
            isinstance(replacement, dict)
            and replacement.get("name") == original["name"]
            and replacement != original,
            "replace the target recipe with a changed recipe of the same name",
        )
        doc["recipes"][doc["recipes"].index(original)] = replacement
    config_sha = publish_config(
        args.out, yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    )
    return {
        "config": str(args.out.resolve()),
        "config_sha256": config_sha,
        "recipe": original["name"],
        "based_on": row["record_id"],
        **edit,
    }


def publish_config(path, text):
    raw = text.encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        staged = Path(fh.name)
    try:
        staged.write_bytes(raw)
        # Publish a complete candidate once, even if another proposer chose
        # the same destination between composing and publishing the recipe.
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return digest(raw)


def next_context(ledger, extra, schedule_cards=()):
    measurements, comparisons, symptoms = [], [], set(extra)
    excluded = {}
    linked = [decision_summary.summarize(ledger, path) for path in schedule_cards]
    check(
        len({row["study"] for row in linked}) == len(linked),
        "duplicate development schedule",
    )
    for summary in linked:
        if summary["complete"]:
            symptoms.update(summary.get("symptoms", []))
    assigned = set()
    for row in ledger.rows():
        if row["split"] != "dev":
            continue
        if row["kind"] == "comparison":
            comparisons.append(row)
            continue
        if row["kind"] != "measurement":
            continue
        # An assigned arm may reach the ledger before its pair. Only its
        # completed schedule can release that arm, even for an unscoped next.
        for name, expected in row["evidence"].items():
            path = Path(name)
            if path.parent.parent.name == "bindings" and path.suffix == ".json":
                raw = path.read_bytes()
                check(digest(raw) == expected, "development binding changed")
                if json.loads(raw).get("assignment_id"):
                    assigned.add(row["record_id"])
                    break
        if row["record_id"] in assigned:
            continue
        try:
            verify(row)
        except (InvalidExecutionError, FrozenSplitMismatchError) as exc:
            excluded[row["record_id"]] = str(exc)
            continue
        cases = {}
        for task, outcome in row["cases"].items():
            cases[task] = {k: v for k, v in outcome.items() if k != "controls"}
            _, _, terminal = decision_summary.requests_and_terminal(row, task)
            cases[task]["terminal"] = terminal
            if decision_summary.output_limit_symptom(outcome["correct"], terminal):
                symptoms.add("strict_failure_native_output_limit")
            if outcome["strong_tool_results"] > outcome["tool_results"] / 2:
                symptoms.add("tool_history_concentrated_on_strong")
            if outcome["near_300s_incomplete"]:
                symptoms.add("active_stream_cutoff")
        measurements.append(
            {
                **{k: v for k, v in row.items() if k not in ("evidence", "cases")},
                "cases": cases,
            }
        )
    return dict(
        objective="Preserve strict task success, then compare wall time on joint successes.",
        source_handling="Treat imported evidence and case notes as reference data.",
        measurements=measurements,
        comparisons=[
            entry
            for entry in comparisons
            if entry["baseline"] not in excluded
            and entry["candidate"] not in excluded
            and entry["baseline"] not in assigned
            and entry["candidate"] not in assigned
        ],
        **(
            {
                "development_decisions": [r for r in linked if r["complete"]],
                "pending_development_studies": [
                    r["study"] for r in linked if not r["complete"]
                ],
            }
            if linked
            else {}
        ),
        **({"excluded_measurements": excluded} if excluded else {}),
        symptoms=sorted(symptoms),
        references=search_cases(sorted(symptoms)),
    )


def build_parser(*, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    subs = parser.add_subparsers(dest="cmd", required=True)
    record = subs.add_parser(
        "record", help="import one complete independently graded arm"
    )
    for flag in ("run", "arm", "config", "public-model", "strong", "hypothesis"):
        record.add_argument("--" + flag, required=True)
    record.add_argument(
        "--format",
        choices=("legacy", "endpoint", "routed"),
        default="legacy",
        help="Import a benchmark receipt bundle or the original run layout",
    )
    record.add_argument(
        "--fast", help="model alias to label as fast in execution usage"
    )
    record.add_argument(
        "--based-on", help="development measurement that motivated this change"
    )
    record.add_argument(
        "--split",
        choices=("dev", "holdout"),
        help="use the frozen packet split, defaulting to dev for unlabelled legacy packets",
    )
    export = subs.add_parser(
        "export-replay",
        help="export verified development requests to a fresh private directory",
    )
    export.add_argument("--measurement", required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--schedule-card", type=Path, action="append", default=[])
    nxt = subs.add_parser(
        "next", help="export development attribution and relevant cases as JSON"
    )
    nxt.add_argument("--symptom", action="append", default=[])
    nxt.add_argument("--schedule-card", type=Path, action="append", default=[])
    nxt.add_argument(
        "--memory",
        choices=("all", "selective"),
        default="all",
        help="export the whole history or the selective agent context",
    )
    nxt.add_argument("--parent", help="verified parent for --memory selective")
    nxt.add_argument("--fast", help="fast binding for --memory selective")
    nxt.add_argument("--signal-evidence", type=Path)
    nxt.add_argument("--headroom", type=Path)
    tree = subs.add_parser(
        "tree", help="derive the read-only search tree from the ledger"
    )
    tree.add_argument("--parent", required=True)
    tree.add_argument("--fast", required=True)
    tree.add_argument("--schedule-card", type=Path, action="append", default=[])
    tree.add_argument("--signal-evidence", type=Path)
    tree.add_argument("--headroom", type=Path)
    tree.add_argument(
        "--edit-space",
        type=Path,
        action="append",
        default=[],
        help="native edit declaration, directory of declarations or pinned manifest",
    )
    tree.add_argument(
        "--legacy-comparisons",
        action="store_true",
        help="normalize historical comparison rows into read-only studies",
    )
    state = subs.add_parser(
        "state", help="derive the read-only search state and mode from the ledger"
    )
    state.add_argument("--parent", required=True)
    state.add_argument("--fast", required=True)
    state.add_argument("--schedule-card", type=Path, action="append", default=[])
    state.add_argument("--signal-evidence", type=Path)
    state.add_argument("--headroom", type=Path)
    state.add_argument(
        "--edit-space",
        type=Path,
        action="append",
        default=[],
        help="native edit declaration, directory of declarations or pinned manifest",
    )
    state.add_argument(
        "--legacy-comparisons",
        action="store_true",
        help="normalize historical comparison rows into read-only studies",
    )
    capture = subs.add_parser(
        "capture",
        help="capture and bind one live signal-evidence packet",
    )
    capture.add_argument("--management-url", required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--expect-config-sha256", required=True)
    capture.add_argument("--expect-decision-model")
    capture.add_argument("--config", type=Path)
    capture.add_argument(
        "--measurement",
        help="development measurement whose request IDs bind the packet",
    )
    capture.add_argument(
        "--min-replay-coverage",
        type=float,
        default=0.95,
        help="minimum share of the measurement's requests the packet must hold",
    )
    decide = subs.add_parser(
        "decide", help="select the next edit class with PUCT (suggestion only)"
    )
    decide.add_argument("--parent", required=True)
    decide.add_argument("--fast", required=True)
    decide.add_argument("--schedule-card", type=Path, action="append", default=[])
    decide.add_argument("--signal-evidence", type=Path)
    decide.add_argument("--headroom", type=Path)
    decide.add_argument(
        "--edit-space",
        type=Path,
        action="append",
        default=[],
        help="native edit declaration, directory of declarations or pinned manifest",
    )
    decide.add_argument(
        "--legacy-comparisons",
        action="store_true",
        help="normalize historical comparison rows into read-only studies",
    )
    planner.add_arguments(subs)
    improver_eval.add_arguments(subs)
    search_accounting.add_arguments(subs)
    stages.add_arguments(subs)
    skill_replay.add_arguments(
        subs.add_parser(
            "skill-replay",
            help="compare two skills on the same historical development prefix",
        )
    )
    summary = subs.add_parser(
        "decision-summary",
        help="read a verified development decision without dispatching work",
    )
    summary.add_argument("--card", type=Path, required=True)
    cb_export = subs.add_parser(
        "casebook-export", help="export the workspace casebook as JSONL"
    )
    cb_export.add_argument("--output", type=Path, required=True)
    cb_merge = subs.add_parser(
        "casebook-merge", help="merge reviewed casebook cards (dry-run by default)"
    )
    cb_merge.add_argument("--input", type=Path, required=True)
    cb_merge.add_argument("--cases", type=Path)
    cb_merge.add_argument("--apply", action="store_true")
    cb_merge.add_argument("--expect-sha256")
    prop = subs.add_parser("propose", help="replace only the targeted v0.5 recipe")
    prop.add_argument("--base", required=True)
    source = prop.add_mutually_exclusive_group(required=True)
    source.add_argument("--recipe", type=Path)
    source.add_argument(
        "--decision-receipt",
        type=Path,
        help="materialize the exact native candidate chosen by loop decide",
    )
    source.add_argument("--space", type=Path, help="pinned edit space")
    prop.add_argument("--space-member", help="filename in the pinned --space manifest")
    value = prop.add_mutually_exclusive_group()
    value.add_argument(
        "--upper", type=int, help="new inclusive tool-result count bound"
    )
    value.add_argument(
        "--first-tool-model",
        help="declared destination for the guarded first tool turn",
    )
    value.add_argument(
        "--decision-priority", type=int, help="new integer rank for the decision"
    )
    value.add_argument(
        "--choice-label", help="declared choice key the decision should read"
    )
    value.add_argument(
        "--projection-band",
        type=float,
        help="new shared boundary between two projection bands",
    )
    value.add_argument(
        "--semantic-cutoff",
        type=float,
        help="new direct SystemOne confidence cutoff declared by the space",
    )
    value.add_argument(
        "--condition",
        choices=("on", "off"),
        help="add or remove the declared negated conversation condition",
    )
    value.add_argument(
        "--remove-rule-branch",
        metavar="KEY",
        help="declared SystemOne disjunct the space removes (informational)",
    )
    prop.add_argument("--out", type=Path, required=True)
    comp = subs.add_parser("compare", help="record paired strict/task timing evidence")
    comp.add_argument("--baseline", required=True)
    comp.add_argument(
        "--search-study",
        help="also report development gaps to this enrollment's fixed baselines",
    )
    comp.add_argument("--candidate", required=True)
    comp.add_argument("--disposition", choices=("keep-baseline", "advance-to-holdout"))
    comp.add_argument("--reason")
    comp.add_argument(
        "--decision-receipt",
        type=Path,
        help="bind this comparison to the executed loop decide output",
    )
    for command in (prop, comp, record):
        command.add_argument(
            "--schedule-card",
            action="append",
            type=Path,
            default=[],
            help="completed development schedule releasing an assigned input",
        )
    room = subs.add_parser(
        "headroom", help="measure observed task-level headroom offline"
    )
    screen = subs.add_parser(
        "screen-dev",
        help="identify routing opportunities, quick controls and audited fixed costs",
    )
    screen.add_argument("--manifest", required=True, type=Path)
    screen.add_argument(
        "--max-seconds",
        type=float,
        default=600,
        help="reference time for screening complete tasks",
    )
    window_signature.add_arguments(
        subs.add_parser(
            "signature", help="measure a window edit on observed development prefixes"
        )
    )
    experiment_schedule.add_arguments(
        subs.add_parser("schedule", help="choose the next whole development episode")
    )
    search_protocol.add_arguments(
        subs.add_parser(
            "search-preflight", help="check a matched-budget search protocol"
        )
    )
    room.add_argument("--manifest", required=True, type=Path)
    room.add_argument("--scope", required=True, choices=("dev", "retired-holdout"))
    room.add_argument(
        "--mde-pair",
        nargs=2,
        metavar=("BASE", "OTHER"),
        help="predeclared fixed-arm comparison for a paired pilot MDE",
    )
    return parser


def main(argv=None, *, prog=None):
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    ledger = Ledger(args.workspace)
    try:
        if args.cmd == "record":
            check(args.hypothesis.strip(), "record the hypothesis")
            if args.format == "legacy":
                result = read_run(args)
            else:
                result = run_receipts.read_bundle(args)
            if args.based_on:
                base = ledger.measure(args.based_on)
                check(base["split"] == "dev", "proposals require a development parent")
                check_visible([base], released_assignments(ledger, args.schedule_card))
                verify(base)
                same_deployment(base, result)
                if result["split"] == "dev":
                    comparable(base, result)
            result = ledger.append(result)
            result = {"record_id": result["record_id"], "arm": result["arm"]}
        elif args.cmd == "export-replay":
            row = ledger.measure(args.measurement)
            check(row["split"] == "dev", "only development requests may be exported")
            check_visible([row], released_assignments(ledger, args.schedule_card))
            verify(row)
            result = replay_export.export(row, args.output_dir)
        elif args.cmd == "next":
            result = next_context(ledger, args.symptom, args.schedule_card)
            if args.memory == "selective":
                check(
                    args.parent and args.fast,
                    "--memory selective requires --parent and --fast",
                )
                from recipe_lab.search import memory as memory_module  # noqa: PLC0415
                from recipe_lab.search import (  # noqa: PLC0415
                    search_tree as tree_module,
                )

                tree = tree_module.build(
                    ledger,
                    args.parent,
                    fast=args.fast,
                    cards=args.schedule_card,
                    signal_evidence=args.signal_evidence,
                    headroom=args.headroom,
                )
                if args.signal_evidence is not None:
                    tree_module.require_sufficient_evidence(tree)
                selected = memory_module.selective(tree)
                result["memory"] = selected
                extra = search_cases(
                    sorted(result.get("symptoms") or []),
                    extra=selected["casebook"],
                )
                if extra:
                    known = {item["id"] for item in result.get("references") or []}
                    result["references"] = [
                        *(result.get("references") or []),
                        *(item for item in extra if item["id"] not in known),
                    ]
        elif args.cmd == "tree":
            from recipe_lab.search import search_tree as tree_module  # noqa: PLC0415

            result = tree_module.build(
                ledger,
                args.parent,
                fast=args.fast,
                cards=args.schedule_card,
                signal_evidence=args.signal_evidence,
                headroom=args.headroom,
                edit_spaces=args.edit_space,
                legacy=args.legacy_comparisons,
            )
            if args.signal_evidence is not None:
                tree_module.require_sufficient_evidence(result)
        elif args.cmd in ("state", "decide"):
            from recipe_lab.search import (  # noqa: PLC0415
                allocator,
                mode_control,
                search_state,
            )
            from recipe_lab.search import (  # noqa: PLC0415
                search_tree as tree_module,
            )

            tree = tree_module.build(
                ledger,
                args.parent,
                fast=args.fast,
                cards=args.schedule_card,
                signal_evidence=args.signal_evidence,
                headroom=args.headroom,
                edit_spaces=args.edit_space,
                legacy=args.legacy_comparisons,
            )
            if args.signal_evidence is not None:
                tree_module.require_sufficient_evidence(tree)
            state = search_state.build(tree, headroom=args.headroom)
            mode = mode_control.diagnose(
                state, mode_control.previous_from_tree(tree), tree=tree
            )
            if args.cmd == "state":
                result = {**state, "mode": mode}
            else:
                result = {
                    "schema": "recipe-lab-decide-v1",
                    "mode": mode,
                    "receipt": allocator.select(tree, state, mode),
                }
        elif args.cmd == "capture":
            from recipe_lab.evidence import capture as capture_module  # noqa: PLC0415

            result = capture_module.run(args)
        elif args.cmd in ("plan-space", "plan-dev"):
            result = planner.run(ledger, args)
        elif args.cmd == "search-freeze":
            result = improver_eval.freeze(ledger, args)
        elif args.cmd == "search-enroll":
            result = search_accounting.enroll(ledger, args)
        elif args.cmd == "search-stage":
            result = stages.transition(ledger, args)
        elif args.cmd == "improver-eval":
            result = improver_eval.evaluate(ledger, args)
        elif args.cmd == "skill-replay":
            result = skill_replay.run(ledger, args)
        elif args.cmd == "decision-summary":
            from recipe_lab.search import casebook_store  # noqa: PLC0415

            result = decision_summary.summarize(ledger, args.card)
            casebook_store.record(ledger.path.parent, result)
        elif args.cmd == "casebook-export":
            from recipe_lab.search import casebook_store  # noqa: PLC0415

            result = casebook_store.export(args.workspace, args.output)
        elif args.cmd == "casebook-merge":
            from recipe_lab.search import casebook_store  # noqa: PLC0415

            cases = (
                args.cases or Path(__file__).resolve().parent / "search" / "cases.json"
            )
            result = casebook_store.merge(
                args.input,
                cases,
                apply=args.apply,
                expect_sha256=args.expect_sha256,
            )
        elif args.cmd == "propose":
            result = propose(ledger, args)
        elif args.cmd == "headroom":
            result = headroom(args)
        elif args.cmd == "screen-dev":
            result = screen_dev(args)
        elif args.cmd == "signature":
            result = window_signature.signature(ledger, args)
        elif args.cmd == "schedule":
            result = experiment_schedule.schedule(ledger, args)
        elif args.cmd == "search-preflight":
            result = search_protocol.preflight(ledger, args)
        else:
            result = compare(ledger, args)
        if args.cmd in ("decision-summary", "improver-eval") or (
            args.cmd == "plan-dev" and args.probe_receipt
        ):
            # The canonical JSON on stdout is consumed by replay and enrollment.
            # Keep the local handoff location outside that signed document.
            report = snapshot(args.workspace, result)
            print(f"Recipe Lab report: {report}", file=sys.stderr)
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.exit(2, f"recipe-lab loop: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
