"""Measure a tool-window predicate on the fixed prefixes of one development arm."""

import json
from collections import Counter
from pathlib import Path

import yaml

from recipe_lab.actions import generation
from recipe_lab.core.loop_evidence import check, digest, sha
from recipe_lab.planning.headroom import unique_fields


def add_arguments(parser):
    parser.add_argument(
        "--prefixes",
        required=True,
        help="development measurement supplying the requests",
    )
    parser.add_argument(
        "--base", required=True, help="development parent of the window edit"
    )
    parser.add_argument("--space", type=Path, required=True)
    parser.add_argument(
        "--schedule-card",
        type=Path,
        action="append",
        default=[],
        help="completed development study releasing assigned evidence",
    )
    parser.add_argument(
        "--upper",
        type=int,
        help="candidate inclusive upper bound (window edit)",
    )
    parser.add_argument(
        "--value",
        help="declared class for a structural edit",
    )
    parser.add_argument(
        "--signal-evidence",
        type=Path,
        help="signal-evidence packet for a structural edit",
    )
    parser.add_argument(
        "--fast",
        help="fast provider model binding for a structural edit",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="exact configuration emitted by propose",
    )


def visible_tool_count(request):
    # Identify the wire shape on the hash-pinned dispatch. Mutable provider.json
    # can contain secrets and is not an attestation of the historical protocol.
    wire_fields = request.get("wire_fields")
    if (
        not isinstance(wire_fields, list)
        or not all(isinstance(key, str) for key in wire_fields)
        or not {"messages", "model"}.issubset(wire_fields)
        or {"input", "anthropic_version", "system"}.intersection(wire_fields)
    ):
        return None, "unsupported_or_unidentifiable_wire_protocol"
    roles = request.get("roles")
    if (
        roles is None
        or not request.get("messages_sha256")
        or not request.get("last_role")
    ):
        return None, "missing_role_sequence_or_identity"
    sha(request["messages_sha256"])
    check(
        isinstance(roles, list)
        and roles
        and all(isinstance(role, str) for role in roles)
        and roles[-1] == request["last_role"],
        "inconsistent role sequence for dispatch",
    )
    if not all(
        role in {"system", "developer", "user", "assistant", "tool"} for role in roles
    ):
        return None, "unsupported_message_role"
    # Both Chat Completions and Anthropic Messages accept model/messages and
    # max_tokens. Chat-specific roles or fields identify uncapped tool turns.
    if not (
        {"max_completion_tokens", "response_format", "stream_options"}.intersection(
            wire_fields
        )
        or {"system", "developer", "tool"}.intersection(roles)
    ):
        return None, "unsupported_or_unidentifiable_wire_protocol"
    # OpenAI Chat decodes each tool-role message as one tool result. Router's
    # assistant_tool_cycle count reads ToolResultCount for this wire protocol.
    return roles.count("tool"), None


def task_signature(raw, public, action):
    requests, replies = {}, {}
    for line in raw.splitlines():
        row = json.loads(line, object_pairs_hook=unique_fields)
        event = row["event"]
        if event not in {"dispatch", "response"}:
            continue
        index = requests if event == "dispatch" else replies
        call = row["call"]
        check(
            type(call) is int and call > 0 and call not in index,
            "invalid or duplicate call ID",
        )
        index[call] = row
    check(requests and requests.keys() == replies.keys(), "unpaired request receipts")
    before, after, changed = [], [], []
    missing = {}
    for call, request in sorted(requests.items()):
        check(request["model"] == public, "prefix dispatch public model mismatch")
        count, reason = visible_tool_count(request)
        if reason:
            missing[call] = reason
            continue
        old = action["lower"] <= count <= action["before_upper"]
        new = action["lower"] <= count <= action["after_upper"]
        if old:
            before.append(call)
        if new:
            after.append(call)
        if old != new:
            reply = replies[call]
            changed.append(
                {
                    "call": call,
                    "messages_sha256": request["messages_sha256"],
                    "visible_tool_results": count,
                    "before_hit": old,
                    "after_hit": new,
                    "observed_source_decision": reply.get("selected_decision"),
                    "observed_source_model": reply.get("selected_model"),
                }
            )
    added = len(set(after).difference(before))
    unknown = len(missing)
    return {
        "dispatches": len(requests),
        "observed": len(requests) - unknown,
        "unknown": unknown,
        "before_hits": len(before),
        "after_hits": len(after),
        "changed": len(changed),
        "added": added,
        "removed": len(changed) - added,
        "missing_by_reason": dict(Counter(missing.values())),
        "missing_calls": missing,
        "changed_calls": changed,
        "before_hit_calls": before,
        "after_hit_calls": after,
    }


def prefix_receipts(prefixes):
    seen = set()
    for name, fingerprint in prefixes["evidence"].items():
        path = Path(name)
        if path.name != "requests.jsonl":
            continue
        if not (
            path.parent.name == "main"
            and path.parents[1].name == prefixes["arm"]
            and path.parents[3].name == "runs"
        ):
            # A harness request log rides in the evidence for request scope,
            # not as a DSH dispatch/response receipt.
            continue
        task = path.parents[2].name
        check(
            task in prefixes["cases"] and task not in seen,
            "receipt does not belong to exactly one declared prefix task and arm",
        )
        seen.add(task)
        raw = path.read_bytes()
        check(digest(raw) == fingerprint, "prefix receipts changed")
        yield task, raw, fingerprint
    check(seen == prefixes["cases"].keys(), "missing prefix task receipts")


def _declared_value(space, raw):
    action = space["action"]
    from recipe_lab.actions import maintained  # noqa: PLC0415

    if action in maintained.ACTIONS:
        check(
            str(space["after"]) == str(raw),
            "value differs from the maintained proposal",
        )
        return space["after"]
    if action == generation.ACTION and raw == generation.INHERIT:
        return raw
    if action in ("decision_priority", generation.ACTION):
        return int(raw)
    if action in ("projection_boundary", "semantic_cutoff"):
        return float(raw)
    if action == "toggle_conversation_condition":
        check(
            raw in ("on", "off", "true", "false", "True", "False", "1", "0"),
            "condition value must be on/off",
        )
        return raw in ("on", "true", "True", "1")
    return raw


def structural_signature(ledger, args, base, prefixes, declared, space_bytes):
    """Measure one structural edit on the fixed prefixes of one development arm."""
    from recipe_lab.actions import native_action  # noqa: PLC0415
    from recipe_lab.loop import (  # noqa: PLC0415
        baseline_config,
        released_assignments,
    )
    from recipe_lab.planning.planner import independent_dev_row  # noqa: PLC0415
    from recipe_lab.search import delivery_search, exposure  # noqa: PLC0415

    check(args.value is not None, "a structural signature requires --value")
    check(
        args.signal_evidence is not None,
        "a structural signature requires --signal-evidence",
    )
    check(args.fast, "a structural signature requires --fast")
    release_cards = getattr(args, "schedule_card", ())
    released = released_assignments(ledger, release_cards)
    independent_dev_row(base, released)
    if args.base != args.prefixes:
        independent_dev_row(prefixes, released)
    value = _declared_value(declared, args.value)
    candidate, action = native_action.apply(
        baseline_config(base),
        space_bytes,
        value,
        public_model=base["public_model"],
        config_sha256=base["config_sha256"],
    )
    raw_candidate = args.candidate.read_bytes()
    expected = yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True).encode(
        "utf-8"
    )
    check(
        raw_candidate == expected, "candidate bytes do not match the declared proposal"
    )
    scope = exposure.request_scope(prefixes) or None
    check(scope, "prefix measurement has no request receipts to scope")
    engine = (
        delivery_search if delivery_search.present(args.signal_evidence) else exposure
    )
    changed = engine.changed_requests(
        baseline_config(base),
        declared["action"],
        space_bytes,
        value,
        args.signal_evidence,
        public=base["public_model"],
        strong=base["strong_model"],
        fast=args.fast,
        base_sha=base["config_sha256"],
        scope=scope,
    )
    if "native_replay" in changed:
        check(
            set(scope.values()) == set(prefixes["cases"]),
            "missing delivery request receipts for a development task",
        )
        check(
            changed["native_replay"]["candidate_sha256"] == digest(raw_candidate),
            "native replay differs from the materialized candidate",
        )
    exposure.require_scope_evidence(
        scope,
        dispatches=changed["dispatches"],
        mismatches=changed["parent_mismatches"],
        observed=changed["observed"],
    )
    check(
        changed["unknown"] == 0,
        "cannot certify a structural signature with undecidable edited routes",
    )
    receipts = {task: fingerprint for task, _, fingerprint in prefix_receipts(prefixes)}
    by_task = {}
    for task in sorted(prefixes["cases"]):
        stats = (changed.get("by_task") or {}).get(task) or {}
        by_task[task] = {
            "requests_sha256": receipts[task],
            "dispatches": stats.get("dispatches", 0),
            "observed": stats.get("observed", 0),
            "unknown": stats.get("unknown", 0),
            "changed": stats.get("changed", 0),
            **(
                {"uncertain_generation": stats["uncertain_generation"]}
                if stats.get("uncertain_generation")
                else {}
            ),
            "before_hits": stats.get("before_hits", 0),
            "after_hits": stats.get("after_hits", 0),
            "added": stats.get("added", stats.get("changed", 0)),
            "removed": stats.get("removed", 0),
            "exposure_seconds": stats.get("exposure_seconds", 0.0),
            "changed_calls": [
                row
                for row in changed.get("changed_rows") or []
                if row.get("task") == task
            ],
        }
    totals = {
        key: sum(task[key] for task in by_task.values())
        for key in (
            "dispatches",
            "observed",
            "unknown",
            "changed",
            "before_hits",
            "after_hits",
            "added",
            "removed",
            "exposure_seconds",
        )
    }
    uncertain = sum(task.get("uncertain_generation", 0) for task in by_task.values())
    if uncertain:
        totals["uncertain_generation"] = uncertain
    return {
        "schema": "recipe-lab-edit-signature-v1",
        "based_on": base["record_id"],
        "prefixes": prefixes["record_id"],
        "prefix_arm": prefixes["arm"],
        "base_config_sha256": base["config_sha256"],
        "prefix_config_sha256": prefixes["config_sha256"],
        "candidate_sha256": digest(raw_candidate),
        "space_sha256": digest(space_bytes),
        "signal_evidence_sha256": changed["signal_evidence_sha256"],
        "value": value,
        "action": action,
        "fast": args.fast,
        **(
            {
                "release_cards": [
                    {"file": str(path.resolve()), "sha256": digest(path.read_bytes())}
                    for path in release_cards
                ]
            }
            if release_cards
            else {}
        ),
        "by_task": by_task,
        "total": totals,
        "observed_behavior": (
            "native_delivery_on_fixed_development_requests"
            if "native_replay" in changed
            else "structural_edit_on_fixed_development_requests"
        ),
        **(
            {"native_replay": changed["native_replay"]}
            if "native_replay" in changed
            else {}
        ),
        "candidate_route_evidence": {
            "status": "unobserved",
            "requires": [
                "other rule conditions and priorities",
                "request and backend eligibility",
                "effective generation and session settings",
                "actual gateway decision and response",
            ],
        },
    }


def signature(ledger, args):
    # The CLI imports this module to register arguments. Resolve its evidence
    # helpers when handling the command, after the loop module is initialized.
    from recipe_lab.actions.window_action import (  # noqa: PLC0415
        apply_window,
        load_space,
        space_mapping,
    )
    from recipe_lab.loop import (  # noqa: PLC0415
        baseline_config,
        comparable,
        released_assignments,
    )
    from recipe_lab.planning.planner import independent_dev_row  # noqa: PLC0415

    base = ledger.measure(args.base)
    prefixes = ledger.measure(args.prefixes)
    check(
        base["split"] == prefixes["split"] == "dev",
        "signature requires two development measurements",
    )
    release_cards = getattr(args, "schedule_card", ())
    released = released_assignments(ledger, release_cards)
    independent_dev_row(base, released)
    if args.base != args.prefixes:
        independent_dev_row(prefixes, released)
    comparable(base, prefixes)
    space_bytes = args.space.read_bytes()
    declared = space_mapping(space_bytes)
    if declared.get("schema") != "recipe-lab-window-space-v1":
        return structural_signature(ledger, args, base, prefixes, declared, space_bytes)
    upper = args.upper if args.upper is not None else int(args.value)
    check(upper is not None, "a window signature requires --upper")
    candidate, action = apply_window(
        baseline_config(base),
        load_space(space_bytes),
        public_model=base["public_model"],
        config_sha256=base["config_sha256"],
        upper=upper,
    )
    raw_candidate = args.candidate.read_bytes()
    expected = yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True).encode(
        "utf-8"
    )
    check(
        raw_candidate == expected, "candidate bytes do not match the declared proposal"
    )

    by_task = {}
    for task, raw, fingerprint in prefix_receipts(prefixes):
        summary = task_signature(raw, prefixes["public_model"], action)
        by_task[task] = {
            "requests_sha256": fingerprint,
            "openai_chat_client": "unsupported_or_unidentifiable_wire_protocol"
            not in summary["missing_by_reason"],
            **summary,
        }
    totals = {
        key: sum(task[key] for task in by_task.values())
        for key in (
            "dispatches",
            "observed",
            "unknown",
            "before_hits",
            "after_hits",
            "changed",
            "added",
            "removed",
        )
    }
    return {
        "schema": "recipe-lab-window-signature-v1",
        "based_on": base["record_id"],
        "prefixes": prefixes["record_id"],
        "prefix_arm": prefixes["arm"],
        "base_config_sha256": base["config_sha256"],
        "prefix_config_sha256": prefixes["config_sha256"],
        "candidate_sha256": digest(raw_candidate),
        "space_sha256": digest(space_bytes),
        **(
            {
                "release_cards": [
                    {"file": str(path.resolve()), "sha256": digest(path.read_bytes())}
                    for path in release_cards
                ]
            }
            if release_cards
            else {}
        ),
        "action": action,
        "by_task": by_task,
        "total": totals,
        "observed_behavior": "window_predicate_on_fixed_development_requests",
        "candidate_route_evidence": {
            "status": "unobserved",
            "requires": [
                "other rule conditions and priorities",
                "request and backend eligibility",
                "effective generation and session settings",
                "actual gateway decision and response",
            ],
        },
    }
