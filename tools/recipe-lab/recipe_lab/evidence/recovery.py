"""Execution receipts and recovery of an open, prospectively assigned trial."""

from pathlib import Path

from recipe_lab.core.loop_evidence import check, digest, pinned_file, sha
from recipe_lab.evidence.schedule_io import (
    assignment_ids,
    canonical,
    episode_ids,
    parse,
)


def resolve(spec):
    check(
        isinstance(spec, dict)
        and set(spec) <= {"mode", "extra_episodes"}
        and spec.get("mode") in ("resume", "segmented", "restart_trial"),
        "invalid recovery mode or option",
    )
    extra = spec.get("extra_episodes", 0)
    check(
        type(extra) is int and extra >= 0,
        "extra_episodes must be a nonnegative integer",
    )
    return {"mode": spec["mode"], "extra_episodes": extra}


def interruption(attempt, parent, config_hash):
    """The adapter attests infrastructure loss. A task error or timeout is not proof."""
    path = Path(attempt["interruption"]).resolve(strict=True)
    raw = path.read_bytes()
    record = parse(raw)
    task = attempt["task"]
    controls = parent["cases"][task]["controls"]
    check(
        isinstance(record, dict)
        and set(record)
        == {
            "schema",
            "split",
            "task",
            "assignment_id",
            "config_sha256",
            "controls_sha256",
            "session_id",
            "execution_id",
            "reason",
            "started_ns",
            "ended_ns",
            "evidence",
        }
        and record["schema"] == "recipe-lab-interruption-v1"
        and record["split"] == "dev"
        and record["task"] == task
        and record["assignment_id"] == attempt["assignment_id"]
        and record["config_sha256"] == config_hash
        and record["controls_sha256"] == digest(canonical(controls).encode()),
        "interruption differs from scheduled development execution",
    )
    proof = record["evidence"]
    start, end = record["started_ns"], record["ended_ns"]
    reason = record["reason"]
    check(
        reason
        in (
            "provider_unavailable",
            "worker_lost",
            "evaluator_unavailable",
            "external_stop",
        )
        and type(start) is int
        and type(end) is int
        and 0 <= start < end
        and isinstance(proof, dict)
        and set(proof) == {"file", "sha256"}
        and proof["file"] != path.name
        and pinned_file(path.parent, proof["file"], proof["sha256"]),
        "invalid infrastructure interruption evidence",
    )
    return {
        "valid": False,
        "reason": reason,
        "seconds": (end - start) / 1_000_000_000,
        "timing_source": "driver_attempt_wall_seconds",
        "termination": reason,
        "usage": None,
        "session_id": sha(record["session_id"]),
        "run_fingerprints": {"execution_id": sha(record["execution_id"])},
        "evidence": {"interruption": str(path), "sha256": digest(raw)},
    }


def interrupted(rows):
    return sum("interruption" in row["evidence"] for row in rows)


def pending(state):
    return state.get("launches", {}).keys() - {
        row["assignment_id"] for row in state["attempts"]
    }


def superseded(state):
    return [r for old in state.get("abandoned", []) for r in old["attempts"]]


def spend(state, policy):
    """Charge discarded segments and attested interruptions once, including live claims."""
    launches = state.get("launches", {})
    active = state["attempts"]
    count = len(superseded(state))
    extra = count + min(interrupted(active), policy["extra_episodes"] - count)
    check(0 <= count <= extra, "recovery reserve exhausted")
    physical = count + len(launches)
    return {
        "physical_episodes": physical,
        "recovery_episodes": extra,
        "search_episodes": physical - extra,
        "superseded_episodes": count,
        "valid_episodes": sum(r["valid"] for r in active),
        "interrupted_episodes": interrupted(active) + interrupted(superseded(state)),
    }


def recovery_plan(state, slots, inbox):
    """Only never-started slots can be dispatched. Reconcile starts with the adapter."""
    unverified = pending(state)
    return {
        "ingested": [row["assignment_id"] for row in state["attempts"] if row["valid"]],
        "invalid": [
            row["assignment_id"] for row in state["attempts"] if not row["valid"]
        ],
        "completed": sorted(a for a in unverified if (inbox / (a + ".json")).is_file()),
        "unresolved": sorted(
            a for a in unverified if not (inbox / (a + ".json")).is_file()
        ),
        "assigned": [
            s["assignment_id"] for s in slots if s["assignment_id"] not in unverified
        ],
    }


def claim(state, key, session, slots, policy):
    """Persist the right to launch under the schedule writer lock before execution."""
    check(
        sha(key) in {s["assignment_id"] for s in slots},
        "claim outside scheduled window",
    )
    sha(session)
    launches = state["launches"]
    check(key not in launches, "assignment already started, reconcile its evidence")
    previous = {v["session"] for v in launches.values()}
    if session not in previous:
        check(
            not pending(state), "reconcile active assignments before changing sessions"
        )
        if launches:
            check(policy["mode"] == "segmented", "execution session changed")
        elif state.get("abandoned"):
            check(
                session
                not in {
                    v["session"]
                    for old in state["abandoned"]
                    for v in old["launches"].values()
                },
                "restart requires a fresh execution session",
            )
    elif launches:
        check(
            session == max(launches.values(), key=lambda r: r["position"])["session"],
            "cannot resume an earlier session",
        )
    launches[key] = {"session": session, "position": len(state["attempts"])}


def window(card, history):
    """Only verified infrastructure loss releases a replacement slot."""
    policy = card.get("_recovery")
    if not policy or policy["mode"] == "restart_trial":
        return card
    credit = min(interrupted(history), policy["extra_episodes"])
    return dict(card, budget_episodes=card["budget_episodes"] + credit)


def new_nonce(old):
    return digest(canonical(old).encode())


def retryable(card, state):
    return (
        card["_recovery"]["mode"] == "restart_trial"
        and interrupted(state["attempts"])
        and not pending(state)
    )


def restart(card, state):
    """Keep the card and search slot. Rotate only the assignment nonce."""
    rows = state["attempts"]
    if len(rows) + len(superseded(state)) > card["_recovery"]["extra_episodes"]:
        return False
    old = {k: state[k] for k in ("enrollment", "attempts", "launches")}
    state.setdefault("abandoned", []).append(old)
    state.update(enrollment=new_nonce(old), attempts=[], launches={})
    return True


def validate_launches(state, policy, windows):
    """Reconstruct launch order from the recorded completion cutoffs."""
    launches = state["launches"]
    known = set()
    current = None
    for key, entry in sorted(launches.items(), key=lambda row: row[1]["position"]):
        pos = entry["position"]
        session = sha(entry["session"])
        check(
            type(pos) is int and 0 <= pos < len(windows) and key in windows[pos],
            "launch outside reserved window",
        )
        if session != current:
            check(
                not known or (policy["mode"] == "segmented" and session not in known),
                "invalid session history",
            )
            known.add(session)
            current = session
    for index, row in enumerate(state["attempts"]):
        link = launches.get(row["assignment_id"])
        check(
            link
            and link["position"] <= index
            and row.get("session_id", link["session"]) == link["session"],
            "missing launch or mismatched interruption session",
        )
    check(not pending(state) - windows[-1], "unresolved launch outside current window")


def costs(state, policy):
    prior = superseded(state)
    current = state["attempts"]
    sessions = sorted({s["session"] for s in state["launches"].values()})
    return {
        **spend(state, policy),
        "mode": policy["mode"],
        "sessions": sessions,
        "segmented": len(sessions) > 1,
        "superseded_seconds": sum(row["seconds"] for row in prior),
        "superseded_ids": [row["episode_sha256"] for row in prior],
        "restarts": len(state.get("abandoned", [])),
        "active_attempts": len(current),
    }


def apply_costs(plan, state, policy):
    """Keep search and recovery accounting distinct in live and replayed decisions."""
    info = costs(state, policy)
    plan["recovery"] = info
    plan["spent_episodes"] += info["superseded_episodes"]
    plan["budget_episodes"] += info["superseded_episodes"]
    plan["seconds_all_attempts"] += info["superseded_seconds"]
    for row in superseded(state):
        plan["invalid_attempts"] += int(not row["valid"])
        field = (
            "valid_agent_seconds" if row["valid"] else "invalid_attempt_wall_seconds"
        )
        plan[field] += row["seconds"]
    if plan.get("regressed_task") and not pending(state):
        plan["status"] = "drop"
        if "assignments" in plan:
            plan.update(assignments=[], reserved_episodes=0)
    elif retryable({"_recovery": policy}, state):
        plan.update(status="defer", reason="insufficient recovery budget")
        plan.pop("next", None)
        if "assignments" in plan:
            plan.update(assignments=[], reserved_episodes=0)
    if info["segmented"]:
        info["batch_metrics_comparable"] = False
        if plan["status"] == "advance":
            plan.update(
                reason="segmented development evidence only", objective_reward=0.0
            )


def verify_grades(ledger, config, state):
    """Include completed and abandoned launches so late grades cannot bypass replay."""
    completed = {
        r["assignment_id"]: r for r in [*superseded(state), *state["attempts"]]
    }
    keys = pending(state) | completed.keys()
    found = {}
    if not keys:
        return found
    configs = {config, *(r["config_sha256"] for r in completed.values())}
    physical = {}
    for row in ledger.rows():
        if (
            row["kind"] != "measurement"
            or row["split"] != "dev"
            or row["config_sha256"] not in configs
            or len(row["cases"]) != 1
        ):
            continue
        for key in assignment_ids(row):
            if key not in keys:
                continue
            episodes = episode_ids(row)
            check(len(episodes) == 1, "expected one physical grade per assignment")
            case = next(iter(row["cases"].values()))
            seen = physical.setdefault(key, {})
            identity = next(iter(episodes))
            observation = (case["seconds"], case["correct"])
            check(
                seen.setdefault(identity, observation) == observation,
                "inconsistent grades for the same physical evidence",
            )
            found.setdefault(
                key,
                {
                    "assignment_id": key,
                    "role": "candidate",
                    "repeat": 1,
                    "task": next(iter(row["cases"])),
                    "measurement": row["record_id"],
                },
            )
    for key, seen in physical.items():
        old = completed.get(key)
        if old:
            seen.setdefault(old["episode_sha256"], (old["seconds"], old.get("strict")))
        check(
            len(seen) == 1,
            f"multiple grades for one assignment {key}: {len(seen)} physical episodes; "
            f"{sum(value[0] for value in seen.values()):g} recorded seconds, "
            f"conflicting execution digests {sorted(seen)}",
        )
    return found


def observations(ledger, config, state, args, workspace, policy):
    """Reconcile the open window without creating a candidate or issuing a launch."""

    key = getattr(args, "claim", None)
    session = getattr(args, "session_id", None)
    reconcile = getattr(args, "reconcile", False)
    check(
        (key is None) == (session is None),
        "claim and session-id must be supplied together",
    )
    check(
        sum(bool(v) for v in (key, args.attempt, reconcile)) <= 1,
        "one schedule operation at a time",
    )
    if not policy:
        check(not key and not reconcile, "recovery must be enrolled")
        return [args.attempt]
    inbox = workspace / "inbox"
    inbox.mkdir(exist_ok=True)
    supplied = parse(args.attempt.read_bytes()) if args.attempt else {}
    active = pending(state)
    recorded = verify_grades(ledger, config, state)
    results = []
    for key in sorted(active):
        path = inbox / (sha(key) + ".json")
        incoming = supplied if supplied.get("assignment_id") == key else None
        if path.is_file() and (reconcile or incoming):
            queued = parse(path.read_bytes())
            check(queued.get("assignment_id") == key, "inbox assignment mismatch")
            check(not incoming or incoming == queued, "conflicting completion receipt")
            incoming = queued
        if key in recorded:
            check(
                not incoming
                or (
                    "measurement" in incoming
                    and episode_ids(ledger.measure(incoming["measurement"]))
                    == episode_ids(ledger.measure(recorded[key]["measurement"]))
                ),
                "cannot replace an existing measurement",
            )
            if reconcile and not incoming:
                results.append(recorded[key])
        if reconcile and incoming:
            results.append(path)
    return results or [args.attempt]


def dispatch(plan, state, policy, workspace, key, session, slots):
    draining = policy["mode"] == "restart_trial" and interrupted(state["attempts"])
    if key:
        check(not draining, "drain started assignments before restart")
        claim(state, key, session, slots, policy)
    apply_costs(plan, state, policy)
    inbox = workspace / "inbox"
    plan["checkpoint"] = {
        "inbox": str(inbox.resolve()),
        "generation": state["enrollment"],
        **recovery_plan(state, [] if draining else slots, inbox),
    }
