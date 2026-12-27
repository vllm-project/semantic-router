"""Task-balanced development estimates. Replications never create extra votes for a task."""

import math
from collections import Counter, defaultdict
from pathlib import Path

from recipe_lab.core.loop_evidence import check, component, digest
from recipe_lab.evidence import schedule
from recipe_lab.search import objectives, ranking


def resolve(ledger, protocol, controls, trials, initial, *, exploration=None):
    """Pin complete, verified development studies. No historical scores are imported."""
    from recipe_lab import loop  # noqa: PLC0415
    from recipe_lab.search import search_accounting, stages  # noqa: PLC0415

    spec = protocol["stability"]
    check(
        isinstance(spec, dict)
        and set(spec) <= {"confirmation_trials", "prior_studies", "prior_mode"},
        "invalid stability options",
    )
    cap = spec.get("confirmation_trials", 0)
    check(
        type(cap) is int and cap >= 0 and (not cap or (trials and cap < trials)),
        "confirmation_trials must leave at least one exploration slot",
    )
    mode = spec.get("prior_mode", "continue")
    check(mode in ("continue", "scores_only"), "invalid prior_mode")
    sources = spec.get("prior_studies", [])
    check(isinstance(sources, list), "prior_studies must list comparable studies")
    history = []
    for source in sources:
        check(
            isinstance(source, dict)
            and set(source) == {"workspace", "study"}
            and isinstance(source["workspace"], str)
            and Path(source["workspace"]).is_absolute(),
            "prior study requires an absolute workspace and study",
        )
        archive = loop.Ledger(Path(source["workspace"]))
        folder = search_accounting.enrollment_root(archive) / component(source["study"])
        enrolled = schedule.parse((folder / "enrollment.json").read_bytes())
        check(
            enrolled.get("stage_transitions") and enrolled["study"] == source["study"],
            "expected a staged development study",
        )
        closed, active = stages.trial_receipts(folder, enrolled)
        check(closed and not active, "prior study needs closed development trials")
        search_accounting.check_trial_slots(
            archive, enrolled, "tree_guided", list(closed)
        )
        reuse = exploration is not None and mode == "continue"
        if reuse:
            parents = {e["stage_sha256"]: e for e in stages.history(folder, enrolled)}
        for slot, record in closed.items():
            data = _historical_sample(ledger, controls, initial, archive, slot, record)
            if data:
                history.append(data)
                if reuse:
                    stage = parents[record["stage_sha256"]]
                    packet = stage["inputs"]["packet"]
                    card = schedule.parse(Path(record["card_path"]).read_bytes())
                    check(
                        card["based_on"] == stage["parent"]["measurement"]
                        and card["search_stage_sha256"] == stage["stage_sha256"],
                        "prior trial and measured stage differ",
                    )
                    exploration.append(
                        {
                            "workspace": source["workspace"],
                            "parent": stage["parent"],
                            "packet": packet,
                            "card_path": record["card_path"],
                            "card_sha256": data["card_sha256"],
                            "candidate_sha256": data["candidate_sha256"],
                            "status": record["status"],
                        }
                    )
    result = {"confirmation_trials": cap, "history": history}
    observations({"stability": result, "development_controls": initial["cases"]}, {})
    return result


def _historical_sample(ledger, controls, initial, archive, slot, record):
    from recipe_lab import loop  # noqa: PLC0415
    from recipe_lab.search import baselines  # noqa: PLC0415

    card, pin, report, parent = schedule.protocol(archive, Path(record["card_path"]))
    check(
        card["study"] == slot
        and pin == record["card_sha256"]
        and record["candidate_sha256"] == report["candidate_sha256"]
        and card["repeats"] == 1
        and parent["split"] == "dev",
        "incompatible prior development trial",
    )
    loop.comparable(initial, parent)
    raw = (archive.path.parent / "schedules" / slot / "state.json").read_bytes()
    state = schedule.parse(raw)
    history = schedule.replay_attempts(archive, card, report, parent, state)
    if record.get("recovery_cost", {}).get("segmented"):
        return None
    if record["status"] == "defer":
        check(
            {a["task"] for a in history if a["valid"] and a["role"] == "candidate"}
            != initial["cases"].keys(),
            "cannot omit a completed historical trial",
        )
        return None
    attempts = []
    for row in history:
        if row["role"] != "candidate" or "interruption" in row["evidence"]:
            continue
        frozen = parent["cases"][row["task"]]["controls"]
        attempts.append(
            {
                **row,
                "controls_sha256": digest(schedule.canonical(frozen).encode()),
                **objectives.time_budget(frozen),
            }
        )
    check(
        {a["task"] for a in attempts if a["valid"]} == initial["cases"].keys(),
        "historical trial must cover the full development cohort",
    )
    references = {}
    baselines.development_feedback(
        ledger,
        controls,
        initial,
        attempts,
        baselines.measurement_attempts(initial),
        record["candidate_sha256"],
        references=references,
    )
    return {
        "candidate_sha256": record["candidate_sha256"],
        "study": slot,
        "state_sha256": digest(raw),
        "card_sha256": pin,
        "sample": sample(
            attempts, references, controls, baselines.measurement_attempts(parent)
        ),
    }


def edge_rules(policy):
    """Measure every conditional guard, even on individual winning tasks."""
    return [*policy["guards"], *policy.get("cost_guards", [])]


def sample(
    candidate,
    references,
    baselines,
    parent=(),
    *,
    initial=False,
    promotion=None,
    parent_sha=None,
):
    """Retain scalar observations only, with every physical attempt bound once."""
    by_task = defaultdict(list)
    for row in candidate:
        by_task[row["task"]].append(row)
    refs = {k: {row["task"]: row for row in rows} for k, rows in references.items()}
    immediate = {row["task"]: row for row in parent}
    cells = {}
    for task, attempts in sorted(by_task.items()):
        valid = [r for r in attempts if type(r.get("strict")) is bool]
        check(len(valid) == 1, "stability requires one valid result per task and trial")
        cell = {
            "resolved": int(valid[0]["strict"]),
            "seconds": math.fsum(r["seconds"] for r in attempts),
            "episodes": (
                [] if initial else sorted(r["episode_sha256"] for r in attempts)
            ),
            "pairs": {},
        }
        for key, control in baselines.items():
            comparison = objectives.assess(
                control["objective"],
                [refs[key][task]],
                attempts,
                control["strong_model"],
                fixed_baseline=control,
            )
            check(comparison.get("paired_cells") == 1, "inconsistent task controls")
            cell["pairs"][key] = {
                rule["metric"]: [rule["reference"], rule["candidate"]]
                for rule in objectives.rules(comparison)
            }
        if promotion:
            local = objectives.assess(
                {"id": "immediate_parent", "guards": edge_rules(promotion)},
                [immediate[task]],
                attempts,
                next(iter(baselines.values()))["strong_model"],
            )
            check(local.get("paired_cells") == 1, "inconsistent promotion controls")
            cell["promotion_parent"] = parent_sha
            cell["promotion_pairs"] = {
                r["metric"]: [r["reference"], r["candidate"]] for r in local["guards"]
            }
        cells[task] = cell
    for ref in parent:
        if ref.get("strict") and not cells[ref["task"]]["resolved"]:
            cells[ref["task"]]["protected_loss"] = True
    return cells


def _totals(cells, key, metric):
    totals = [[], []]
    for observations in cells:
        for cell in observations:
            pairs = cell["promotion_pairs"] if key is None else cell["pairs"][key]
            pair = pairs[metric]
            if None in pair:
                if metric == objectives.JOINT_TIME:
                    continue
                return None, None
            for dest, value in zip(totals, pair, strict=True):
                dest.append(value / len(observations))
    return tuple(math.fsum(group) if group else None for group in totals)


def measured_values(tasks, fields):
    """Absolute cohort totals, with one vote per task regardless of repeats."""
    groups = list(tasks.values())
    sample_cell = groups[0][0]
    result = {}
    for metric in fields:
        if metric in (objectives.QUALITY, "seconds"):
            value = math.fsum(c[metric] / len(group) for group in groups for c in group)
        else:
            key = next(k for k, row in sample_cell["pairs"].items() if metric in row)
            _, value = _totals(groups, key, metric)
        if value is None:
            return None
        result[metric] = value
    return result


def assess_guards(cells, key, rules):
    return objectives.assess_values(
        {"id": "promotion", "guards": rules},
        len(cells),
        lambda rule: _totals(cells, key, rule["metric"]),
    )["guards"]


def evaluate(
    enrollment, policy, cells, *, require_qualified=True, require_guards=False
):
    """Use the same task-balanced ranks for qualification and local comparisons."""

    def compare(key, control):
        return objectives.assess_values(
            control["objective"],
            len(cells),
            lambda rule: _totals(cells, key, rule["metric"]),
            same_policy=control["policy_sha256"] == policy,
        )

    feedback = {k: compare(k, c) for k, c in enrollment["baselines"].items()}
    if require_qualified and objectives.acceptance(feedback) != "met":
        return None
    if require_guards and any(
        not rule["passed"] for result in feedback.values() for rule in result["guards"]
    ):
        return None
    values = {
        metric: sign
        * math.fsum(obs[metric] / len(group) for group in cells for obs in group)
        for metric, sign in (("resolved", 1), ("seconds", -1))
    }
    if not require_qualified:
        # A self-reference never qualifies. Check even its resource evidence
        # before asking rank_values to construct a complete priority vector.
        available = {
            r["metric"]
            for comparison in feedback.values()
            for r in objectives.rules(comparison)
            if r["candidate"] is not None
        }
        if not set(enrollment["ranking"]["priorities"]) <= available | values.keys():
            return None
    return objectives.rank_values(values, feedback, enrollment["ranking"])


def observations(enrollment, closed):
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for item in [*enrollment["stability"]["history"], *closed.values()]:
        cells = item.get("sample")
        if not cells:
            continue
        check(
            cells.keys() == enrollment["development_controls"].keys(),
            "incomplete stability cohort",
        )
        for task, cell in cells.items():
            for episode in cell["episodes"]:
                check(episode not in seen, "reused stability episode")
                seen.add(episode)
            groups[item["candidate_sha256"]][task].append(cell)
    initial = enrollment.get("initial_assessment", {}).get("sample")
    if initial:
        groups[enrollment["initial_parent_sha256"]] = {
            t: [cell] for t, cell in initial.items()
        }
    return groups


def selection(enrollment, closed, candidates):
    """Exclude lucky single trials from the final choice. Never promote history alone."""
    groups = observations(
        enrollment,
        {
            k: v
            for k, v in closed.items()
            if not v.get("recovery_cost", {}).get("segmented")
        },
    )
    vetoed = {
        row["candidate_sha256"] for row in closed.values() if row.get("protected_loss")
    }
    contenders = {}
    for row in candidates:
        if row["config_sha256"] not in vetoed:
            contenders.setdefault(row["config_sha256"], row)
    order = enrollment["ranking"]
    tasks = sorted(enrollment["development_controls"])

    def ranked(omit=None):
        result = []
        for key, row in contenders.items():
            if key not in groups:
                check("study" not in row, "qualified trial lacks stability evidence")
                if omit is None:
                    result.append(row)
                continue
            if any(
                t != omit and any(v.get("protected_loss") for v in groups[key][t])
                for t in enrollment.get("protected_tasks", [])
            ):
                continue
            cells = [groups[key][t] for t in tasks if t != omit]
            rank = evaluate(enrollment, key, cells)
            if rank is not None:
                result.append({**row, "rank": rank})
        return result

    qualified = ranked()
    winner = ranking.choose(qualified, order) if qualified else None
    report = {"policies": {}, "omissions": {}}
    for key in dict.fromkeys(r["candidate_sha256"] for r in closed.values()):
        if key not in groups:
            continue
        cells = groups[key]
        report["policies"][key] = {
            "observations": len(cells[tasks[0]]),
            "flipped_tasks": [
                t for t in tasks if len({v["resolved"] for v in cells[t]}) > 1
            ],
            "rank": next(
                (v["rank"] for v in qualified if v["config_sha256"] == key), None
            ),
        }
    # A full-cohort starting score cannot be compared with a reduced cohort.
    if len(tasks) > 1 and all(k in groups for k in contenders):
        for t in tasks:
            remaining = ranked(t)
            report["omissions"][t] = (
                ranking.choose(remaining, order)["config_sha256"] if remaining else None
            )
    counts = Counter(report["omissions"].values())
    report["no_qualifier"] = counts.pop(None, 0)
    report["wins"] = dict(counts)
    return winner, report


def confirmation(enrollment, summary, closed, *, impacts=None):
    """Spend only tail slots, and only when a repeat can inform the final choice."""
    cap = enrollment.get("stability", {}).get("confirmation_trials", 0)
    if not cap or not 0 < summary["remaining_trials"] <= cap:
        return None
    if not summary["best"].get("study"):
        # A measured challenger can displace the starting policy only with
        # fresh evidence. Never dispatch a historical observation by itself.
        return min(
            (
                slot
                for slot, impact in (impacts or {}).items()
                if "winner" in impact["changes"]
            ),
            key=lambda slot: impacts[slot]["observations"],
            default=None,
        )
    leader = summary["best"]["config_sha256"]
    report = summary["stability"]
    policies = report["policies"]
    alternatives = [k for k in report["wins"] if k != leader]
    if (
        not alternatives
        and not report["no_qualifier"]
        and not policies[leader]["flipped_tasks"]
    ):
        return None
    rivals = [k for k in alternatives if policies.get(k, {}).get("rank") is not None]
    # Prioritize the leader, then the most frequent alternative, at equal precision.
    keys = [leader, *sorted(rivals, key=lambda k: -report["wins"][k])]
    key = min(keys, key=lambda k: policies[k]["observations"])
    return next(
        slot
        for slot, r in closed.items()
        if r["candidate_sha256"] == key and r.get("rank") is not None
    )
