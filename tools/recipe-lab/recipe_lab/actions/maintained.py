"""Parent-bound edits for maintained recipes. No runtime policy simulation."""

import json
import runpy
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from recipe_lab.actions import session_edits
from recipe_lab.actions.semantic_space import classes
from recipe_lab.actions.window_action import named
from recipe_lab.authoring import recipe_variations as variants
from recipe_lab.core.loop_evidence import check, is_number, require_isolated
from recipe_lab.evidence.signal_evidence import opportunity_counts

SCHEMA = "recipe-lab-maintained-space-v1"
CONTEXT_PATH_SIZE = 2
MIN_OPERANDS = 2
SOURCE = ("recipe_binding", "reasoning_effort")
ORDERED = ("rule_probability", "signal_probability", "context_limit", "fresh_score")
ACTIONS = (*SOURCE, *ORDERED, "fresh_gate", "rule_logic", *session_edits.ACTIONS)


def _declared(public, recipe, base, action, target, before, value, **extra):
    space = {
        "schema": SCHEMA,
        "base_config_sha256": base,
        "public_model": public,
        "recipe": recipe["name"],
        "action": action,
        "target": target,
        "before": before,
        "after": value,
        **extra,
    }
    return {"space": space, "value": value}


def _nodes(tree, path=()):
    if not tree:
        return
    yield path, tree
    for i, node in enumerate(tree.get("conditions") or []):
        yield from _nodes(node, (*path, i))


def _numeric(values, low, high):
    return [x for x in values if is_number(x) and low <= x <= high]


def _adjacent(items, before):
    ordered = sorted(set(items))
    if not ordered:
        return
    if before is None:
        yield ordered[len(ordered) // 2]
        return
    for group in (
        [x for x in ordered if x < before],
        [x for x in ordered if x > before],
    ):
        if group:
            yield min(group, key=lambda x: abs(x - before))


def _probabilities(rows, key, before):
    scores = [(r.get("signal_values") or {}).get(key) for r in rows]
    yield from _adjacent(classes({"before": before}, scores), before)


def gate_config(doc):
    policy = (
        (((doc.get("global") or {}).get("router") or {}).get("learning") or {}).get(
            "protection"
        )
        or {}
    ).get("session_policy") or {}
    return policy.get("fresh_gate", {}) if policy.get("enabled") else {}


def eligible_gate(lane):
    current = (lane.get("session_policy") or {}).get("fresh_gate") or {}
    models = {m["model"] for m in lane.get("modelRefs", [])}
    if (
        current.get("mode") in ("apply", "observe")
        and current.get("model") != current.get("otherwise")
        and {current.get("model"), current.get("otherwise")} <= models
    ):
        return current
    return {}


def score_owner(doc, recipe):
    gate = gate_config(doc)
    return (
        len(doc["recipes"]) == 1
        and gate.get("calibration_id")
        and _numeric([gate.get("score_threshold")], -1, 2)
        and any(eligible_gate(d).get("mode") == "apply" for d in recipe["decisions"])
    )


def _gates(doc, recipe, rows, make):
    gate = gate_config(doc)
    cutoff = gate.get("score_threshold")
    if not _numeric([cutoff], -1, 2) or not gate.get("calibration_id"):
        return
    scores = []
    active = False
    for decision in recipe["decisions"]:
        current = eligible_gate(decision)
        if not current:
            continue
        name = decision["name"]
        traces = [
            r["fresh_gate"]
            for r in rows
            if r["decision"] == name
            and r.get("fresh_gate", {}).get("calibration_id") == gate["calibration_id"]
            and r["fresh_gate"].get("code") is True
            and r["fresh_gate"].get("mode") == current["mode"]
        ]
        if not traces:
            continue
        if current["mode"] == "observe":
            yield make("fresh_gate", [name], "observe", "apply")
        else:
            active = True
            yield make("fresh_gate", [name], "apply", "observe")
            scores.extend(t.get("score") for t in traces)
    if not active or len(doc["recipes"]) != 1:
        return
    # The Router score ranges from -1 to 2, not just the probability interval.
    values = sorted(set(_numeric(scores, -1, 2)))
    cuts = [
        round((a + b) / 2, 6)
        for a, b in pairwise(values)
        if a < round((a + b) / 2, 6) < b
    ]
    for value in _adjacent(cuts, cutoff):
        yield make(
            "fresh_score",
            ["score_threshold"],
            cutoff,
            value,
            calibration_id=gate["calibration_id"],
        )


@lru_cache(maxsize=1)
def _context_parser():
    # Use the CLI's Go-compatible token-count parser when available.
    path = Path(__file__).resolve().parents[4] / "src/vllm-sr/cli/context_bands.py"
    if path.is_file():
        return SimpleNamespace(
            **{
                k: v
                for k, v in runpy.run_path(str(path)).items()
                if not k.startswith("_")
            }
        )
    try:
        return import_module("cli.context_bands")
    except ImportError:
        return None


def _context_sites(recipe, rows, make):
    parser = _context_parser()
    if not parser:
        return
    counts = sorted(
        {
            r["prompt_tokens"]
            for r in rows
            if type(r.get("prompt_tokens")) is int and r["prompt_tokens"] > 0
        }
    )
    for s in (recipe.get("signals") or {}).get("context", []):
        for key in ("max_tokens", "min_tokens"):
            if key not in s:
                continue
            try:
                before = parser.parse_token_count(str(s[key]))
            except ValueError:
                continue
            for value in _adjacent([(a + b) // 2 for a, b in pairwise(counts)], before):
                test = {**s, key: str(value)}
                try:
                    parser.validate_context_band(
                        str(test.get("min_tokens", "")), str(test.get("max_tokens", ""))
                    )
                except ValueError:
                    continue
                yield make("context_limit", [s["name"], key], s[key], value)


def _logical(node):
    children = node.get("conditions") or []
    return (
        node.get("operator") in ("AND", "OR")
        and len(children) >= MIN_OPERANDS
        and all(c.get("type") == "systemone" for c in children)
        and len({c.get("name") for c in children}) == len(children)
    )


def _boundaries(rows, key, current, limit):
    """Space additional cutoffs by the number of distinct excluded scores admitted."""
    label = key.removeprefix("systemone:")
    rejected = set()
    for row in rows:
        if row.get("ladder_move") == "hold":
            continue
        value = (row.get("signal_values") or {}).get(key)
        if not is_number(value) or not 0 <= value <= 1:
            continue
        if current is None:
            # With no predicate the official choice rule uses the winning
            # label. Only an observed answer can identify a near miss.
            answers = (row.get("signals") or {}).get("decision") or []
            prefix = label.split(":", 1)[0] + ":"
            if label in answers or not any(
                isinstance(v, str) and v.startswith(prefix) for v in answers
            ):
                continue
        elif value >= current:
            continue
        rejected.add(value)
    cuts = classes({"before": current}, rejected)
    if not cuts:
        return
    # Geometric ranks preserve resolution near the active boundary while
    # also probing intermediate changes. Actual delivery needs native replay.
    for rank in dict.fromkeys(
        round(len(cuts) ** (i / (limit + 1))) for i in range(1, limit + 1)
    ):
        yield cuts[-rank]


def _probe_order(items, rows, *, legacy=False):
    """Visit different label distributions before revisiting one in another rule."""
    hits = opportunity_counts(rows, legacy=legacy)

    def priority(item):
        _, rank, width, proposal = item
        lane = proposal["space"]["target"][0]
        return rank, width, -hits[lane]

    # For a shared score try the least constrained consumer first. If
    # several decisions read the same label, avoid spending all probes on it.
    seen = Counter()
    ordered = []
    for key, _, _, proposal in sorted(items, key=priority):
        ordered.append((seen[key], proposal))
        seen[key] += 1
    for _, proposal in sorted(ordered, key=lambda pair: pair[0]):
        yield proposal


def _session_cuts(rows, decision, key, current, limit):
    """Probe comparable fractions of sessions rather than distinct score ranks."""
    refs = decision.get("modelRefs", [])
    if len(refs) != 1 or decision.get("retention"):
        return
    model = refs[0].get("model")
    groups = {}
    for row in rows:
        session = row.get("session_sha256")
        if (
            not session
            or row.get("ladder_move") == "hold"
            or row.get("selection_method") == "hold_decision"
        ):
            continue
        score = (row.get("signal_values") or {}).get(key)
        if not is_number(score) or not 0 <= score <= 1:
            continue
        priority = row.get("decision_priority")
        if is_number(priority) and priority > decision.get("priority", 0):
            continue
        if (
            row.get("selected_model") == model
            or row.get("decision") == decision["name"]
        ):
            continue
        if current is None:
            answers = (row.get("signals") or {}).get("decision") or []
            label = key.removeprefix("systemone:")
            prefix = label.split(":", 1)[0] + ":"
            if label in answers or not any(
                isinstance(v, str) and v.startswith(prefix) for v in answers
            ):
                continue
        elif score >= current:
            continue
        groups[session] = max(groups.get(session, 0), score)
    scores = sorted(groups.values())
    cuts = classes({"before": current}, scores)
    if not cuts:
        return
    mass = {v: len(scores) - bisect_left(scores, v) for v in cuts}
    for i in range(1, limit + 1):
        target = len(scores) * i / (limit + 1)
        if not mass:
            break
        cutoff = min(mass, key=lambda v: (abs(mass[v] - target), mass[v]))
        del mass[cutoff]
        yield len(scores), cutoff


def _questions(recipe, rows, make, *, probes=0, sessions=0, legacy=False):
    questions = {
        s["name"]: s for s in (recipe.get("signals") or {}).get("systemone", [])
    }
    readers = set()
    pending = []
    for d in recipe.get("decisions", []):
        nodes = list(_nodes(d.get("rules")))
        for path, node in nodes:
            target = [d["name"], *path]
            if not (probes or sessions) and _logical(node):
                op = node["operator"]
                yield make("rule_logic", target, op, "OR" if op == "AND" else "AND")
            if node.get("type") != "systemone" or node.get("name") not in questions:
                continue
            name = node["name"]
            q = questions[name].get("question") or {}
            predicate = node.get("predicate")
            if predicate is None:
                readers.add(name)
            if predicate is not None and set(predicate) != {"gte"}:
                continue
            key = "systemone:" + name
            if node.get("label") and q.get("type") == "choice":
                key += ":" + node["label"]
            elif q.get("type") not in ("noul", "score"):
                continue
            before = (predicate or {}).get("gte")
            usual = list(_probabilities(rows, key, before))
            if not (probes or sessions):
                for cutoff in usual:
                    yield make("rule_probability", target, before, cutoff)
                continue
            guard = node.get("predicate", questions[name].get("predicate"))
            if guard is not None and set(guard) != {"gte"}:
                continue
            current = (guard or {}).get("gte")
            if current is None and q.get("type") != "choice":
                continue
            if sessions:
                for rank, (support, cutoff) in enumerate(
                    _session_cuts(rows, d, key, current, sessions)
                ):
                    if cutoff not in usual:
                        proposal = make("rule_probability", target, before, cutoff)
                        pending.append(
                            ((key, rank), rank, (-support, len(nodes)), proposal)
                        )
                continue
            for rank, cutoff in enumerate(_boundaries(rows, key, current, probes)):
                if cutoff not in usual:
                    proposal = make("rule_probability", target, before, cutoff)
                    pending.append((key, rank, len(nodes), proposal))
    if probes or sessions:
        yield from _probe_order(pending, rows, legacy=legacy)
        return
    for name in sorted(readers):
        s = questions[name]
        pred = s.get("predicate") or {}
        if set(pred) != {"gte"}:
            continue
        for cutoff in _probabilities(rows, "systemone:" + name, pred["gte"]):
            yield make("signal_probability", [name], pred["gte"], cutoff)


def proposals(
    doc, public, base, options, rows, *, probes=0, sessions=0, trajectory=None
):
    recipe = require_isolated(doc, public)

    def make(*args, **kwargs):
        return _declared(public, recipe, base, *args, **kwargs)

    if probes or sessions:
        yield from _questions(
            recipe,
            rows,
            make,
            probes=probes,
            sessions=sessions,
            legacy=options.get("opportunity_basis") == "requests",
        )
        return
    yield from session_edits.proposals(
        doc,
        recipe,
        trajectory if trajectory is not None else rows,
        options,
        make,
        _adjacent,
    )
    if options.get("source"):
        for family, name, before, item in variants.choices(
            doc, recipe, options["source"]
        ):
            yield make(
                family,
                [name],
                before,
                json.dumps(item["start"], sort_keys=True, separators=(",", ":")),
                source=options["source"],
            )
    yield from _questions(recipe, rows, make)
    yield from _context_sites(recipe, rows, make)
    yield from _gates(doc, recipe, rows, make)


def apply(doc, space, value, *, public_model, config_sha256):
    action = space["action"]
    original = require_isolated(doc, public_model)
    extra = (
        {"source"}
        if action in SOURCE or action == session_edits.PLAN
        else {"calibration_id"} if action == "fresh_score" else set()
    )
    check(
        set(space)
        == {
            "schema",
            "action",
            "recipe",
            "target",
            "before",
            "after",
            "base_config_sha256",
            "public_model",
        }
        | extra
        and space["schema"] == SCHEMA
        and action in ACTIONS
        and space["recipe"] == original["name"]
        and space["public_model"] == public_model
        and space["base_config_sha256"] == config_sha256
        and type(value) is type(space["after"])
        and value == space["after"]
        and value != space["before"],
        "invalid or stale maintained edit",
    )
    path = space["target"]
    check(
        isinstance(path, list) and path and isinstance(path[0], str),
        "invalid maintained edit target",
    )
    name = path[0]
    # Rebuild mappings by value so shared YAML anchors never leak into siblings.
    child = json.loads(json.dumps(doc))
    recipe = require_isolated(child, public_model)

    def lane():
        return named(recipe["decisions"], name, "decision")

    before = space["before"]
    if action in session_edits.ACTIONS:
        session_edits.apply(doc, recipe, lane(), space, value)
    elif action in SOURCE:
        match = next(
            (
                item
                for family, decision, prior, item in variants.choices(
                    doc, original, space["source"]
                )
                if family == action
                and path == [decision]
                and before == prior
                and json.dumps(item["start"], sort_keys=True, separators=(",", ":"))
                == value
            ),
            None,
        )
        check(match is not None, "step no longer available from bound recipe")
        target = lane()
        for field in variants.FIELDS:
            target.pop(field, None)
        target.update(deepcopy(match["effect"]))
        if match["no_reading"]:
            recipe["no_reading"]["start"] = deepcopy(match["no_reading"])
    elif action == "context_limit":
        parser = _context_parser()
        check(
            parser
            and len(path) == CONTEXT_PATH_SIZE
            and path[1] in ("max_tokens", "min_tokens")
            and type(value) is int
            and value > 0,
            "invalid context boundary",
        )
        signal = named(recipe["signals"]["context"], name, "context")
        check(path[1] in signal and signal[path[1]] == before, "stale context boundary")
        signal[path[1]] = str(value)
        parser.validate_context_band(
            str(signal.get("min_tokens", "")), str(signal.get("max_tokens", ""))
        )
    elif action == "fresh_gate":
        gate = eligible_gate(lane())
        calibration = gate_config(child)
        check(
            len(path) == 1
            and gate.get("mode") == before
            and {before, value} == {"apply", "observe"}
            and calibration.get("calibration_id")
            and _numeric([calibration.get("score_threshold")], -1, 2),
            "uncalibrated or ineligible fresh gate",
        )
        gate["mode"] = value
    elif action == "fresh_score":
        config = gate_config(child)
        check(
            path == ["score_threshold"]
            and score_owner(child, recipe)
            and _numeric([value], -1, 2)
            and before == config.get("score_threshold")
            and space["calibration_id"]
            and space["calibration_id"] == config.get("calibration_id"),
            "fresh gate threshold requires an isolated calibrated policy",
        )
        config["score_threshold"] = value
    else:
        if action == "signal_probability":
            check(len(path) == 1, "invalid signal target")
            node = named(recipe["signals"]["systemone"], name, "systemone")
        else:
            node = lane().get("rules") or {}
            for index in path[1:]:
                children = node.get("conditions") or []
                check(
                    type(index) is int and 0 <= index < len(children),
                    "invalid rule path",
                )
                node = children[index]
        if action == "rule_logic":
            check(
                _logical(node)
                and node["operator"] == before
                and {before, value} == {"AND", "OR"},
                "unsupported connective",
            )
            node["operator"] = value
        else:
            check(
                (
                    (action == "signal_probability" and before is not None)
                    or node.get("type") == "systemone"
                )
                and node.get("predicate")
                == ({"gte": before} if before is not None else None)
                and _numeric([value], 0, 1),
                "invalid probability edit",
            )
            node["predicate"] = {"gte": value}
    return child, {"action": action, "target": path, "before": before, "after": value}
