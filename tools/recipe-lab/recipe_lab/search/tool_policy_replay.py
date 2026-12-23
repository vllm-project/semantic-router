"""Produce payload-free, parent-verified native tool-policy evidence."""

import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from itertools import chain
from pathlib import Path

import yaml

from recipe_lab.actions import generation, native_action, tool_policy, tool_search
from recipe_lab.core.loop_evidence import check, digest, require_isolated
from recipe_lab.evidence.signal_evidence import load_packet, request_key, tool_window
from recipe_lab.search import parameter_space, rule_replay

SCHEMA = "recipe-lab-tool-policy-replay-v1"


def _ingress(doc):
    """Carry only deterministic parsing options shared by every policy."""
    settings = doc.get("global") or {}
    router = settings.get("router") or {}
    check(
        set(settings)
        <= {"router", "services", "stores", "integrations", "model_catalog"}
        and set(router) <= {"routing_input", "allow_request_extension_fields"}
        and set(router.get("routing_input", {}))
        <= {"request_class_header", "request_class_metadata_key"},
        "unsupported global routing policy",
    )
    return router


def inventory(doc, public, strong, fast, base, *, search=None):
    """Rebuild executable edits from the parent, never from a replay receipt."""
    check(
        set(doc)
        <= {
            "version",
            "listeners",
            "providers",
            "evaluation",
            "entrypoints",
            "recipes",
            "global",
        },
        "unsupported global routing policy",
    )
    _ingress(doc)
    limits = (search or {}).get("generation")
    if limits is not None:
        recipe = require_isolated(doc, public)
        editable = tool_policy.validate(recipe, strong, fast)
        fixed = {d["name"] for d in recipe["decisions"]} - {d["name"] for d in editable}
        check(
            fixed.isdisjoint(generation.normalize(limits)["decisions"]),
            "fixed side decisions cannot be targeted by generation search",
        )
    result = {}
    for proposal in chain(
        tool_policy.proposals(doc, public, strong, fast, base, search=search),
        generation.proposals(doc, public, base, search=limits),
    ):
        child, edit = native_action.apply(
            doc,
            json.dumps(proposal["space"]).encode(),
            proposal["value"],
            public_model=public,
            config_sha256=base,
        )
        family = parameter_space.ACTION_FAMILY[edit["action"]]
        sha = native_action.config_hash(child)
        check(sha not in result, "duplicate tool-policy candidate")
        result[sha] = {
            "class_id": parameter_space.edit_class(family, edit),
            "family": family,
            "proposal": proposal,
            "recipe": require_isolated(child, public),
        }
    check(result, "no supported tool takeover edits")
    return result


def _isolated(recipe, public, strong, fast, ingress):
    # No provider credentials or deployment endpoints reach the helper.
    return {
        "version": "v0.5",
        **({"global": {"router": ingress}} if ingress else {}),
        "providers": {
            "defaults": {"model": fast},
            "models": [
                {
                    "name": model,
                    "backend_refs": [
                        {"endpoint": f"127.0.0.1:{8000+i}", "provider": "vllm"}
                    ],
                }
                for i, model in enumerate((fast, strong))
            ],
        },
        "entrypoints": [
            {"model_names": [public], "recipe": recipe["name"], "default": True}
        ],
        "recipes": [recipe],
    }


def _send(pipe, prefixes, rows, public, window, *, collect_limits=False):
    def write(row, payload):
        if collect_limits:
            observed = row.setdefault("generation", {})
            check(isinstance(observed, dict), "invalid generation evidence")
            observed["caller"] = (
                generation.caller_limits(payload["request"])
                if payload["protocol"] == "openai"
                else {}
            )
        pipe.write(json.dumps(payload, ensure_ascii=False).encode() + b"\n")

    return visit_prefixes(prefixes, rows, public, window, write)


def visit_prefixes(prefixes, rows, public, window, visit):
    """Consume raw requests once in dispatch order, without copying them to disk."""
    lookup = {request_key(row): row for row in rows}
    ordered = []
    sessions, sequence = {}, Counter()
    manifest = hashlib.sha256()
    with Path(prefixes).open("rb") as stream:
        for n, line in enumerate(stream, 1):
            manifest.update(line)
            item = json.loads(line)
            key = item["request_id"]
            check(key in lookup, f"unknown or duplicate development prefix at line {n}")
            row = lookup.pop(key)
            trace = tool_window(row.get("tool_window"))
            if window:
                check(
                    trace and trace["committed"], "missing committed parent tool window"
                )
            else:
                check(not trace, "unexpected window on a parent without holds")
            session = item.get("session") if not trace else trace["session"]
            step = item.get("sequence") if not trace else trace["sequence"]
            check(
                isinstance(session, str)
                and session
                and type(step) is int
                and item.get("session", session) == session
                and item.get("sequence", step) == step
                and step == sequence[session] + 1,
                f"non-contiguous session at prefix {n}",
            )
            sequence[session] = step
            sid = sessions.setdefault(session, len(sessions) + 1)
            request = item["request"]
            check(
                item.get("split", "dev") == "dev"
                and request.get("model") == public
                and isinstance(request.get("messages"), list)
                and request["messages"],
                f"expected a development chat request for this public model at line {n}",
            )
            payload = {
                "session": sid,
                "sequence": step,
                "request": request,
                "protocol": item.get("protocol", "openai"),
            }
            # Only replay the bounded class, never a raw header map. The body
            # already carries any configured metadata hint.
            hint = (trace or {}).get("request_class_header", "")
            if trace:
                check(
                    item.get("request_class_header", hint) == hint,
                    "class header mismatch",
                )
            else:
                hint = item.get("request_class_header", "")
            if hint:
                payload["request_class_header"] = hint
            visit(row, payload)
            ordered.append((row, sid, trace))
    check(ordered and not lookup, "incomplete development prefix packet")
    return ordered, manifest.hexdigest()


def _verify_parent(route, row, trace):
    check(
        (route["decision"], route["model"]) == (row["decision"], row["selected_model"]),
        "native parent decision or delivery mismatch",
    )
    if trace:
        check(
            route.get("retry_pending", False) == trace.get("retry_pending", False),
            "native parent window mismatch: retry_pending",
        )
        for key in ("action", "step", "exit", "batch", "turn", "limit"):
            default = 0 if key in ("step", "limit") else ""
            check(
                route.get(key, default) == trace.get(key, default),
                f"native parent window mismatch: {key}",
            )


def _read(path, ordered, configs, strong, fast, *, behavior=False):
    # A compact route vector aligned to packet order is sufficient for static
    # two-backend delivery. Window counts remain diagnostics, never rewards.
    # Side calls count toward backend usage, never toward a main-task handoff.
    parent = next(iter(configs.values()))
    editable = {d["name"] for d in tool_policy.validate(parent, strong, fast)}
    fixed = {d["name"] for d in parent["decisions"]} - editable
    states = [
        {
            "models": {},
            "opens": 0,
            "holds": 0,
            "exits": Counter(),
            "held_steps": Counter(),
            "repeat_on_return": 0,
            "returns": 0,
            "last": {},
            "observed_followups": 0,
            "repeat_after_return": 0,
            "sweep_on_return": 0,
            "sweep_after_return": 0,
            "returned": {},
        }
        for _ in configs
    ]
    budgets = [
        {d["name"]: generation.settings(d) for d in recipe["decisions"]}
        for recipe in configs.values()
    ]
    if any(any(lanes.values()) for lanes in budgets):
        for state, lanes in zip(states, budgets, strict=True):
            state["budgets"] = lanes
            state["changes"] = {}
    if behavior:
        for recipe, state in zip(configs.values(), states, strict=True):
            state["policies"] = {
                d["name"]: fingerprint(rule_replay.delivery_policy(d))
                for d in recipe["decisions"]
            }
            state["behavior"] = hashlib.sha256()
    with path.open(encoding="utf-8") as stream:
        for line, (row, sid, trace) in zip(stream, ordered, strict=True):
            record = json.loads(line)
            _verify_parent(record["routes"][0], row, trace)
            for state, route in zip(states, record["routes"], strict=True):
                model = route["model"]
                check(model in (strong, fast), "unknown native backend")
                state["models"][request_key(row)] = "1" if model == strong else "0"
                if "budgets" in state:
                    sent = state["budgets"].get(route["decision"])
                    if sent != budgets[0].get(row["decision"]):
                        state["changes"][request_key(row)] = sent
                if behavior:
                    # Include window transitions and effective execution settings.
                    # A match in the model bitmap alone is only a shortlist.
                    state["behavior"].update(
                        bytes.fromhex(
                            fingerprint([route, state["policies"][route["decision"]]])
                        )
                    )
                if row["decision"] in fixed:
                    check(
                        route["decision"] == row["decision"]
                        and model == row["selected_model"],
                        "candidate changed a fixed side request",
                    )
                    continue
                state["opens"] += route["action"] == "open"
                if route["action"] == "hold":
                    state["holds"] += 1
                    # Same-batch holds can stay at zero, omitted by the Go encoder.
                    state["held_steps"][str(route.get("step", 0))] += 1
                if route.get("exit"):
                    state["exits"][route["exit"]] += 1
                turn = (trace or {}).get("turn")
                if turn and state["returned"].pop(sid, None) == turn:
                    state["observed_followups"] += 1
                    state["repeat_after_return"] += record["repeated"]
                    state["sweep_after_return"] += (
                        record.get("tool_argument_sweep", 0) > 0
                    )
                if state["last"].get(sid) == strong and model == fast:
                    state["returns"] += 1
                    state["repeat_on_return"] += record["repeated"]
                    state["sweep_on_return"] += record.get("tool_argument_sweep", 0) > 0
                    state["returned"][sid] = turn
                state["last"][sid] = model
    return states


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def replay(
    config, signal_evidence, prefixes, replay_bin, public, strong, fast, *, search=None
):
    data = Path(config).read_bytes()
    base = digest(data)
    doc = yaml.safe_load(data)
    recipe = require_isolated(doc, public)
    raw, rows = load_packet(signal_evidence, expected_config=base)
    packet = json.loads(raw)
    check(
        packet.get("split", "dev") == "dev"
        and not packet.get("tool_policy_replay")
        and not (packet.get("coverage") or {}).get("excluded"),
        "expected unfiltered development signal evidence",
    )
    options = tool_search.normalize(search)
    candidates = inventory(doc, public, strong, fast, base, search=options)
    configs = {base: recipe, **{k: c["recipe"] for k, c in candidates.items()}}
    helper = Path(replay_bin).resolve(strict=True)
    routes, manifest = route_vectors(
        configs,
        rows,
        prefixes,
        helper,
        public,
        strong,
        fast,
        _ingress(doc),
        collect_limits=bool((options or {}).get("generation")),
    )
    packet["requests"] = rows
    packet["router_config_sha256"] = base
    proof = {
        "schema": SCHEMA,
        "split": "dev",
        "parent": base,
        "public": public,
        "strong": strong,
        "fast": fast,
        "requests_sha256": fingerprint(rows),
        "prefixes_sha256": manifest,
        "helper_sha256": digest(helper.read_bytes()),
        **({"tool_search": options} if options else {}),
        "routes": routes,
    }
    packet["tool_policy_replay"] = {**proof, "sha256": fingerprint(proof)}
    return packet


def route_vectors(
    configs,
    rows,
    prefixes,
    helper,
    public,
    strong,
    fast,
    ingress,
    *,
    behavior=False,
    collect_limits=False,
):
    """Replay one ordered development packet. The observed policy must come first."""
    recipe = next(iter(configs.values()))
    window = any(d.get("tool_turn_hold") for d in recipe["decisions"])
    header = {
        "public": public,
        "configs": [
            _isolated(r, public, strong, fast, ingress) for r in configs.values()
        ],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "routes.jsonl"
        with subprocess.Popen(
            [str(helper), "-output", str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            try:
                with process.stdin as pipe:
                    pipe.write(json.dumps(header).encode() + b"\n")
                    ordered, manifest = _send(
                        pipe,
                        prefixes,
                        rows,
                        public,
                        window,
                        collect_limits=collect_limits,
                    )
            except BrokenPipeError as error:
                raise ValueError(
                    "native tool replay rejected configuration or prefix"
                ) from error
        check(
            process.returncode == 0, "native tool replay failed, no evidence produced"
        )
        states = _read(path, ordered, configs, strong, fast, behavior=behavior)
    routes = {}
    for sha, state in zip(configs, states, strict=True):
        state.pop("last")
        state.pop("returned")
        models = state.pop("models")
        if state.pop("budgets", None):
            changes = state.pop("changes")
            if changes:
                state["policy_mask"] = "".join(
                    "1" if request_key(row) in changes else "0" for row in rows
                )
                state["policy_digest"] = fingerprint(changes)
        if behavior:
            state.pop("policies")
            state["behavior"] = state["behavior"].hexdigest()
        vector = "".join(models[request_key(row)] for row in rows)
        routes[sha] = {
            **state,
            "strong_calls": vector.count("1"),
            "strong_mask": vector,
        }
    return routes, manifest
