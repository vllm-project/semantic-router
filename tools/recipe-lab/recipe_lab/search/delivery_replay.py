"""Rebuild native replay candidates from the frozen development parent."""

import json
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from http import HTTPStatus
from itertools import islice, zip_longest
from pathlib import Path

import yaml

from recipe_lab.actions import generation, maintained, native_action
from recipe_lab.core import workset
from recipe_lab.core.loop_evidence import check, digest, require_isolated
from recipe_lab.core.loop_evidence import sha as checked_sha
from recipe_lab.evidence.replay_export import replay_user_agent
from recipe_lab.evidence.signal_evidence import (
    client_fingerprint,
    load_packet,
    opportunity_counts,
    request_key,
    route_event,
)
from recipe_lab.planning.planning_space import build_space, native_edits
from recipe_lab.run import runner
from recipe_lab.search import exposure, parameter_space, vector_cache

SCHEMA = "recipe-lab-delivery-replay-v1"
MAX_CANDIDATES = 128
DEFAULT_BOUNDARY_PROBES = 2
DEFAULT_SESSION_PROBES = 2
MAX_BOUNDARY_PROBES = 8
REGULAR_EDITS_PER_PROBE = 3


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _edit_inventory(doc, public, strong, fast, rows):
    scores = defaultdict(list)
    for row in rows:
        for key, v in (row.get("signal_values") or {}).items():
            if key.startswith("systemone:") and key.count(":") == 1:
                scores[key.split(":", 1)[1]].append(v)
    space = build_space(
        doc, public_model=public, strong=strong, fast=fast, semantic_scores=scores
    )
    return space["inventory"]


def _regular(doc, public, strong, fast, base, options, rows, trajectory, inv):
    yield from maintained.proposals(
        doc, public, base, options, rows, trajectory=trajectory
    )
    for raw in exposure.automatic_spaces(inv, base, public):
        for desc, _ in native_edits(
            doc, raw, base_sha=base, public_model=public, strong=strong, fast=fast
        ):
            yield {"space": json.loads(raw), "value": desc["value"]}
    yield from generation.proposals(doc, public, base, search=options.get("generation"))


def _interleave(groups):
    for batch in zip_longest(*groups):
        yield from (item for item in batch if item is not None)


def _by_decision(items, hits):
    # A long list of alternatives on the first YAML lane must not exhaust
    # the budget. Unobserved lanes still compete: a rule can create traffic.
    lanes = defaultdict(list)
    for item in items:
        space = item["space"]
        target = space.get("target")
        lane = (
            target[0] if isinstance(target, list) and target else space.get("decision")
        )
        lanes[lane].append(item)
    order = sorted(lanes, key=lambda lane: -hits[lane])
    return _interleave(lanes[lane] for lane in order)


def proposals(doc, public, strong, fast, base, options, rows, *, inventory=None):
    """Interleave local relaxations with the original round-robin inventory."""
    probes = options.get("boundary_probes", DEFAULT_BOUNDARY_PROBES)
    check(
        type(probes) is int and 0 <= probes <= MAX_BOUNDARY_PROBES,
        "invalid boundary probe count",
    )
    sessions = options.get("session_probes", DEFAULT_SESSION_PROBES)
    check(
        type(sessions) is int and 0 <= sessions <= MAX_BOUNDARY_PROBES,
        "invalid session probe count",
    )
    basis = options.get("opportunity_basis", "decisions")
    check(basis in ("decisions", "requests"), "invalid opportunity basis")
    trajectory = rows
    if basis == "decisions":
        rows = [row for row in rows if route_event(row) in ("decision", "retention")]
    families = defaultdict(list)
    for proposal in _regular(
        doc,
        public,
        strong,
        fast,
        base,
        options,
        rows,
        trajectory,
        (
            inventory
            if inventory is not None
            else _edit_inventory(doc, public, strong, fast, rows)
        ),
    ):
        action = proposal["space"]["action"]
        families[parameter_space.ACTION_FAMILY[action]].append(proposal)
    hits = opportunity_counts(rows, legacy=basis == "requests")
    stream = _interleave(_by_decision(items, hits) for items in families.values())
    local = (
        maintained.proposals(doc, public, base, options, rows, probes=probes)
        if probes
        else ()
    )
    medium = (
        maintained.proposals(doc, public, base, options, rows, sessions=sessions)
        if sessions
        else ()
    )
    for group in zip_longest(local, medium):
        # Keep the original boundary cadence when adding a session probe.
        yield from islice(stream, REGULAR_EDITS_PER_PROBE - int(None not in group))
        yield from (item for item in group if item is not None)
    yield from stream


def recorded_options(proof):
    """Old pinned delivery packets predate boundary probes."""
    return {
        "boundary_probes": 0,
        "session_probes": 0,
        "opportunity_basis": "requests",
        **proof.get("search_options", {}),
    }


def inventory(doc, public, strong, fast, base, *, search=None, rows=()):
    """Use the shared editors for every family. Bound the union, never its product."""
    if workset.option("memo") is None:
        return _inventory(doc, public, strong, fast, base, search, rows)
    # Preserve declaration order for editors that use it to break ties.
    key = digest(
        json.dumps(
            [doc, public, strong, fast, base, search, rows],
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )
    return deepcopy(
        workset.reuse(
            "inventory",
            key,
            lambda: _inventory(doc, public, strong, fast, base, search, rows),
        )
    )


def _inventory(doc, public, strong, fast, base, search, rows):
    options = {} if search is None else search
    check(
        isinstance(options, dict)
        and set(options)
        <= {
            "max_candidates",
            "generation",
            "handoff",
            "source",
            "boundary_probes",
            "session_probes",
            "opportunity_basis",
        },
        "unknown native search option",
    )
    limit = options.get("max_candidates", 32)
    check(
        type(limit) is int and 1 <= limit <= MAX_CANDIDATES,
        "invalid replay candidate budget",
    )
    result = {}
    observed = (
        rows
        if options.get("opportunity_basis") == "requests"
        else [row for row in rows if route_event(row) in ("decision", "retention")]
    )
    inventory = _edit_inventory(doc, public, strong, fast, observed)
    sites = parameter_space.window_sites(inventory)
    for proposal in proposals(
        doc, public, strong, fast, base, options, rows, inventory=inventory
    ):
        child, edit = native_action.apply(
            doc,
            json.dumps(proposal["space"]).encode(),
            proposal["value"],
            public_model=public,
            config_sha256=base,
        )
        key = native_action.config_hash(child)
        if key in result or child == doc:
            continue
        family = parameter_space.ACTION_FAMILY[edit["action"]]
        result[key] = {
            "family": family,
            "class_id": parameter_space.edit_class(
                family, edit, inventory["projection_boundaries"], sites
            ),
            "proposal": proposal,
            "config": child,
        }
        if len(result) >= limit:
            break
    return result


def _sessions(prefixes, rows, public, *, expected_digest=None):
    """Keep request order within each conversation, including ordered tool pairs."""
    lookup = {request_key(row): row for row in rows}
    raw = Path(prefixes).read_bytes()
    manifest = digest(raw)
    check(
        expected_digest is None or manifest == expected_digest,
        "re-export measured development prefixes: body, session or order not bound",
    )
    sessions = {}
    order = []
    for line in raw.splitlines():
        item = json.loads(line)
        key = item["request_id"]
        row = lookup.pop(key, None)
        check(
            row is not None
            and item["split"] == "dev"
            and item.get("protocol", "openai") == "openai",
            "unknown or non-development chat request",
        )
        session = item["session"]
        check(isinstance(session, str) and session, "session identity is required")
        case = sessions.setdefault(
            session,
            {
                "case_id": str(len(sessions)),
                "session_id": digest(session.encode()),
                "requests": [],
            },
        )
        step = len(case["requests"])
        check(
            type(item["sequence"]) is int and item["sequence"] == step + 1,
            "non-contiguous development session",
        )
        body = item["request"]
        check(
            body.get("model") == public
            and isinstance(body.get("messages"), list)
            and body["messages"],
            "incomplete development chat request",
        )
        check(
            not item.get("request_class_header"),
            "external request classification cannot be reconstructed from a chat body",
        )
        request = {"messages": body["messages"], "body_fields": body}
        if "conversation" in item:
            conversation = item["conversation"]
            check(
                conversation is None
                or (isinstance(conversation, str) and conversation),
                "invalid conversation identity",
            )
            request["conversation"] = (
                digest(conversation.encode()) if conversation else None
            )
        if "user_agent" in item:
            request["user_agent"] = replay_user_agent(item["user_agent"])
        case["requests"].append(request)
        order.append((key, f"{case['case_id']}-{step}"))
    check(
        order and not lookup and len(order) == len(rows),
        "incomplete or duplicate development prefixes",
    )
    return list(sessions.values()), dict(order), manifest


def _local_config(doc, public, port, count):
    """Keep selection and reasoning while replacing every inference endpoint."""
    config = deepcopy(doc)
    recipe = require_isolated(config, public)
    config["recipes"] = [recipe]
    config["entrypoints"] = [
        e for e in config["entrypoints"] if e["recipe"] == recipe["name"]
    ]
    config["entrypoints"][0]["default"] = True
    config["listeners"] = [
        {"name": "replay", "address": "127.0.0.1", "port": 8899, "timeout": "300s"}
    ]
    for card in config["providers"]["models"]:
        check(
            card.get("api_format", "openai") in ("openai", "chat_completions"),
            "native replay requires Chat Completions backends",
        )
        check(card.get("backend_refs"), "missing replay backend")
        card["backend_refs"] = [
            {
                "name": ref.get("name", "replay"),
                "provider": ref.get("provider", "vllm"),
                "weight": ref.get("weight", 1),
                "endpoint": f"127.0.0.1:{port}",
                "protocol": "http",
            }
            for ref in card["backend_refs"]
        ]
    services = config.setdefault("global", {}).setdefault("services", {})
    # A container deployment can publish its management listener on all
    # interfaces. The replay process only needs its own loopback API.
    services["management_api"] = {"bind_address": "127.0.0.1"}
    services["router_replay"] = {"store_backend": "memory"}
    stores = config["global"].get("stores") or {}
    check(
        all(
            isinstance(store, dict) and store.get("backend_type") == "memory"
            for store in stores.values()
        ),
        "native replay needs isolated memory stores",
    )
    for lane in recipe["decisions"]:
        plugins = [
            p for p in lane.get("plugins", []) if p.get("type") != "router_replay"
        ]
        check(
            all(p.get("type") == "request_params" for p in plugins),
            "unverified plugin in native replay",
        )
        plugins.append(
            {
                "type": "router_replay",
                "configuration": {
                    "enabled": True,
                    "capture_request_body": False,
                    "capture_response_body": False,
                    "max_records": max(1000, count + 1),
                },
            }
        )
        lane["plugins"] = plugins
    return config


def _probe(doc, public, binary, cases, expected, *, timings=None):
    prefix = runner._trial_request_tag("delivery") + "-"
    backend = runner._free_port()
    config = _local_config(doc, public, backend, len(expected))
    mock = (
        Path(__file__).resolve().parents[2] / "examples" / "smoke" / "mock_backend.py"
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / "config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
        env = runner.RunnerEnv(
            str(binary), str(mock), sys.executable, folder, backend_port=backend
        )
        records, statuses, phases = runner.probe_route_replay(
            env, path, cases, router_model=public, request_id_prefix=prefix
        )
    if timings is not None:
        timings.update(phases)
    for name, elapsed in phases.items():
        workset.count(name, elapsed)
    check(
        set(statuses) == set(expected.values())
        and all(
            HTTPStatus.OK <= s < HTTPStatus.MULTIPLE_CHOICES for s in statuses.values()
        ),
        "native replay had a failed request",
    )
    by_id = {r["request_id"]: r for r in records}
    check(
        len(records) == len(by_id) == len(expected)
        and set(by_id) == {prefix + key for key in expected.values()},
        "incomplete native replay records",
    )
    return {k: by_id[prefix + i] for k, i in expected.items()}


def _vector(doc, public, rows, records, strong, parent=None):
    lanes = {d["name"]: d for d in require_isolated(doc, public)["decisions"]}
    models = {m["name"] for m in doc["providers"]["models"]}
    routes = []
    policies = []
    transitions = defaultdict(dict)
    for row in rows:
        record = records[request_key(row)]
        model = record["selected_model"]
        name = record["decision"]
        check(name in lanes and model in models, "unrecognized native delivery")
        check(
            not (record.get("route_diagnostics") or {}).get("signal_errors"),
            "native signal evaluation failed",
        )
        if "client_sha256" in row:
            check(
                row["client_sha256"] == client_fingerprint(record),
                "native replay client or request class differs; verify the measured User-Agent and routing context",
            )
        if parent is None:
            check(
                model == row["selected_model"]
                and name == row["decision"]
                and all(
                    row.get(k) == record.get(k)
                    for k in (
                        "reasoning_mode",
                        "reasoning_effort",
                        "ladder_move",
                        "turn_kind",
                    )
                    if row.get(k)
                ),
                f"native replay disagrees with the development parent at request {len(routes) + 1}",
            )
        lane = lanes[name]
        move = record.get("ladder_move")
        if move in ("handoff", "return"):
            dest = (lane.get("handoff") or {}).get("to")
            check(
                dest and (model == dest) == (move == "handoff"),
                "unexpected native handoff destination",
            )
            counts = transitions[name]
            counts[move] = counts.get(move, 0) + 1
        routes.append(model)
        # Capture the observed delivery, not the spelling or name of the
        # decision. Keep otherwise invisible retry/effort behavior distinct.
        policies.append(
            fingerprint(
                [
                    record.get("reasoning_mode"),
                    record.get("reasoning_effort"),
                    # A ladder move that produces identical requests is
                    # diagnostic only. Later actual switches appear in routes.
                    lane.get("fallback"),
                    lane.get("modelRefs") if lane.get("fallback") else None,
                    [
                        p
                        for p in lane.get("plugins", [])
                        if p["type"] != "router_replay"
                    ],
                ]
            )
        )
    return _summary(routes, policies, strong, parent, dict(transitions)), policies


def _summary(routes, policies, strong, parent, transitions=None):
    mask = "".join("1" if m == strong else "0" for m in routes)
    changed = "".join(
        "1" if parent and parent[i] != key else "0" for i, key in enumerate(policies)
    )
    return {
        "models": routes,
        "strong_mask": mask,
        "strong_calls": mask.count("1"),
        "policy_digest": fingerprint(policies),
        "policy_mask": changed,
        "behavior": fingerprint([routes, policies]),
        **({"transitions": transitions} if transitions else {}),
    }


@workset.operation("route_vectors")
def route_vectors(
    configs,
    rows,
    prefixes,
    helper,
    public,
    strong,
    *,
    executor=None,
    workers=1,
    cache_dir=None,
    runtime=None,
    expected_digest=None,
):
    """Keep one ordered session stream per config. Only isolated workers may fan out."""
    check(
        workers == 1 or (workers > 1 and executor is not None),
        "parallel native replay requires isolated executors",
    )
    with workset.phase("sessions"):
        cases, expected, manifest = _sessions(
            prefixes, rows, public, expected_digest=expected_digest
        )
    cache_dir = cache_dir or workset.option("cache_dir")
    cache = None
    if cache_dir:
        cache = vector_cache.VectorCache(
            cache_dir,
            runtime or workset.option("runtime"),
            configs,
            rows,
            manifest,
            helper,
            public,
            strong,
        )

    def run(key, doc, parent):
        if executor is not None:
            return executor(key, doc, parent)
        with workset.phase("probe"):
            records = _probe(
                vector_cache.redirect(doc), public, helper, cases, expected
            )
        with workset.phase("vector"):
            vector, policies = _vector(doc, public, rows, records, strong, parent)
            return vector["models"], policies, vector.get("transitions", {})

    keys = iter(configs)
    base = next(keys)
    result = {}

    def resolve(key, parent, pool=None):
        doc = configs[key]
        path = cache.path(key, doc) if cache else None
        entry = cache.load(path) if cache else None
        if entry is not None:
            return lambda: entry
        job = pool.submit(run, key, doc, parent) if pool else None

        def finish():
            models, policies, *extra = job.result() if job else run(key, doc, parent)
            # Existing isolated executors supply only models and policies.
            transitions = extra[0] if extra else {}
            check(
                len(models) == len(policies) == len(rows)
                and all(isinstance(m, str) and m for m in models)
                and all(checked_sha(p) for p in policies),
                "invalid native vector",
            )
            if parent is None:
                check(
                    models == [r["selected_model"] for r in rows],
                    "native parent differs from development requests",
                )
            if cache:
                cache.save(path, models, policies, transitions)
            return models, policies, transitions

        return finish

    models, parent, moves = resolve(base, None)()
    result[base] = _summary(models, parent, strong, None, moves)
    # Wait in inventory order. No thread pool for the built-in in-process worker.
    with ThreadPoolExecutor(max_workers=workers) if executor else nullcontext() as pool:
        pending = {key: resolve(key, parent, pool) for key in keys}
        for key, get in pending.items():
            models, policies, moves = get()
            result[key] = _summary(models, policies, strong, parent, moves)
    return result, manifest


@workset.operation("delivery")
def replay(
    config, signal_evidence, prefixes, replay_bin, public, strong, fast, *, search=None
):
    with workset.phase("inputs"):
        data = Path(config).read_bytes()
        base = digest(data)
        doc = yaml.safe_load(data)
        raw, rows = load_packet(signal_evidence, expected_config=base)
        packet = json.loads(raw)
    check(
        packet.get("split") == "dev"
        and packet.get("router_config_sha256") == base
        and "delivery_replay" not in packet
        and not (packet.get("coverage") or {}).get("excluded"),
        "expected complete parent-bound development evidence",
    )
    check(
        packet.get("prefixes_sha256"),
        "re-export measured development prefixes before replay",
    )
    candidates = inventory(doc, public, strong, fast, base, search=search, rows=rows)
    check(candidates, "no supported edits for this parent")
    helper = Path(replay_bin).resolve(strict=True)
    sha = digest(helper.read_bytes())
    configs = {base: doc, **{key: c["config"] for key, c in candidates.items()}}
    routes, manifest = route_vectors(
        configs,
        rows,
        prefixes,
        helper,
        public,
        strong,
        expected_digest=packet["prefixes_sha256"],
    )
    with workset.phase("verify"):
        check(sha == digest(helper.read_bytes()), "native router changed during replay")
    proof = {
        "schema": SCHEMA,
        "split": "dev",
        "parent": base,
        "public": public,
        "strong": strong,
        "fast": fast,
        "requests_sha256": fingerprint(rows),
        "prefixes_sha256": manifest,
        "helper_sha256": sha,
        "search_options": {
            "boundary_probes": DEFAULT_BOUNDARY_PROBES,
            "session_probes": DEFAULT_SESSION_PROBES,
            "opportunity_basis": "decisions",
            **(search or {}),
        },
        "routes": routes,
    }
    with workset.phase("proof"):
        packet["delivery_replay"] = {**proof, "sha256": fingerprint(proof)}
    return packet
