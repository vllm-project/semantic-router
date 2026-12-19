"""Compare prior deliveries on common dev prefixes, never across unmatched masks."""

import json
import tempfile
from pathlib import Path

import yaml

from recipe_lab.actions import tool_policy
from recipe_lab.core.loop_evidence import check, digest, require_isolated
from recipe_lab.evidence import replay_export
from recipe_lab.search import tool_policy_replay as native


def references(ledger, events, closed, current):
    """Use only admitted stage parents and closed trials, including rejected edits."""
    from recipe_lab import loop  # noqa: PLC0415

    rows = [ledger.measure(e["parent"]["measurement"]) for e in events]
    configs = {}
    for row in rows:
        loop.verify(row)
        loop.same_deployment(current, row)
        check(row["split"] == "dev", "expected a development stage")
        configs[row["config_sha256"]] = loop.baseline_config(row)
    for trial in closed.values():
        key = trial["candidate_sha256"]
        if key in configs or trial["status"] == "defer":
            continue
        path = Path(trial["card_path"])
        raw = path.read_bytes()
        check(digest(raw) == trial["card_sha256"], "historical trial card changed")
        config = (path.parent / json.loads(raw)["candidate"]).read_bytes()
        check(digest(config) == key, "historical candidate changed")
        configs[key] = yaml.safe_load(config)
    configs.pop(current["config_sha256"], None)
    return rows[0], configs


def _screen(current, historical):
    """Compare full model vectors in the *same* packet. Never threshold small changes."""
    matches, distance = {}, {}
    for key, value in current.items():
        mask = value["strong_mask"]
        for old, other in historical.items():
            delta = sum(a != b for a, b in zip(mask, other["strong_mask"], strict=True))
            distance[key] = min(distance.get(key, delta), delta)
            if not delta:
                matches.setdefault(key, []).append(old)
    return matches, distance


def _confirm(matches, first, second):
    # The same historical policy must match on both packets, including window
    # transitions. An alias with a different confirmation stays executable.
    return {
        key: old
        for key, refs in matches.items()
        for old in refs
        if all(v[key]["behavior"] == v[old]["behavior"] for v in (first, second))
    }


def _vectors(row, packet, configs, helper):
    proof = packet["tool_policy_replay"]
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "dev"
        replay_export.export(row, dest)
        _, rows = native.load_packet(
            dest / "signals.json", expected_config=row["config_sha256"]
        )
        check(
            native.fingerprint(rows) == proof["requests_sha256"]
            and digest((dest / "prefixes.jsonl").read_bytes())
            == proof["prefixes_sha256"],
            "historical replay does not match the frozen development packet",
        )
        doc = yaml.safe_load(Path(row["config"]).read_bytes())
        public = row["public_model"]
        base = {row["config_sha256"]: require_isolated(doc, public)}
        routes, _ = native.route_vectors(
            {**base, **configs},
            rows,
            dest / "prefixes.jsonl",
            helper,
            public,
            proof["strong"],
            proof["fast"],
            native._ingress(doc),
            behavior=True,
        )
        return routes


def compare(ledger, events, closed, parent, packet_path, helper, eligible):
    """Only replay suspected collisions on the second independent packet."""
    packet = json.loads(packet_path.read_bytes())
    proof = packet.get("tool_policy_replay")
    if not events or not proof or not helper:
        return {"status": "exact_only"}
    first = events[0]["inputs"]["packet"]
    raw = Path(first["path"]).read_bytes()
    check(digest(raw) == first["sha256"], "initial stage packet changed")
    anchor = json.loads(raw)
    prior = anchor.get("tool_policy_replay")
    if not prior:
        return {"status": "missing_anchor"}
    if any(
        not p.get("requests")
        or any(
            not (row.get("tool_window") or {}).get("committed") for row in p["requests"]
        )
        for p in (packet, anchor)
    ):
        return {"status": "incomplete_windows"}
    helper = Path(helper).resolve(strict=True)
    binary = digest(helper.read_bytes())
    check(
        proof["helper_sha256"] == binary,
        "history replay binary differs from current packet",
    )
    if prior["helper_sha256"] != binary:
        return {"status": "incompatible_replay"}
    keys = ("public", "strong", "fast")
    if any(proof[k] != prior[k] for k in keys):
        return {"status": "incompatible_models"}
    original, docs = references(ledger, events, closed, parent)
    if original["cases"].keys() != parent["cases"].keys() or any(
        original["cases"][t]["controls"] != v["controls"]
        for t, v in parent["cases"].items()
    ):
        return {"status": "incomparable_tasks"}
    if prior["prefixes_sha256"] == proof["prefixes_sha256"]:
        return {"status": "single_packet"}
    args = [proof[k] for k in keys]
    policies = {k: require_isolated(doc, args[0]) for k, doc in docs.items()}
    for recipe in policies.values():
        tool_policy.validate(recipe, *args[1:])
    candidates = {
        k: proof["routes"][k]
        for k in sorted(set(eligible) & proof["routes"].keys())
        if k not in policies
    }
    current = _vectors(parent, packet, policies, helper)
    matches, distance = _screen(candidates, {k: current[k] for k in policies})
    confirmed = {}
    if matches:
        inventory = native.inventory(
            yaml.safe_load(Path(parent["config"]).read_bytes()),
            *args,
            parent["config_sha256"],
            search=proof.get("tool_search")
        )
        subset = {h: policies[h] for refs in matches.values() for h in refs}
        subset.update({key: inventory[key]["recipe"] for key in matches})
        primary = _vectors(parent, packet, subset, helper)
        secondary = _vectors(original, anchor, subset, helper)
        confirmed = _confirm(matches, primary, secondary)
    return {
        "status": "compared",
        "helper_sha256": binary,
        "packets": [proof["prefixes_sha256"], prior["prefixes_sha256"]],
        "references": sorted(policies),
        "requests": len(packet["requests"]),
        "nearest_model_changes": distance,
        "possible_matches": matches,
        "duplicates": confirmed,
    }
